//! Pure-Rust/wgpu Qwen3 0.6B emotion classifier (`qwen0.6bemo4-merge`).
//!
//! Mirrors `indextts/infer_v2_5.py::QwenEmotion` including its chat template,
//! `</think>` stripping, JSON/regex fallback parsing, melancholic swap, score
//! clamping, and default calm fallback.

use anyhow::{bail, Context, Result};
use regex::Regex;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

use crate::nn::{Lin16Rm, Nn, ShardedLin16Rm, MAX_ATTN_KEYS};
use crate::weights::{SafeDtype, Weights};

const SYSTEM_PROMPT: &str = "文本情感分类";
const THINK_END_ID: u32 = 151668;
const DESIRED_ORDER: [&str; 8] = [
    "高兴", "愤怒", "悲伤", "恐惧", "反感", "低落", "惊讶", "自然",
];
const CN_TO_EN: [(&str, &str); 8] = [
    ("高兴", "happy"),
    ("愤怒", "angry"),
    ("悲伤", "sad"),
    ("恐惧", "afraid"),
    ("反感", "disgusted"),
    ("低落", "melancholic"),
    ("惊讶", "surprised"),
    ("自然", "calm"),
];
const MELANCHOLIC_WORDS: [&str; 6] = [
    "低落",
    "melancholy",
    "melancholic",
    "depression",
    "depressed",
    "gloomy",
];

#[derive(Deserialize)]
struct QwenCfg {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    rms_norm_eps: f32,
    rope_theta: f32,
    vocab_size: usize,
    eos_token_id: u32,
}

struct QwenLayer {
    in_norm: wgpu::Buffer,
    post_norm: wgpu::Buffer,
    q_proj: Lin16Rm,
    k_proj: Lin16Rm,
    v_proj: Lin16Rm,
    o_proj: Lin16Rm,
    q_norm: wgpu::Buffer,
    k_norm: wgpu::Buffer,
    gate_proj: Lin16Rm,
    up_proj: Lin16Rm,
    down_proj: Lin16Rm,
}

pub struct QwenEmotion {
    cfg: QwenCfg,
    tokenizer: tokenizers::Tokenizer,
    embed_bf16: Vec<u16>,
    lm_head: ShardedLin16Rm,
    norm: wgpu::Buffer,
    layers: Vec<QwenLayer>,
}

fn load_lin_any(nn: &Nn, w: &Weights, name: &str) -> Result<Lin16Rm> {
    let shape = w.shape_of(name)?;
    if shape.len() != 2 {
        bail!("{name}: expected 2D weight, got {shape:?}");
    }
    let (bytes, dtype) = w.raw_bytes(name)?;
    match dtype {
        SafeDtype::BF16 => nn.lin16_rm_bf16(bytes, shape[0], shape[1]),
        SafeDtype::F32 => {
            let view = w.get(name)?;
            nn.lin16_rm(&view, None, false)
        }
        other => bail!("{name}: unsupported dtype {other:?}"),
    }
}

fn load_sharded_head(nn: &Nn, w: &Weights, name: &str) -> Result<ShardedLin16Rm> {
    let shape = w.shape_of(name)?;
    if shape.len() != 2 {
        bail!("{name}: expected 2D weight, got {shape:?}");
    }
    let (bytes, dtype) = w.raw_bytes(name)?;
    match dtype {
        SafeDtype::BF16 => nn.sharded_lin16_rm_bf16(bytes, shape[0], shape[1]),
        SafeDtype::F32 => {
            let view = w.get(name)?;
            nn.sharded_lin16_rm(&view)
        }
        other => bail!("{name}: unsupported dtype {other:?}"),
    }
}

fn load_norm(nn: &Nn, w: &Weights, name: &str) -> Result<wgpu::Buffer> {
    let (_, data) = w.get_f32_vec(name)?;
    Ok(nn.upload(&data, name))
}

impl QwenEmotion {
    pub fn load(nn: &Nn, dir: &Path) -> Result<Self> {
        let cfg_text = std::fs::read_to_string(dir.join("config.json"))
            .with_context(|| format!("read {}/config.json", dir.display()))?;
        let cfg: QwenCfg = serde_json::from_str(&cfg_text)?;
        let tokenizer = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("load qwen tokenizer: {e}"))?;
        let w = Weights::open(&dir.join("model.safetensors"))?;

        let embed_shape = w.shape_of("model.embed_tokens.weight")?;
        if embed_shape != [cfg.vocab_size, cfg.hidden_size] {
            bail!("unexpected embed_tokens shape {embed_shape:?}");
        }
        let (ebytes, edtype) = w.raw_bytes("model.embed_tokens.weight")?;
        let embed_bf16: Vec<u16> = match edtype {
            SafeDtype::BF16 => ebytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect(),
            SafeDtype::F32 => ebytes
                .chunks_exact(4)
                .map(|c| (f32::from_le_bytes([c[0], c[1], c[2], c[3]]).to_bits() >> 16) as u16)
                .collect(),
            other => bail!("embed_tokens: unsupported dtype {other:?}"),
        };
        let lm_head = if w.contains("lm_head.weight") {
            load_sharded_head(nn, &w, "lm_head.weight")?
        } else {
            load_sharded_head(nn, &w, "model.embed_tokens.weight")?
        };
        if lm_head.n != cfg.vocab_size || lm_head.k != cfg.hidden_size {
            bail!(
                "unexpected lm_head shape [{}, {}], expected [{}, {}]",
                lm_head.n,
                lm_head.k,
                cfg.vocab_size,
                cfg.hidden_size
            );
        }
        let norm = load_norm(nn, &w, "model.norm.weight")?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{i}");
            layers.push(QwenLayer {
                in_norm: load_norm(nn, &w, &format!("{p}.input_layernorm.weight"))?,
                post_norm: load_norm(nn, &w, &format!("{p}.post_attention_layernorm.weight"))?,
                q_proj: load_lin_any(nn, &w, &format!("{p}.self_attn.q_proj.weight"))?,
                k_proj: load_lin_any(nn, &w, &format!("{p}.self_attn.k_proj.weight"))?,
                v_proj: load_lin_any(nn, &w, &format!("{p}.self_attn.v_proj.weight"))?,
                o_proj: load_lin_any(nn, &w, &format!("{p}.self_attn.o_proj.weight"))?,
                q_norm: load_norm(nn, &w, &format!("{p}.self_attn.q_norm.weight"))?,
                k_norm: load_norm(nn, &w, &format!("{p}.self_attn.k_norm.weight"))?,
                gate_proj: load_lin_any(nn, &w, &format!("{p}.mlp.gate_proj.weight"))?,
                up_proj: load_lin_any(nn, &w, &format!("{p}.mlp.up_proj.weight"))?,
                down_proj: load_lin_any(nn, &w, &format!("{p}.mlp.down_proj.weight"))?,
            });
        }
        Ok(Self {
            cfg,
            tokenizer,
            embed_bf16,
            lm_head,
            norm,
            layers,
        })
    }

    fn embed_rows(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let d = self.cfg.hidden_size;
        let mut out = Vec::with_capacity(ids.len() * d);
        for &id in ids {
            let idx = id as usize;
            if idx >= self.cfg.vocab_size {
                bail!("qwen token id {idx} out of range {}", self.cfg.vocab_size);
            }
            let row = &self.embed_bf16[idx * d..(idx + 1) * d];
            for &b in row {
                out.push(f32::from_bits((b as u32) << 16));
            }
        }
        Ok(out)
    }

    /// Generate raw assistant text for `text_input` using greedy decoding.
    pub fn generate_raw(&self, nn: &Nn, text_input: &str, max_new_tokens: usize) -> Result<String> {
        if max_new_tokens == 0 {
            bail!("qwen max_new_tokens must be >= 1");
        }
        let prompt = format!("System: {SYSTEM_PROMPT}<|endoftext|>\nHuman: {text_input}<|endoftext|>\nAssistant:");
        let enc = self
            .tokenizer
            .encode(prompt, false)
            .map_err(|e| anyhow::anyhow!("qwen encode: {e}"))?;
        let prompt_ids = enc.get_ids();
        let prefill_len = prompt_ids.len();
        let max_len = prefill_len.saturating_add(max_new_tokens).min(MAX_ATTN_KEYS);
        if prefill_len >= max_len {
            bail!("qwen prompt len {prefill_len} exceeds max_len {max_len}");
        }

        let d = self.cfg.hidden_size;
        let qd = self.cfg.num_attention_heads * self.cfg.head_dim;
        let kvd = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let ff = self.cfg.intermediate_size;
        let h = self.cfg.num_attention_heads;
        let kvh = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let eps = self.cfg.rms_norm_eps;
        let theta = self.cfg.rope_theta;

        let k_cache: Vec<wgpu::Buffer> = (0..self.layers.len())
            .map(|i| nn.alloc(max_len * kvd, &format!("qwen.k{i}")))
            .collect();
        let v_cache: Vec<wgpu::Buffer> = (0..self.layers.len())
            .map(|i| nn.alloc(max_len * kvd, &format!("qwen.v{i}")))
            .collect();

        // Prefill
        let emb = self.embed_rows(prompt_ids)?;
        let n_d = prefill_len * d;
        let n_qd = prefill_len * qd;
        let n_kvd = prefill_len * kvd;
        let n_ff = prefill_len * ff;
        let mut cur = nn.upload(&emb, "qwen.x0");
        let mut alt = nn.alloc(n_d, "qwen.x_alt");
        let h_buf = nn.alloc(n_d, "qwen.h");
        let q_buf = nn.alloc(n_qd, "qwen.q");
        let qn_buf = nn.alloc(n_qd, "qwen.qn");
        let k_buf = nn.alloc(n_kvd, "qwen.k");
        let kn_buf = nn.alloc(n_kvd, "qwen.kn");
        let v_buf = nn.alloc(n_kvd, "qwen.v");
        let attn_buf = nn.alloc(n_qd, "qwen.attn");
        let o_buf = nn.alloc(n_d, "qwen.o");
        let x1_buf = nn.alloc(n_d, "qwen.x1");
        let gate_buf = nn.alloc(n_ff, "qwen.gate");
        let act_buf = nn.alloc(n_ff, "qwen.act");
        let up_buf = nn.alloc(n_ff, "qwen.up");
        let mul_buf = nn.alloc(n_ff, "qwen.mul");
        let down_buf = nn.alloc(n_d, "qwen.down");

        for (li, l) in self.layers.iter().enumerate() {
            let mut batch = nn.batch("qwen.prefill_layer");
            nn.rmsnorm(&mut batch, &cur, prefill_len, d, &l.in_norm, &h_buf, eps);
            nn.linear_rm(&mut batch, &h_buf, prefill_len, &l.q_proj, &q_buf, false);
            nn.linear_rm(&mut batch, &h_buf, prefill_len, &l.k_proj, &k_buf, false);
            nn.linear_rm(&mut batch, &h_buf, prefill_len, &l.v_proj, &v_buf, false);
            nn.rmsnorm(&mut batch, &q_buf, prefill_len * h, hd, &l.q_norm, &qn_buf, eps);
            nn.rmsnorm(&mut batch, &k_buf, prefill_len * kvh, hd, &l.k_norm, &kn_buf, eps);
            nn.rope(&mut batch, &qn_buf, prefill_len, h, hd, 0, theta, false);
            nn.rope(&mut batch, &kn_buf, prefill_len, kvh, hd, 0, theta, false);
            nn.copy(&mut batch, &kn_buf, 0, &k_cache[li], 0, n_kvd);
            nn.copy(&mut batch, &v_buf, 0, &v_cache[li], 0, n_kvd);
            nn.attn(&mut batch, &qn_buf, &kn_buf, &v_buf, prefill_len, prefill_len, h, kvh, hd, true, &attn_buf)?;
            nn.linear_rm(&mut batch, &attn_buf, prefill_len, &l.o_proj, &o_buf, false);
            nn.axpy(&mut batch, &cur, &o_buf, 1.0, n_d, &x1_buf);
            nn.rmsnorm(&mut batch, &x1_buf, prefill_len, d, &l.post_norm, &h_buf, eps);
            nn.linear_rm(&mut batch, &h_buf, prefill_len, &l.gate_proj, &gate_buf, false);
            nn.silu(&mut batch, &gate_buf, n_ff, &act_buf);
            nn.linear_rm(&mut batch, &h_buf, prefill_len, &l.up_proj, &up_buf, false);
            nn.mul(&mut batch, &act_buf, &up_buf, n_ff, &mul_buf);
            nn.linear_rm(&mut batch, &mul_buf, prefill_len, &l.down_proj, &down_buf, false);
            nn.axpy(&mut batch, &x1_buf, &down_buf, 1.0, n_d, &alt);
            batch.finish();
            std::mem::swap(&mut cur, &mut alt);
        }

        // Last token logits
        let last_x = nn.alloc(d, "qwen.last_x");
        let last_n = nn.alloc(d, "qwen.last_n");
        let logits_buf = nn.alloc(self.lm_head.max_shard_npad(), "qwen.logits");
        let mut batch = nn.batch("qwen.prefill_head");
        nn.copy(&mut batch, &cur, (prefill_len - 1) * d, &last_x, 0, d);
        nn.rmsnorm(&mut batch, &last_x, 1, d, &self.norm, &last_n, eps);
        batch.finish();
        let mut logits = self.lm_head.forward_row(nn, &last_n, &logits_buf)?;

        // Decode scratch
        let dx_a = nn.alloc(d, "qwen.dx_a");
        let dh = nn.alloc(d, "qwen.dh");
        let dq = nn.alloc(qd, "qwen.dq");
        let dqn = nn.alloc(qd, "qwen.dqn");
        let dk = nn.alloc(kvd, "qwen.dk");
        let dkn = nn.alloc(kvd, "qwen.dkn");
        let dv = nn.alloc(kvd, "qwen.dv");
        let dattn = nn.alloc(qd, "qwen.dattn");
        let dgate = nn.alloc(ff, "qwen.dgate");
        let dact = nn.alloc(ff, "qwen.dact");
        let dup = nn.alloc(ff, "qwen.dup");
        let dmul = nn.alloc(ff, "qwen.dmul");

        let mut output_ids = Vec::new();
        let limit = max_new_tokens.min(max_len - prefill_len);
        for step in 0..limit {
            let next = argmax(&logits);
            if next == self.cfg.eos_token_id {
                break;
            }
            output_ids.push(next);
            if step + 1 >= limit {
                break;
            }
            let pos = prefill_len + step;
            let row = self.embed_rows(&[next])?;
            nn.queue.write_buffer(&dx_a, 0, bytemuck::cast_slice(&row));
            let dc = &dx_a;
            let mut batch = nn.batch("qwen.decode_step");
            for (li, l) in self.layers.iter().enumerate() {
                nn.rmsnorm(&mut batch, dc, 1, d, &l.in_norm, &dh, eps);
                nn.linear_rm(&mut batch, &dh, 1, &l.q_proj, &dq, false);
                nn.linear_rm(&mut batch, &dh, 1, &l.k_proj, &dk, false);
                nn.linear_rm(&mut batch, &dh, 1, &l.v_proj, &dv, false);
                nn.rmsnorm(&mut batch, &dq, h, hd, &l.q_norm, &dqn, eps);
                nn.rmsnorm(&mut batch, &dk, kvh, hd, &l.k_norm, &dkn, eps);
                nn.rope(&mut batch, &dqn, 1, h, hd, pos, theta, false);
                nn.rope(&mut batch, &dkn, 1, kvh, hd, pos, theta, false);
                nn.copy(&mut batch, &dkn, 0, &k_cache[li], pos * kvd, kvd);
                nn.copy(&mut batch, &dv, 0, &v_cache[li], pos * kvd, kvd);
                nn.kv_attn_gqa_masked(&mut batch, &dqn, &k_cache[li], &v_cache[li], pos + 1, h, kvh, hd, 0, &dattn);
                nn.linear_rm(&mut batch, &dattn, 1, &l.o_proj, dc, true);
                nn.rmsnorm(&mut batch, dc, 1, d, &l.post_norm, &dh, eps);
                nn.linear_rm(&mut batch, &dh, 1, &l.gate_proj, &dgate, false);
                nn.silu(&mut batch, &dgate, ff, &dact);
                nn.linear_rm(&mut batch, &dh, 1, &l.up_proj, &dup, false);
                nn.mul(&mut batch, &dact, &dup, ff, &dmul);
                nn.linear_rm(&mut batch, &dmul, 1, &l.down_proj, dc, true);
            }
            nn.rmsnorm(&mut batch, dc, 1, d, &self.norm, &last_n, eps);
            batch.finish();
            logits = self.lm_head.forward_row(nn, &last_n, &logits_buf)?;
        }

        let start = output_ids
            .iter()
            .rposition(|&id| id == THINK_END_ID)
            .map(|p| p + 1)
            .unwrap_or(0);
        self.tokenizer
            .decode(&output_ids[start..], true)
            .map_err(|e| anyhow::anyhow!("qwen decode: {e}"))
    }

    /// Predict the 8-element emotion vector in order:
    /// `[happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]`.
    pub fn infer_vector(&self, nn: &Nn, text_input: &str) -> Result<[f32; 8]> {
        self.infer_vector_with_limit(nn, text_input, 256)
    }

    /// Predict the 8-element emotion vector with a configurable token cap (`1..=MAX_ATTN_KEYS`).
    pub fn infer_vector_with_limit(
        &self,
        nn: &Nn,
        text_input: &str,
        max_new_tokens: usize,
    ) -> Result<[f32; 8]> {
        if max_new_tokens == 0 {
            bail!("qwen max_new_tokens must be >= 1");
        }
        let raw = self.generate_raw(nn, text_input, max_new_tokens.min(MAX_ATTN_KEYS))?;
        Ok(parse_emotion_response(&raw, text_input))
    }
}

fn argmax(x: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in x.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

fn label_to_cn_key(s: &str) -> Option<&'static str> {
    let t = s.trim();
    for &(cn, _) in &CN_TO_EN {
        if t == cn {
            return Some(cn);
        }
    }
    let lower = t.to_ascii_lowercase();
    for &(cn, en) in &CN_TO_EN {
        if lower == en {
            return Some(cn);
        }
    }
    None
}

/// Exact port of `QwenEmotion.inference` post-processing and `convert()`.
pub fn parse_emotion_response(content: &str, text_input: &str) -> [f32; 8] {
    let mut scores: HashMap<String, f32> = HashMap::new();
    let mut alias_label: Option<&'static str> = None;

    if let Ok(val) = serde_json::from_str::<serde_json::Value>(content.trim()) {
        if let Some(s) = val.as_str() {
            alias_label = label_to_cn_key(s);
        } else if let Some(obj) = val.as_object() {
            for (k, v) in obj {
                if let Some(f) = v.as_f64() {
                    scores.insert(k.clone(), f as f32);
                } else if let Some(s) = v.as_str() {
                    if matches!(k.as_str(), "emotion" | "emotion_label" | "label" | "情感" | "情绪")
                    {
                        if alias_label.is_none() {
                            alias_label = label_to_cn_key(s);
                        }
                    } else if let Some(cn) = label_to_cn_key(s) {
                        if cn == k {
                            scores.insert(k.clone(), 1.0);
                        } else {
                            scores.insert(k.clone(), 0.0);
                            scores.insert(cn.to_string(), 1.0);
                        }
                    }
                }
            }
        }
    } else if let Ok(re) = Regex::new(r#"([^\s":.,]+?)"?\s*:\s*([\d.]+)"#) {
        for cap in re.captures_iter(content) {
            if let Ok(f) = cap[2].parse::<f32>() {
                scores.insert(cap[1].to_string(), f);
            }
        }
    }

    if let Some(cn) = alias_label {
        if DESIRED_ORDER.iter().all(|k| !scores.contains_key(*k)) {
            scores.insert(cn.to_string(), 1.0);
        }
    }

    let lower = text_input.to_ascii_lowercase();
    if MELANCHOLIC_WORDS.iter().any(|w| lower.contains(w)) {
        let sad = scores.get("悲伤").copied().unwrap_or(0.0);
        let mel = scores.get("低落").copied().unwrap_or(0.0);
        scores.insert("悲伤".to_string(), mel);
        scores.insert("低落".to_string(), sad);
    }

    let mut out = [0.0f32; 8];
    for (i, &cn) in DESIRED_ORDER.iter().enumerate() {
        let v = scores.get(cn).copied().unwrap_or(0.0);
        out[i] = v.clamp(0.0, 1.2);
    }
    if out.iter().all(|&v| v <= 0.0) {
        out[7] = 1.0; // default calm
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emotion_parser_handles_json_swap_clamp_and_fallback() {
        let v = parse_emotion_response(
            r#"{"高兴": 1.5, "愤怒": 0.0, "悲伤": 0.4, "恐惧": 0.0, "反感": 0.0, "低落": 0.1, "惊讶": 0.2, "自然": 0.0}"#,
            "我今天感到很低落",
        );
        assert_eq!(v[0], 1.2); // clamped
        assert_eq!(v[2], 0.1); // swapped with melancholic
        assert_eq!(v[5], 0.4);
        assert_eq!(v[6], 0.2);

        let f = parse_emotion_response("no emotion here", "普通的一天");
        assert_eq!(f, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);

        let a = parse_emotion_response(r#"{"emotion": "angry"}"#, "生气");
        assert_eq!(a[1], 1.0);
        assert_eq!(a[7], 0.0);
    }
}
