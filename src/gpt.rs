//! IndexTTS-2.5 GPT stage: speaker/emotion conditioning, GPT-2 backbone, and decoding.

use anyhow::{bail, Context, Result};
use std::collections::HashSet;
use std::path::Path;

use crate::nn::{f16_to_f32, f32_to_f16, Lin16, Lin16Rm, Nn, ShardedLin16K, MAX_ATTN_KEYS};
use crate::weights::{View, Weights};

pub const DIM: usize = 1280;
pub const HEADS: usize = 20;
pub const HD: usize = 64;
pub const MEL_VOCAB: usize = 8194;
pub const START_TEXT_TOKEN: u32 = 0;
pub const STOP_TEXT_TOKEN: u32 = 1;
pub const START_MEL_TOKEN: u32 = 8192;
pub const STOP_MEL_TOKEN: u32 = 8193;

const EMO_DIM: usize = 512;
const EMO_CONV_KS: usize = 15;
const EMO_CONV_W: usize = (1024 - 3) / 2 + 1; // 511
const PERC_DIM: usize = 1024;
const LN_EPS: f32 = 1e-5;

struct ConformerLayer {
    norm_mha_w: wgpu::Buffer,
    norm_mha_b: wgpu::Buffer,
    linear_q: Lin16,
    linear_k: Lin16,
    linear_v: Lin16,
    linear_out: Lin16,
    linear_pos: Lin16,
    pos_bias_u_wb: wgpu::Buffer,
    pos_bias_v_wb: wgpu::Buffer,
    norm_conv_w: wgpu::Buffer,
    norm_conv_b: wgpu::Buffer,
    pw1: Lin16,
    dw_w: Vec<f32>,
    dw_b: Vec<f32>,
    conv_norm_w: wgpu::Buffer,
    conv_norm_b: wgpu::Buffer,
    pw2: Lin16,
    norm_ff_w: wgpu::Buffer,
    norm_ff_b: wgpu::Buffer,
    ff_w1: Lin16,
    ff_w2: Lin16,
    norm_final_w: wgpu::Buffer,
    norm_final_b: wgpu::Buffer,
}

struct ConformerEncoder {
    conv_w: Lin16,
    conv_b: wgpu::Buffer,
    out: ShardedLin16K,
    pos_pe: Vec<f32>,
    pos_pe_max: usize,
    heads: usize,
    hd: usize,
    ff_dim: usize,
    layers: Vec<ConformerLayer>,
    after_norm_w: wgpu::Buffer,
    after_norm_b: wgpu::Buffer,
}

struct PerceiverLayer {
    to_q: Lin16,
    to_k: Lin16,
    to_v: Lin16,
    to_out: Lin16,
    ff0: Lin16,
    ff2: Lin16,
}

struct PerceiverResampler {
    latents: wgpu::Buffer,
    proj_context: Lin16,
    layers: Vec<PerceiverLayer>,
    norm_gamma: wgpu::Buffer,
    num_latents: usize,
    dim: usize,
    heads: usize,
    hd: usize,
    inner: usize,
    ff1_pad: usize,
    inner_pad: usize,
}

struct GptBlock {
    ln1_w: wgpu::Buffer,
    ln1_b: wgpu::Buffer,
    c_attn: Lin16Rm,
    c_proj: Lin16Rm,
    ln2_w: wgpu::Buffer,
    ln2_b: wgpu::Buffer,
    c_fc: Lin16Rm,
    c_proj_mlp: Lin16Rm,
}

pub struct GptModel {
    is_v2: bool,
    spk_emb_proj: Option<Lin16>,
    spk_conformer: Option<ConformerEncoder>,
    spk_perceiver: Option<PerceiverResampler>,
    speed_emb: Option<Vec<u16>>,
    emo_conformer: ConformerEncoder,
    emo_perceiver: PerceiverResampler,
    emovec_layer: Lin16,
    emo_layer: Lin16,
    blocks: Vec<GptBlock>,
    ln_f_w: wgpu::Buffer,
    ln_f_b: wgpu::Buffer,
    final_norm_w: wgpu::Buffer,
    final_norm_b: wgpu::Buffer,
    mel_head: Lin16Rm,
    text_emb: Vec<u16>,
    text_emb_rows: usize,
    lang_emb: Option<(Vec<u16>, usize)>,
    mel_emb: Vec<u16>,
    mel_emb_rows: usize,
    mel_pos_emb: Vec<u16>,
    mel_pos_rows: usize,
    text_pos_emb: Vec<u16>,
    text_pos_rows: usize,
}

/// Prepared prompt tensors for GPT prefill and decoding.
#[derive(Clone)]
pub struct GptInputs {
    pub input_ids: Vec<u32>,
    pub inputs_embeds: Vec<f32>,
    pub embeds_len: usize,
    pub key_start: usize,
}

/// Intermediate hidden states and logits returned for parity testing.
pub struct PrefillDebug {
    pub hs0: Vec<f32>,
    pub hs1: Vec<f32>,
    pub hs12: Vec<f32>,
    pub hs23: Vec<f32>,
    pub hs24: Vec<f32>,
    pub logits: Vec<f32>,
}

/// Sampling parameters matching IndexTTS-2.5 defaults.
#[derive(Debug, Clone)]
pub struct GptSampling {
    pub do_sample: bool,
    pub top_p: f32,
    pub top_k: usize,
    pub temperature: f32,
    pub num_beams: usize,
    pub repetition_penalty: f32,
    pub length_penalty: f32,
    pub max_mel_tokens: usize,
    pub typical_sampling: bool,
    pub typical_mass: f32,
    pub seed: Option<u64>,
}

impl Default for GptSampling {
    fn default() -> Self {
        Self {
            do_sample: true,
            top_p: 0.8,
            top_k: 30,
            temperature: 0.8,
            num_beams: 3,
            repetition_penalty: 10.0,
            length_penalty: 0.0,
            max_mel_tokens: 1500,
            typical_sampling: false,
            typical_mass: 0.9,
            seed: None,
        }
    }
}

struct KvCache {
    k: Vec<wgpu::Buffer>,
    v: Vec<wgpu::Buffer>,
    #[allow(dead_code)]
    max_len: usize,
}

impl KvCache {
    fn new(nn: &Nn, layers: usize, max_len: usize) -> Self {
        let k = (0..layers)
            .map(|i| nn.alloc(max_len * DIM, &format!("gpt.kv.k{i}")))
            .collect();
        let v = (0..layers)
            .map(|i| nn.alloc(max_len * DIM, &format!("gpt.kv.v{i}")))
            .collect();
        Self { k, v, max_len }
    }
}

/// Shared-prefix f16-packed (`u32`) KV cache with token-level beam ancestry table.
/// Eliminates prefill duplication, halves KV VRAM/bandwidth, and avoids all GPU
/// reorder copies during beam search.
struct BeamKvCache {
    k: Vec<wgpu::Buffer>,
    v: Vec<wgpu::Buffer>,
    ancestry: wgpu::Buffer,
    prefix_len: usize,
    max_new: usize,
    beams: usize,
}

impl BeamKvCache {
    fn new(nn: &Nn, layers: usize, prefix_len: usize, max_new: usize, beams: usize) -> Self {
        let rows = prefix_len + max_new * beams;
        let words_per_row = DIM / 2;
        let k = (0..layers)
            .map(|i| nn.alloc(rows * words_per_row, &format!("gpt.bkv.k{i}")))
            .collect();
        let v = (0..layers)
            .map(|i| nn.alloc(rows * words_per_row, &format!("gpt.bkv.v{i}")))
            .collect();
        let ancestry = nn.alloc((beams * max_new).max(1), "gpt.bkv.anc");
        Self { k, v, ancestry, prefix_len, max_new, beams }
    }
}

fn load_lin(
    nn: &Nn,
    w: &Weights,
    prefix: &str,
    bias: bool,
    already_kn: bool,
) -> Result<Lin16> {
    let wv = w.require(&format!("{prefix}.weight"))?;
    let bv = if bias {
        Some(w.require(&format!("{prefix}.bias"))?)
    } else {
        None
    };
    nn.lin16(&wv, bv.as_ref(), already_kn)
}

fn load_lin_rm(
    nn: &Nn,
    w: &Weights,
    prefix: &str,
    bias: bool,
    already_kn: bool,
) -> Result<Lin16Rm> {
    let wv = w.require(&format!("{prefix}.weight"))?;
    let bv = if bias {
        Some(w.require(&format!("{prefix}.bias"))?)
    } else {
        None
    };
    nn.lin16_rm(&wv, bv.as_ref(), already_kn)
}

fn load_lin_view(
    nn: &Nn,
    w: &Weights,
    prefix: &str,
    shape: Vec<usize>,
    bias: bool,
) -> Result<Lin16> {
    let raw = w.require(&format!("{prefix}.weight"))?;
    let expected: usize = shape.iter().product();
    if raw.data.len() != expected {
        bail!("{prefix}.weight: len {} != {expected}", raw.data.len());
    }
    let wv = View {
        shape,
        data: raw.data,
    };
    let bv = if bias {
        Some(w.require(&format!("{prefix}.bias"))?)
    } else {
        None
    };
    nn.lin16(&wv, bv.as_ref(), false)
}

fn load_ln(nn: &Nn, w: &Weights, prefix: &str) -> Result<(wgpu::Buffer, wgpu::Buffer)> {
    let wv = w.require(&format!("{prefix}.weight"))?;
    let bv = w.require(&format!("{prefix}.bias"))?;
    Ok((
        nn.upload(wv.data, &format!("{prefix}.w")),
        nn.upload(bv.data, &format!("{prefix}.b")),
    ))
}

fn upload_bias_wb(nn: &Nn, bias: &[f32], label: &str) -> wgpu::Buffer {
    let mut wb = Vec::with_capacity(bias.len() * 2);
    wb.extend(std::iter::repeat_n(1.0f32, bias.len()));
    wb.extend_from_slice(bias);
    nn.upload(&wb, label)
}

fn load_table(w: &Weights, name: &str) -> Result<(Vec<u16>, usize)> {
    let v = w.require(name)?;
    let (rows, cols) = v.mat(name)?;
    if cols != DIM {
        bail!("{name}: expected embedding dim {DIM}, got {cols}");
    }
    Ok((v.data.iter().map(|&x| f32_to_f16(x)).collect(), rows))
}

fn load_conformer(
    nn: &Nn,
    w: &Weights,
    ep: &str,
    label: &str,
) -> Result<ConformerEncoder> {
    let conv_w = load_lin_view(nn, w, &format!("{ep}.embed.conv.0"), vec![EMO_DIM, 9], false)?;
    let conv_b = nn.upload(
        w.require(&format!("{ep}.embed.conv.0.bias"))?.data,
        &format!("{label}.conv.b"),
    );
    let out_w = w.require(&format!("{ep}.embed.out.0.weight"))?;
    let out_b = w.require(&format!("{ep}.embed.out.0.bias"))?;
    let out = nn.sharded_lin16_k(&out_w, Some(&out_b))?;
    let pe_v = w.require(&format!("{ep}.embed.pos_enc.pe"))?;
    if pe_v.shape.len() != 3 || pe_v.shape[0] != 1 || pe_v.shape[2] != EMO_DIM {
        bail!("{ep}: unexpected pos_enc.pe shape {:?}", pe_v.shape);
    }
    let pos_pe_max = pe_v.shape[1];
    let pos_pe = pe_v.data.to_vec();

    let mut layers = Vec::new();
    let mut heads = 0usize;
    let mut ff_dim = 0usize;
    let mut li = 0usize;
    while w.contains(&format!("{ep}.encoders.{li}.norm_mha.weight")) {
        let p = format!("{ep}.encoders.{li}");
        let (norm_mha_w, norm_mha_b) = load_ln(nn, w, &format!("{p}.norm_mha"))?;
        let linear_q = load_lin(nn, w, &format!("{p}.self_attn.linear_q"), true, false)?;
        let linear_k = load_lin(nn, w, &format!("{p}.self_attn.linear_k"), true, false)?;
        let linear_v = load_lin(nn, w, &format!("{p}.self_attn.linear_v"), true, false)?;
        let linear_out = load_lin(nn, w, &format!("{p}.self_attn.linear_out"), true, false)?;
        let linear_pos = load_lin(nn, w, &format!("{p}.self_attn.linear_pos"), false, false)?;
        let pos_u = w.require(&format!("{p}.self_attn.pos_bias_u"))?;
        let pos_v = w.require(&format!("{p}.self_attn.pos_bias_v"))?;
        if pos_u.data.len() != EMO_DIM || pos_v.data.len() != EMO_DIM {
            bail!("{p}: pos_bias len != {EMO_DIM}");
        }
        let layer_heads = pos_u.shape[0];
        if layer_heads == 0 || EMO_DIM % layer_heads != 0 {
            bail!("{p}: invalid pos_bias_u heads shape {:?}", pos_u.shape);
        }
        if heads == 0 {
            heads = layer_heads;
        }
        let pos_bias_u_wb = upload_bias_wb(nn, pos_u.data, &format!("{label}.pos_u"));
        let pos_bias_v_wb = upload_bias_wb(nn, pos_v.data, &format!("{label}.pos_v"));

        let (norm_conv_w, norm_conv_b) = load_ln(nn, w, &format!("{p}.norm_conv"))?;
        let pw1 = load_lin_view(
            nn,
            w,
            &format!("{p}.conv_module.pointwise_conv1"),
            vec![EMO_DIM * 2, EMO_DIM],
            true,
        )?;
        let dw_w = w
            .require(&format!("{p}.conv_module.depthwise_conv.weight"))?
            .data
            .to_vec();
        let dw_b = w
            .require(&format!("{p}.conv_module.depthwise_conv.bias"))?
            .data
            .to_vec();
        if dw_w.len() != EMO_DIM * EMO_CONV_KS || dw_b.len() != EMO_DIM {
            bail!("{p}: unexpected depthwise_conv shapes");
        }
        let (conv_norm_w, conv_norm_b) = load_ln(nn, w, &format!("{p}.conv_module.norm"))?;
        let pw2 = load_lin_view(
            nn,
            w,
            &format!("{p}.conv_module.pointwise_conv2"),
            vec![EMO_DIM, EMO_DIM],
            true,
        )?;

        let (norm_ff_w, norm_ff_b) = load_ln(nn, w, &format!("{p}.norm_ff"))?;
        let ff_w1 = load_lin(nn, w, &format!("{p}.feed_forward.w_1"), true, false)?;
        let ff_w2 = load_lin(nn, w, &format!("{p}.feed_forward.w_2"), true, false)?;
        if ff_dim == 0 {
            ff_dim = ff_w1.npad;
        }
        let (norm_final_w, norm_final_b) = load_ln(nn, w, &format!("{p}.norm_final"))?;
        layers.push(ConformerLayer {
            norm_mha_w,
            norm_mha_b,
            linear_q,
            linear_k,
            linear_v,
            linear_out,
            linear_pos,
            pos_bias_u_wb,
            pos_bias_v_wb,
            norm_conv_w,
            norm_conv_b,
            pw1,
            dw_w,
            dw_b,
            conv_norm_w,
            conv_norm_b,
            pw2,
            norm_ff_w,
            norm_ff_b,
            ff_w1,
            ff_w2,
            norm_final_w,
            norm_final_b,
        });
        li += 1;
    }
    if layers.is_empty() {
        bail!("no {ep} layers found");
    }
    let (after_norm_w, after_norm_b) = load_ln(nn, w, &format!("{ep}.after_norm"))?;
    Ok(ConformerEncoder {
        conv_w,
        conv_b,
        out,
        pos_pe,
        pos_pe_max,
        heads,
        hd: EMO_DIM / heads,
        ff_dim,
        layers,
        after_norm_w,
        after_norm_b,
    })
}

fn load_perceiver(
    nn: &Nn,
    w: &Weights,
    pp: &str,
    label: &str,
) -> Result<PerceiverResampler> {
    let lat_v = w.require(&format!("{pp}.latents"))?;
    if lat_v.shape.len() != 2 {
        bail!("{pp}.latents: expected 2D shape, got {:?}", lat_v.shape);
    }
    let num_latents = lat_v.shape[0];
    let dim = lat_v.shape[1];
    let latents = nn.upload(lat_v.data, &format!("{label}.latents"));
    let proj_context = load_lin(nn, w, &format!("{pp}.proj_context"), true, false)?;
    let mut layers = Vec::new();
    let mut heads = 0usize;
    let mut hd = 64usize;
    let mut inner = 0usize;
    let mut ff1_pad = 0usize;
    let mut inner_pad = 0usize;
    let mut pi = 0usize;
    while w.contains(&format!("{pp}.layers.{pi}.0.to_q.weight")) {
        let p = format!("{pp}.layers.{pi}");
        let to_q = load_lin(nn, w, &format!("{p}.0.to_q"), false, false)?;
        let q_raw = w.require(&format!("{p}.0.to_q.weight"))?;
        let (q_out, q_in) = q_raw.mat(&format!("{p}.0.to_q.weight"))?;
        if q_in != dim || q_out % hd != 0 {
            bail!("{p}.0.to_q.weight: unexpected shape ({q_out}, {q_in}) for dim={dim}");
        }
        let kv_raw = w.require(&format!("{p}.0.to_kv.weight"))?;
        let (kv_out, kv_in) = kv_raw.mat(&format!("{p}.0.to_kv.weight"))?;
        if kv_out != q_out * 2 || kv_in != dim {
            bail!("{p}.0.to_kv.weight: unexpected shape ({kv_out}, {kv_in})");
        }
        if heads == 0 {
            heads = q_out / hd;
            hd = 64;
        }
        let half = q_out * kv_in;
        let k_view = View {
            shape: vec![q_out, kv_in],
            data: &kv_raw.data[..half],
        };
        let v_view = View {
            shape: vec![q_out, kv_in],
            data: &kv_raw.data[half..],
        };
        let to_k = nn.lin16(&k_view, None, false)?;
        let to_v = nn.lin16(&v_view, None, false)?;
        let to_out = load_lin(nn, w, &format!("{p}.0.to_out"), false, false)?;
        let ff0_raw = w.require(&format!("{p}.1.0.weight"))?;
        let (ff0_out, _) = ff0_raw.mat(&format!("{p}.1.0.weight"))?;
        if ff0_out % 2 != 0 {
            bail!("{p}.1.0.weight: expected even out_dim, got {ff0_out}");
        }
        let layer_inner = ff0_out / 2;
        let ff0 = load_lin(nn, w, &format!("{p}.1.0"), true, false)?;
        let ff2 = load_lin(nn, w, &format!("{p}.1.2"), true, false)?;
        if inner == 0 {
            inner = layer_inner;
            ff1_pad = ff0.npad;
            inner_pad = ff2.k;
        }
        layers.push(PerceiverLayer {
            to_q,
            to_k,
            to_v,
            to_out,
            ff0,
            ff2,
        });
        pi += 1;
    }
    if layers.is_empty() {
        bail!("no {pp} layers found");
    }
    let norm_gamma = nn.upload(
        w.require(&format!("{pp}.norm.gamma"))?.data,
        &format!("{label}.norm.gamma"),
    );
    Ok(PerceiverResampler {
        latents,
        proj_context,
        layers,
        norm_gamma,
        num_latents,
        dim,
        heads,
        hd,
        inner,
        ff1_pad,
        inner_pad,
    })
}

impl GptModel {
    pub fn load(nn: &Nn, path: &Path) -> Result<Self> {
        let w = Weights::open_filtered(path, |name| !name.starts_with("text_head."))?;
        let is_v2 = w.contains("speed_emb.weight") || w.contains("conditioning_encoder.embed.conv.0.weight");

        let (spk_emb_proj, spk_conformer, spk_perceiver, speed_emb, lang_emb) = if is_v2 {
            let sc = load_conformer(nn, &w, "conditioning_encoder", "spk")?;
            let sp = load_perceiver(nn, &w, "perceiver_encoder", "spk_perc")?;
            let (se, se_rows) = load_table(&w, "speed_emb.weight")?;
            if se_rows != 2 {
                bail!("speed_emb.weight: expected 2 rows, got {se_rows}");
            }
            (None, Some(sc), Some(sp), Some(se), None)
        } else {
            let proj = load_lin(nn, &w, "spk_emb_proj", true, false)?;
            let le = load_table(&w, "lang_embedding.weight")?;
            (Some(proj), None, None, None, Some(le))
        };

        let emo_conformer = load_conformer(nn, &w, "emo_conditioning_encoder", "emo")?;
        let emo_perceiver = load_perceiver(nn, &w, "emo_perceiver_encoder", "perc")?;
        let emovec_layer = load_lin(nn, &w, "emovec_layer", true, false)?;
        let emo_layer = load_lin(nn, &w, "emo_layer", true, false)?;

        // GPT-2 blocks (HF Conv1D weights are [k, n] -> already_kn = true).
        let mut blocks = Vec::new();
        let mut bi = 0usize;
        while w.contains(&format!("gpt.h.{bi}.ln_1.weight")) {
            let p = format!("gpt.h.{bi}");
            let (ln1_w, ln1_b) = load_ln(nn, &w, &format!("{p}.ln_1"))?;
            let c_attn = load_lin_rm(nn, &w, &format!("{p}.attn.c_attn"), true, true)?;
            let c_proj = load_lin_rm(nn, &w, &format!("{p}.attn.c_proj"), true, true)?;
            let (ln2_w, ln2_b) = load_ln(nn, &w, &format!("{p}.ln_2"))?;
            let c_fc = load_lin_rm(nn, &w, &format!("{p}.mlp.c_fc"), true, true)?;
            let c_proj_mlp = load_lin_rm(nn, &w, &format!("{p}.mlp.c_proj"), true, true)?;
            blocks.push(GptBlock {
                ln1_w,
                ln1_b,
                c_attn,
                c_proj,
                ln2_w,
                ln2_b,
                c_fc,
                c_proj_mlp,
            });
            bi += 1;
        }
        if blocks.is_empty() {
            bail!("no gpt.h.* blocks found in {}", path.display());
        }
        let (ln_f_w, ln_f_b) = load_ln(nn, &w, "gpt.ln_f")?;
        let (final_norm_w, final_norm_b) = load_ln(nn, &w, "final_norm")?;
        let mel_head = load_lin_rm(nn, &w, "mel_head", true, false)?;

        let (text_emb, text_emb_rows) = load_table(&w, "text_embedding.weight")?;
        let (mel_emb, mel_emb_rows) = load_table(&w, "mel_embedding.weight")?;
        let (mel_pos_emb, mel_pos_rows) = load_table(&w, "mel_pos_embedding.emb.weight")?;
        let (text_pos_emb, text_pos_rows) = load_table(&w, "text_pos_embedding.emb.weight")?;

        Ok(Self {
            is_v2,
            spk_emb_proj,
            spk_conformer,
            spk_perceiver,
            speed_emb,
            emo_conformer,
            emo_perceiver,
            emovec_layer,
            emo_layer,
            blocks,
            ln_f_w,
            ln_f_b,
            final_norm_w,
            final_norm_b,
            mel_head,
            text_emb,
            text_emb_rows,
            lang_emb,
            mel_emb,
            mel_emb_rows,
            mel_pos_emb,
            mel_pos_rows,
            text_pos_emb,
            text_pos_rows,
        })
    }

    pub fn is_v2(&self) -> bool {
        self.is_v2
    }

    pub fn num_layers(&self) -> usize {
        self.blocks.len()
    }

    /// Project CAMPPlus style `[192]` -> speaker latent `[1280]` (IndexTTS-2.5).
    pub fn spk_latent(&self, nn: &Nn, style: &[f32]) -> Result<Vec<f32>> {
        let proj = self
            .spk_emb_proj
            .as_ref()
            .context("spk_latent requires IndexTTS-2.5 checkpoint (spk_emb_proj)")?;
        if style.len() != 192 {
            bail!("spk_latent: expected style len 192, got {}", style.len());
        }
        let x = nn.upload(style, "gpt.style");
        let y = nn.alloc(proj.npad, "gpt.spk_lat");
        let mut batch = nn.batch("gpt.spk_latent");
        nn.linear(&mut batch, &x, 1, proj, &y, false);
        batch.finish();
        let mut out = nn.download(&y, proj.npad)?;
        out.truncate(DIM);
        Ok(out)
    }

    /// Conformer speaker conditioning encoder (IndexTTS-2.0): `[t, 1024]` -> `[h', 512]`.
    pub fn spk_conformer_forward(
        &self,
        nn: &Nn,
        w2v_emb: &[f32],
        t: usize,
    ) -> Result<(Vec<f32>, usize)> {
        let ec = self
            .spk_conformer
            .as_ref()
            .context("spk_conformer_forward requires IndexTTS-2.0 checkpoint")?;
        self.run_conformer(nn, ec, w2v_emb, t, "spk")
    }

    /// Speaker Perceiver resampler (IndexTTS-2.0): `[h_out, 512]` -> `[32, 1280]`.
    pub fn spk_perceiver_forward(
        &self,
        nn: &Nn,
        enc_out: &[f32],
        h_out: usize,
    ) -> Result<Vec<f32>> {
        let ep = self
            .spk_perceiver
            .as_ref()
            .context("spk_perceiver_forward requires IndexTTS-2.0 checkpoint")?;
        self.run_perceiver(nn, ep, enc_out, h_out, "spk_perc")
    }

    /// Conformer emotion conditioning encoder: w2v_emb `[t, 1024]` -> `[h', 512]`.
    pub fn emo_conformer_forward(
        &self,
        nn: &Nn,
        w2v_emb: &[f32],
        t: usize,
    ) -> Result<(Vec<f32>, usize)> {
        self.run_conformer(nn, &self.emo_conformer, w2v_emb, t, "emo")
    }

    fn run_conformer(
        &self,
        nn: &Nn,
        ec: &ConformerEncoder,
        w2v_emb: &[f32],
        t: usize,
        label: &str,
    ) -> Result<(Vec<f32>, usize)> {
        if w2v_emb.len() != t * 1024 {
            bail!(
                "{label}_conformer: expected len {} for t={t}, got {}",
                t * 1024,
                w2v_emb.len()
            );
        }
        if t < 3 {
            bail!("{label}_conformer: input length {t} < 3");
        }
        let h_out = (t - 3) / 2 + 1;
        if h_out > 1024 {
            bail!("{label}_conformer: subsampled length {h_out} exceeds rel_attn limit 1024");
        }
        if h_out > ec.pos_pe_max {
            bail!(
                "{label}_conformer: subsampled length {h_out} exceeds pos_pe len {}",
                ec.pos_pe_max
            );
        }
        let per_h_bytes = EMO_CONV_W
            .checked_mul(EMO_DIM)
            .and_then(|v| v.checked_mul(std::mem::size_of::<f32>()))
            .context("conformer: embed byte size overflow")? as u64;
        let embed_budget = nn.max_storage_binding_size().min(64 * 1024 * 1024);
        let chunk_h = ((embed_budget / per_h_bytes).max(1) as usize).min(h_out);
        let max_chunk_rows = chunk_h * EMO_CONV_W;

        nn.check_bind_limit(max_chunk_rows * EMO_DIM, "conf.conv_out")?;
        nn.check_bind_limit(chunk_h * EMO_DIM * EMO_CONV_W, "conf.perm_out")?;
        nn.check_bind_limit(max_chunk_rows * 12, "conf.patches")?;
        nn.check_bind_limit(h_out * EMO_DIM, "conf.x0")?;
        nn.check_bind_limit(h_out * EMO_DIM, "conf.pos_emb")?;

        let x0 = nn.alloc(h_out * EMO_DIM, "conf.x0");
        let x_scaled = nn.alloc(h_out * EMO_DIM, "conf.x_scaled");
        let pos_buf = nn.upload(&ec.pos_pe[..h_out * EMO_DIM], "conf.pos_emb");
        let conv_out = nn.alloc(max_chunk_rows * EMO_DIM, "conf.conv_out");
        let perm_out = nn.alloc(chunk_h * EMO_DIM * EMO_CONV_W, "conf.perm_out");
        let x0_chunk = (chunk_h < h_out).then(|| nn.alloc(chunk_h * EMO_DIM, "conf.x0_chunk"));

        let mut patches = vec![0.0f32; max_chunk_rows * 12];
        for oh0 in (0..h_out).step_by(chunk_h) {
            let ch = (h_out - oh0).min(chunk_h);
            let rows = ch * EMO_CONV_W;
            for local_oh in 0..ch {
                let ih0 = (oh0 + local_oh) * 2;
                for ow in 0..EMO_CONV_W {
                    let iw0 = ow * 2;
                    let dst = (local_oh * EMO_CONV_W + ow) * 12;
                    for kh in 0..3 {
                        let row_off = (ih0 + kh) * 1024 + iw0;
                        let base = dst + kh * 3;
                        patches[base] = w2v_emb[row_off];
                        patches[base + 1] = w2v_emb[row_off + 1];
                        patches[base + 2] = w2v_emb[row_off + 2];
                    }
                }
            }
            let patch_buf = nn.upload(&patches[..rows * 12], "conf.patches");
            let mut batch = nn.batch("gpt.conformer_embed");
            nn.linear(&mut batch, &patch_buf, rows, &ec.conv_w, &conv_out, false);
            nn.permute_relu(
                &mut batch,
                &conv_out,
                ch,
                EMO_CONV_W,
                EMO_DIM,
                &ec.conv_b,
                &perm_out,
            );
            if let Some(ref xc) = x0_chunk {
                nn.linear_k_sharded(&mut batch, &perm_out, ch, &ec.out, xc, false);
                nn.copy(&mut batch, xc, 0, &x0, oh0 * EMO_DIM, ch * EMO_DIM);
            } else {
                nn.linear_k_sharded(&mut batch, &perm_out, ch, &ec.out, &x0, false);
            }
            batch.finish();
        }
        drop(patches);
        drop(conv_out);
        drop(perm_out);
        drop(x0_chunk);

        let mut batch = nn.batch("gpt.conformer_scale");
        nn.scale(
            &mut batch,
            &x0,
            h_out * EMO_DIM,
            (EMO_DIM as f32).sqrt(),
            0.0,
            &x_scaled,
        );
        batch.finish();

        let n512 = h_out * EMO_DIM;
        let n1024 = h_out * EMO_DIM * 2;
        let n_ff = h_out * ec.ff_dim;
        let h_buf = nn.alloc(n512, "conf.h");
        let q_buf = nn.alloc(n512, "conf.q");
        let k_buf = nn.alloc(n512, "conf.k");
        let v_buf = nn.alloc(n512, "conf.v");
        let qu_buf = nn.alloc(n512, "conf.qu");
        let qv_buf = nn.alloc(n512, "conf.qv");
        let p_buf = nn.alloc(n512, "conf.p");
        let attn_buf = nn.alloc(n512, "conf.attn");
        let o_buf = nn.alloc(n512, "conf.o");
        let x1_buf = nn.alloc(n512, "conf.x1");
        let pw1_buf = nn.alloc(n1024, "conf.pw1");
        let glu_buf = nn.alloc(n512, "conf.glu");
        let dw_buf = nn.alloc(n512, "conf.dw");
        let silu_buf = nn.alloc(n512, "conf.silu");
        let pw2_buf = nn.alloc(n512, "conf.pw2");
        let x2_buf = nn.alloc(n512, "conf.x2");
        let ff1_buf = nn.alloc(n_ff, "conf.ff1");
        let ff_act_buf = nn.alloc(n_ff, "conf.ff_act");
        let ff2_buf = nn.alloc(n512, "conf.ff2");
        let x3_buf = nn.alloc(n512, "conf.x3");
        let x_next = nn.alloc(n512, "conf.x_next");

        let mut cur = x_scaled;
        let mut alt = x_next;
        for layer in &ec.layers {
            let mut batch = nn.batch("gpt.conformer_layer");
            nn.layernorm(&mut batch, &cur, h_out, EMO_DIM, &layer.norm_mha_w, &layer.norm_mha_b, &h_buf, LN_EPS);
            nn.linear(&mut batch, &h_buf, h_out, &layer.linear_q, &q_buf, false);
            nn.linear(&mut batch, &h_buf, h_out, &layer.linear_k, &k_buf, false);
            nn.linear(&mut batch, &h_buf, h_out, &layer.linear_v, &v_buf, false);
            nn.affine_col(&mut batch, &q_buf, h_out, EMO_DIM, &layer.pos_bias_u_wb, 0, &qu_buf);
            nn.affine_col(&mut batch, &q_buf, h_out, EMO_DIM, &layer.pos_bias_v_wb, 0, &qv_buf);
            nn.linear(&mut batch, &pos_buf, h_out, &layer.linear_pos, &p_buf, false);
            nn.rel_attn(&mut batch, &qu_buf, &qv_buf, &k_buf, &p_buf, &v_buf, h_out, ec.heads, ec.hd, &attn_buf);
            nn.linear(&mut batch, &attn_buf, h_out, &layer.linear_out, &o_buf, false);
            nn.axpy(&mut batch, &cur, &o_buf, 1.0, n512, &x1_buf);
            nn.layernorm(&mut batch, &x1_buf, h_out, EMO_DIM, &layer.norm_conv_w, &layer.norm_conv_b, &h_buf, LN_EPS);
            nn.linear(&mut batch, &h_buf, h_out, &layer.pw1, &pw1_buf, false);
            nn.glu(&mut batch, &pw1_buf, h_out, EMO_DIM, &glu_buf);
            nn.dwconv1d(&mut batch, &glu_buf, h_out, EMO_DIM, EMO_CONV_KS, &layer.dw_w, &layer.dw_b, &dw_buf);
            nn.layernorm(&mut batch, &dw_buf, h_out, EMO_DIM, &layer.conv_norm_w, &layer.conv_norm_b, &h_buf, LN_EPS);
            nn.silu(&mut batch, &h_buf, n512, &silu_buf);
            nn.linear(&mut batch, &silu_buf, h_out, &layer.pw2, &pw2_buf, false);
            nn.axpy(&mut batch, &x1_buf, &pw2_buf, 1.0, n512, &x2_buf);
            nn.layernorm(&mut batch, &x2_buf, h_out, EMO_DIM, &layer.norm_ff_w, &layer.norm_ff_b, &h_buf, LN_EPS);
            nn.linear(&mut batch, &h_buf, h_out, &layer.ff_w1, &ff1_buf, false);
            nn.silu(&mut batch, &ff1_buf, n_ff, &ff_act_buf);
            nn.linear(&mut batch, &ff_act_buf, h_out, &layer.ff_w2, &ff2_buf, false);
            nn.axpy(&mut batch, &x2_buf, &ff2_buf, 1.0, n512, &x3_buf);
            nn.layernorm(&mut batch, &x3_buf, h_out, EMO_DIM, &layer.norm_final_w, &layer.norm_final_b, &alt, LN_EPS);
            batch.finish();
            std::mem::swap(&mut cur, &mut alt);
        }

        let out_buf = nn.alloc(n512, "conf.after_norm");
        let mut batch = nn.batch("gpt.conformer_after_norm");
        nn.layernorm(&mut batch, &cur, h_out, EMO_DIM, &ec.after_norm_w, &ec.after_norm_b, &out_buf, LN_EPS);
        batch.finish();
        Ok((nn.download(&out_buf, n512)?, h_out))
    }

    /// Perceiver resampler: enc_out `[h_out, 512]` -> `[1024]`.
    pub fn emo_perceiver_forward(
        &self,
        nn: &Nn,
        enc_out: &[f32],
        h_out: usize,
    ) -> Result<Vec<f32>> {
        self.run_perceiver(nn, &self.emo_perceiver, enc_out, h_out, "emo_perc")
    }

    fn run_perceiver(
        &self,
        nn: &Nn,
        ep: &PerceiverResampler,
        enc_out: &[f32],
        h_out: usize,
        label: &str,
    ) -> Result<Vec<f32>> {
        if enc_out.len() != h_out * EMO_DIM {
            bail!(
                "{label}: expected len {} for h_out={h_out}, got {}",
                h_out * EMO_DIM,
                enc_out.len()
            );
        }
        let nl = ep.num_latents;
        let dim = ep.dim;
        let tk = h_out + nl;
        if tk > MAX_ATTN_KEYS {
            bail!("{label}: context len {tk} exceeds {MAX_ATTN_KEYS}");
        }
        let inner_attn = ep.heads * ep.hd;
        let n_lat = nl * dim;
        let enc_buf = nn.upload(enc_out, "perc.enc");
        let ctx_buf = nn.alloc(h_out * dim, "perc.ctx");
        let cat_buf = nn.alloc(tk * dim, "perc.cat");
        let lat_a = nn.alloc(n_lat, "perc.lat_a");
        let lat_b = nn.alloc(n_lat, "perc.lat_b");
        let q_buf = nn.alloc(nl * inner_attn, "perc.q");
        let k_buf = nn.alloc(tk * inner_attn, "perc.k");
        let v_buf = nn.alloc(tk * inner_attn, "perc.v");
        let attn_buf = nn.alloc(nl * inner_attn, "perc.attn");
        let o_buf = nn.alloc(n_lat, "perc.o");
        let lat_mid = nn.alloc(n_lat, "perc.lat_mid");
        let ff1_buf = nn.alloc(nl * ep.ff1_pad, "perc.ff1");
        let geglu_buf = nn.alloc(nl * ep.inner_pad, "perc.geglu");
        let ff2_buf = nn.alloc(n_lat, "perc.ff2");

        let mut batch = nn.batch("gpt.perceiver");
        nn.linear(&mut batch, &enc_buf, h_out, &ep.proj_context, &ctx_buf, false);
        nn.copy(&mut batch, &ep.latents, 0, &lat_a, 0, n_lat);
        let mut cur = &lat_a;
        let mut next = &lat_b;
        for layer in &ep.layers {
            nn.copy(&mut batch, cur, 0, &cat_buf, 0, n_lat);
            nn.copy(&mut batch, &ctx_buf, 0, &cat_buf, n_lat, h_out * dim);
            nn.linear(&mut batch, cur, nl, &layer.to_q, &q_buf, false);
            nn.linear(&mut batch, &cat_buf, tk, &layer.to_k, &k_buf, false);
            nn.linear(&mut batch, &cat_buf, tk, &layer.to_v, &v_buf, false);
            nn.attn(&mut batch, &q_buf, &k_buf, &v_buf, nl, tk, ep.heads, ep.heads, ep.hd, false, &attn_buf)?;
            nn.linear(&mut batch, &attn_buf, nl, &layer.to_out, &o_buf, false);
            nn.axpy(&mut batch, cur, &o_buf, 1.0, n_lat, &lat_mid);
            nn.linear(&mut batch, &lat_mid, nl, &layer.ff0, &ff1_buf, false);
            nn.geglu(&mut batch, &ff1_buf, nl, ep.inner, ep.ff1_pad, ep.inner_pad, &geglu_buf);
            nn.linear(&mut batch, &geglu_buf, nl, &layer.ff2, &ff2_buf, false);
            nn.axpy(&mut batch, &lat_mid, &ff2_buf, 1.0, n_lat, next);
            std::mem::swap(&mut cur, &mut next);
        }
        let out_buf = nn.alloc(n_lat, "perc.out");
        nn.rmsnorm(&mut batch, cur, nl, dim, &ep.norm_gamma, &out_buf, 1e-12);
        batch.finish();
        nn.download(&out_buf, n_lat)
    }

    /// Project perceiver latent `[1024]` -> emotion vector `[1280]`.
    pub fn emo_vec_from_perc(&self, nn: &Nn, perc: &[f32]) -> Result<Vec<f32>> {
        if perc.len() != PERC_DIM {
            bail!("emo_vec_from_perc: expected len {PERC_DIM}, got {}", perc.len());
        }
        let x = nn.upload(perc, "emo.perc_in");
        let h = nn.alloc(DIM, "emo.vec_h");
        let y = nn.alloc(DIM, "emo.vec_out");
        let mut batch = nn.batch("gpt.emo_vec");
        nn.linear(&mut batch, &x, 1, &self.emovec_layer, &h, false);
        nn.linear(&mut batch, &h, 1, &self.emo_layer, &y, false);
        batch.finish();
        nn.download(&y, DIM)
    }

    pub fn get_emovec(&self, nn: &Nn, w2v_emb: &[f32], t: usize) -> Result<Vec<f32>> {
        let (enc, h_out) = self.emo_conformer_forward(nn, w2v_emb, t)?;
        let perc = self.emo_perceiver_forward(nn, &enc, h_out)?;
        self.emo_vec_from_perc(nn, &perc)
    }

    pub fn merge_emovec(
        &self,
        nn: &Nn,
        spk_w2v: &[f32],
        spk_t: usize,
        emo_w2v: &[f32],
        emo_t: usize,
        alpha: f32,
    ) -> Result<Vec<f32>> {
        let base = self.get_emovec(nn, spk_w2v, spk_t)?;
        if spk_t == emo_t && spk_w2v == emo_w2v {
            return Ok(base);
        }
        let emo = self.get_emovec(nn, emo_w2v, emo_t)?;
        Ok(base
            .iter()
            .zip(&emo)
            .map(|(b, e)| b + alpha * (e - b))
            .collect())
    }

    /// Build `[3, 1280]` conditioning latents (IndexTTS-2.5): row 0 = spk + emovec, rows 1..2 = 0.
    pub fn conds_latent(&self, spk_latent: &[f32], emovec: &[f32]) -> Result<Vec<f32>> {
        if spk_latent.len() != DIM || emovec.len() != DIM {
            bail!(
                "conds_latent: expected lens ({DIM}, {DIM}), got ({}, {})",
                spk_latent.len(),
                emovec.len()
            );
        }
        let mut out = vec![0.0f32; 3 * DIM];
        for i in 0..DIM {
            out[i] = spk_latent[i] + emovec[i];
        }
        Ok(out)
    }

    /// Build `[34, 1280]` conditioning latents (IndexTTS-2.0):
    /// rows 0..32 = spk_lat[r] + emovec, row 32 = speed_emb[1], row 33 = speed_emb[0].
    pub fn conds_latent_v2(&self, spk_latent: &[f32], emovec: &[f32]) -> Result<Vec<f32>> {
        let speed_emb = self
            .speed_emb
            .as_ref()
            .context("conds_latent_v2 requires IndexTTS-2.0 checkpoint (speed_emb)")?;
        if spk_latent.len() != 32 * DIM || emovec.len() != DIM {
            bail!(
                "conds_latent_v2: expected lens ({}, {DIM}), got ({}, {})",
                32 * DIM,
                spk_latent.len(),
                emovec.len()
            );
        }
        let mut out = vec![0.0f32; 34 * DIM];
        for r in 0..32 {
            let src = &spk_latent[r * DIM..(r + 1) * DIM];
            let dst = &mut out[r * DIM..(r + 1) * DIM];
            for d in 0..DIM {
                dst[d] = src[d] + emovec[d];
            }
        }
        for d in 0..DIM {
            out[32 * DIM + d] = f16_to_f32(speed_emb[DIM + d]);
            out[33 * DIM + d] = f16_to_f32(speed_emb[d]);
        }
        Ok(out)
    }

    /// Build GPT inputs for IndexTTS-2.0 (no language embedding).
    pub fn prepare_inputs_v2(
        &self,
        conds_latent: &[f32],
        raw_text_tokens: &[u32],
    ) -> Result<GptInputs> {
        if conds_latent.len() % DIM != 0 {
            bail!("prepare_inputs_v2: conds_latent len {} not divisible by {DIM}", conds_latent.len());
        }
        let cond_len = conds_latent.len() / DIM;
        let l_raw = raw_text_tokens.len();
        let target_len = cond_len + l_raw + 2;
        let mut text_input = Vec::with_capacity(l_raw + 2);
        text_input.push(START_TEXT_TOKEN);
        for &tok in raw_text_tokens {
            if tok != START_TEXT_TOKEN && tok != STOP_TEXT_TOKEN {
                text_input.push(tok);
            }
        }
        text_input.push(STOP_TEXT_TOKEN);
        if text_input.len() > self.text_pos_rows {
            bail!(
                "prepare_inputs_v2: text len {} exceeds text_pos_emb rows {}",
                text_input.len(),
                self.text_pos_rows
            );
        }
        let padding = (l_raw + 2)
            .checked_sub(text_input.len())
            .context("prepare_inputs_v2: negative padding")?;
        let mut inputs_embeds = vec![0.0f32; target_len * DIM];
        let cond_off = padding * DIM;
        inputs_embeds[cond_off..cond_off + conds_latent.len()].copy_from_slice(conds_latent);
        let text_off = (padding + cond_len) * DIM;
        for (i, &tok) in text_input.iter().enumerate() {
            let tid = tok as usize;
            if tid >= self.text_emb_rows {
                bail!("prepare_inputs_v2: text token {tid} out of range {}", self.text_emb_rows);
            }
            let te = &self.text_emb[tid * DIM..(tid + 1) * DIM];
            let tp = &self.text_pos_emb[i * DIM..(i + 1) * DIM];
            let dst = &mut inputs_embeds[text_off + i * DIM..text_off + (i + 1) * DIM];
            for d in 0..DIM {
                dst[d] = f16_to_f32(te[d]) + f16_to_f32(tp[d]);
            }
        }
        let mut input_ids = vec![1u32; target_len + 1];
        input_ids[target_len] = START_MEL_TOKEN;
        Ok(GptInputs {
            input_ids,
            inputs_embeds,
            embeds_len: target_len,
            key_start: padding,
        })
    }

    /// Second GPT forward pass for IndexTTS-2.0: returns continuous `mel_latent` `[codes.len(), 1280]`
    /// corresponding to `[start_mel_token, codes[0..codes.len()-1]]` (`model_v2.py::forward`).
    pub fn forward_latent_v2(
        &self,
        nn: &Nn,
        conds_latent: &[f32],
        raw_text_tokens: &[u32],
        mel_codes: &[u32],
    ) -> Result<Vec<f32>> {
        if mel_codes.is_empty() {
            bail!("forward_latent_v2: empty mel_codes");
        }
        if conds_latent.len() % DIM != 0 {
            bail!("forward_latent_v2: conds_latent len not divisible by {DIM}");
        }
        let cond_len = conds_latent.len() / DIM;
        let mut text_input = Vec::with_capacity(raw_text_tokens.len() + 2);
        text_input.push(START_TEXT_TOKEN);
        for &tok in raw_text_tokens {
            if tok != START_TEXT_TOKEN && tok != STOP_TEXT_TOKEN {
                text_input.push(tok);
            }
        }
        text_input.push(STOP_TEXT_TOKEN);
        if text_input.len() > self.text_pos_rows {
            bail!("forward_latent_v2: text len {} exceeds {}", text_input.len(), self.text_pos_rows);
        }
        let code_len = mel_codes.len();
        if code_len > self.mel_pos_rows {
            bail!("forward_latent_v2: mel code_len {code_len} exceeds {}", self.mel_pos_rows);
        }
        let seq_len = cond_len + text_input.len() + code_len;
        if seq_len > MAX_ATTN_KEYS {
            bail!("forward_latent_v2: seq_len {seq_len} exceeds {MAX_ATTN_KEYS}");
        }

        let mut emb = vec![0.0f32; seq_len * DIM];
        emb[..conds_latent.len()].copy_from_slice(conds_latent);
        let text_off = cond_len * DIM;
        for (i, &tok) in text_input.iter().enumerate() {
            let tid = tok as usize;
            if tid >= self.text_emb_rows {
                bail!("forward_latent_v2: text token {tid} out of range");
            }
            let te = &self.text_emb[tid * DIM..(tid + 1) * DIM];
            let tp = &self.text_pos_emb[i * DIM..(i + 1) * DIM];
            let dst = &mut emb[text_off + i * DIM..text_off + (i + 1) * DIM];
            for d in 0..DIM {
                dst[d] = f16_to_f32(te[d]) + f16_to_f32(tp[d]);
            }
        }
        let mel_off = (cond_len + text_input.len()) * DIM;
        for pos in 0..code_len {
            let tok = if pos == 0 { START_MEL_TOKEN } else { mel_codes[pos - 1] } as usize;
            if tok >= self.mel_emb_rows {
                bail!("forward_latent_v2: mel token {tok} out of range");
            }
            let me = &self.mel_emb[tok * DIM..(tok + 1) * DIM];
            let mp = &self.mel_pos_emb[pos * DIM..(pos + 1) * DIM];
            let dst = &mut emb[mel_off + pos * DIM..mel_off + (pos + 1) * DIM];
            for d in 0..DIM {
                dst[d] = f16_to_f32(me[d]) + f16_to_f32(mp[d]);
            }
        }

        let n = seq_len * DIM;
        let cur = nn.upload(&emb, "gptv2.lat_hs0");
        let h_buf = nn.alloc(n, "gptv2.lat_h");
        let qkv_buf = nn.alloc(seq_len * DIM * 3, "gptv2.lat_qkv");
        let q_buf = nn.alloc(n, "gptv2.lat_q");
        let k_buf = nn.alloc(n, "gptv2.lat_k");
        let v_buf = nn.alloc(n, "gptv2.lat_v");
        let attn_buf = nn.alloc(n, "gptv2.lat_attn");
        let fc_buf = nn.alloc(seq_len * DIM * 4, "gptv2.lat_fc");
        let act_buf = nn.alloc(seq_len * DIM * 4, "gptv2.lat_act");
        let _bg_cache = nn.begin_bg_cache();
        let mut batch = nn.batch("gptv2.forward_latent");
        for blk in &self.blocks {
            nn.layernorm(&mut batch, &cur, seq_len, DIM, &blk.ln1_w, &blk.ln1_b, &h_buf, LN_EPS);
            nn.linear_rm(&mut batch, &h_buf, seq_len, &blk.c_attn, &qkv_buf, false);
            nn.split_qkv(&mut batch, &qkv_buf, seq_len, DIM, &q_buf, &k_buf, &v_buf);
            nn.attn_masked(
                &mut batch,
                &q_buf,
                &k_buf,
                &v_buf,
                seq_len,
                seq_len,
                HEADS,
                HEADS,
                HD,
                true,
                0,
                &attn_buf,
            )?;
            nn.linear_rm(&mut batch, &attn_buf, seq_len, &blk.c_proj, &cur, true);
            nn.layernorm(&mut batch, &cur, seq_len, DIM, &blk.ln2_w, &blk.ln2_b, &h_buf, LN_EPS);
            nn.linear_rm(&mut batch, &h_buf, seq_len, &blk.c_fc, &fc_buf, false);
            nn.gelu_new(&mut batch, &fc_buf, seq_len * DIM * 4, &act_buf);
            nn.linear_rm(&mut batch, &act_buf, seq_len, &blk.c_proj_mlp, &cur, true);
        }
        let mel_h = nn.alloc(code_len * DIM, "gptv2.lat_mel_h");
        let ln_f = nn.alloc(code_len * DIM, "gptv2.lat_ln_f");
        let fn_out = nn.alloc(code_len * DIM, "gptv2.lat_out");
        nn.copy(&mut batch, &cur, mel_off, &mel_h, 0, code_len * DIM);
        nn.layernorm(&mut batch, &mel_h, code_len, DIM, &self.ln_f_w, &self.ln_f_b, &ln_f, LN_EPS);
        nn.layernorm(&mut batch, &ln_f, code_len, DIM, &self.final_norm_w, &self.final_norm_b, &fn_out, LN_EPS);
        batch.finish();
        nn.download(&fn_out, code_len * DIM)
    }

    /// Build GPT inputs matching `UnifiedVoice.prepare_gpt_inputs`.
    /// `raw_text_tokens` may include trailing pad `STOP_TEXT_TOKEN` (1) or `START_TEXT_TOKEN` (0).
    pub fn prepare_inputs(
        &self,
        conds_latent: &[f32],
        raw_text_tokens: &[u32],
        lang_id: u32,
    ) -> Result<GptInputs> {
        let (lang_emb, lang_emb_rows) = self
            .lang_emb
            .as_ref()
            .context("prepare_inputs requires IndexTTS-2.5 checkpoint (lang_embedding); use prepare_inputs_v2 for 2.0")?;
        if conds_latent.len() % DIM != 0 {
            bail!("prepare_inputs: conds_latent len {} not divisible by {DIM}", conds_latent.len());
        }
        let cond_len = conds_latent.len() / DIM;
        let lang_idx = lang_id as usize;
        if lang_idx >= *lang_emb_rows {
            bail!("prepare_inputs: lang_id {lang_id} out of range {lang_emb_rows}");
        }
        let l_raw = raw_text_tokens.len();
        let target_len = cond_len + l_raw + 2;
        let mut text_input = Vec::with_capacity(l_raw + 2);
        text_input.push(START_TEXT_TOKEN);
        for &tok in raw_text_tokens {
            if tok != START_TEXT_TOKEN && tok != STOP_TEXT_TOKEN {
                text_input.push(tok);
            }
        }
        text_input.push(STOP_TEXT_TOKEN);
        if text_input.len() > self.text_pos_rows {
            bail!(
                "prepare_inputs: text len {} exceeds text_pos_emb rows {}",
                text_input.len(),
                self.text_pos_rows
            );
        }

        let padding = (l_raw + 2)
            .checked_sub(text_input.len())
            .context("prepare_inputs: negative padding")?;
        let mut inputs_embeds = vec![0.0f32; target_len * DIM];
        // conds_latent goes after leading zero padding.
        let cond_off = padding * DIM;
        inputs_embeds[cond_off..cond_off + conds_latent.len()].copy_from_slice(conds_latent);
        let text_off = (padding + cond_len) * DIM;
        let lang_row = &lang_emb[lang_idx * DIM..(lang_idx + 1) * DIM];
        for (i, &tok) in text_input.iter().enumerate() {
            let tid = tok as usize;
            if tid >= self.text_emb_rows {
                bail!("prepare_inputs: text token {tid} out of range {}", self.text_emb_rows);
            }
            let te = &self.text_emb[tid * DIM..(tid + 1) * DIM];
            let tp = &self.text_pos_emb[i * DIM..(i + 1) * DIM];
            let dst = &mut inputs_embeds[text_off + i * DIM..text_off + (i + 1) * DIM];
            for d in 0..DIM {
                dst[d] = f16_to_f32(te[d]) + f16_to_f32(tp[d]) + f16_to_f32(lang_row[d]);
            }
        }

        let mut input_ids = vec![1u32; target_len + 1];
        input_ids[target_len] = START_MEL_TOKEN;
        Ok(GptInputs {
            input_ids,
            inputs_embeds,
            embeds_len: target_len,
            key_start: padding,
        })
    }

    fn prefill_emb(&self, inputs: &GptInputs) -> Result<Vec<f32>> {
        let sl = inputs.embeds_len + 1;
        let mut emb = vec![0.0f32; sl * DIM];
        emb[..inputs.inputs_embeds.len()].copy_from_slice(&inputs.inputs_embeds);
        let start_tok = inputs.input_ids[inputs.embeds_len] as usize;
        if start_tok >= self.mel_emb_rows {
            bail!("prefill_emb: start_mel_token {start_tok} out of range");
        }
        let me = &self.mel_emb[start_tok * DIM..(start_tok + 1) * DIM];
        let mp = &self.mel_pos_emb[0..DIM];
        let last = &mut emb[inputs.embeds_len * DIM..];
        for d in 0..DIM {
            last[d] = f16_to_f32(me[d]) + f16_to_f32(mp[d]);
        }
        Ok(emb)
    }

    fn run_prefill(
        &self,
        nn: &Nn,
        inputs: &GptInputs,
        cache: Option<&KvCache>,
        capture_debug: bool,
    ) -> Result<(Vec<f32>, Option<PrefillDebug>)> {
        self.run_prefill_with(nn, inputs, cache, None, capture_debug)
    }

    fn run_prefill_with(
        &self,
        nn: &Nn,
        inputs: &GptInputs,
        cache: Option<&KvCache>,
        beam_cache: Option<&BeamKvCache>,
        capture_debug: bool,
    ) -> Result<(Vec<f32>, Option<PrefillDebug>)> {
        let seq_len = inputs.embeds_len + 1;
        if seq_len > MAX_ATTN_KEYS {
            bail!("prefill: seq_len {seq_len} exceeds {MAX_ATTN_KEYS}");
        }
        let emb = self.prefill_emb(inputs)?;
        let n = seq_len * DIM;
        let cur = nn.upload(&emb, "gpt.hs0");
        let h_buf = nn.alloc(n, "gpt.h");
        let qkv_buf = nn.alloc(seq_len * DIM * 3, "gpt.qkv");
        let q_buf = nn.alloc(n, "gpt.q");
        let k_buf = nn.alloc(n, "gpt.k");
        let v_buf = nn.alloc(n, "gpt.v");
        let attn_buf = nn.alloc(n, "gpt.attn");
        let fc_buf = nn.alloc(seq_len * DIM * 4, "gpt.fc");
        let act_buf = nn.alloc(seq_len * DIM * 4, "gpt.act");

        let hs0 = if capture_debug { Some(emb) } else { None };
        let mut hs1 = None;
        let mut hs12 = None;
        let mut hs23 = None;

        let _bg_cache = nn.begin_bg_cache();
        let mut single_batch = if capture_debug { None } else { Some(nn.batch("gpt.prefill")) };
        for (li, blk) in self.blocks.iter().enumerate() {
            let mut tmp_batch;
            let flush_layer = single_batch.is_none();
            let batch = match single_batch.as_mut() {
                Some(b) => b,
                None => {
                    tmp_batch = nn.batch("gpt.prefill_layer");
                    &mut tmp_batch
                }
            };
            nn.layernorm(batch, &cur, seq_len, DIM, &blk.ln1_w, &blk.ln1_b, &h_buf, LN_EPS);
            nn.linear_rm(batch, &h_buf, seq_len, &blk.c_attn, &qkv_buf, false);
            nn.split_qkv(batch, &qkv_buf, seq_len, DIM, &q_buf, &k_buf, &v_buf);
            if let Some(c) = cache {
                nn.copy(batch, &k_buf, 0, &c.k[li], 0, n);
                nn.copy(batch, &v_buf, 0, &c.v[li], 0, n);
            }
            if let Some(bc) = beam_cache {
                nn.kv_pack_qkv(batch, &qkv_buf, seq_len, DIM, &q_buf, &bc.k[li], &bc.v[li], 0);
            }
            nn.attn_masked(
                batch,
                &q_buf,
                &k_buf,
                &v_buf,
                seq_len,
                seq_len,
                HEADS,
                HEADS,
                HD,
                true,
                inputs.key_start,
                &attn_buf,
            )?;
            nn.linear_rm(batch, &attn_buf, seq_len, &blk.c_proj, &cur, true);

            nn.layernorm(batch, &cur, seq_len, DIM, &blk.ln2_w, &blk.ln2_b, &h_buf, LN_EPS);
            nn.linear_rm(batch, &h_buf, seq_len, &blk.c_fc, &fc_buf, false);
            nn.gelu_new(batch, &fc_buf, seq_len * DIM * 4, &act_buf);
            nn.linear_rm(batch, &act_buf, seq_len, &blk.c_proj_mlp, &cur, true);
            if flush_layer {
                batch.finish();
            }

            if capture_debug {
                let layer_num = li + 1;
                if layer_num == 1 {
                    hs1 = Some(nn.download(&cur, n)?);
                } else if layer_num == 12 {
                    hs12 = Some(nn.download(&cur, n)?);
                } else if layer_num == 23 {
                    hs23 = Some(nn.download(&cur, n)?);
                }
            }
        }
        if let Some(mut b) = single_batch {
            b.finish();
        }

        if !capture_debug {
            // Only the last row is needed for autoregressive decoding (skips (seq_len-1) x 8194 GEMM).
            let last_h = nn.alloc(DIM, "gpt.last_h");
            let ln_f_out = nn.alloc(DIM, "gpt.ln_f_last");
            let fn_out = nn.alloc(DIM, "gpt.fn_last");
            let logits_pad = nn.alloc(self.mel_head.npad, "gpt.logits_last");
            let mut batch = nn.batch("gpt.prefill_head_last");
            nn.copy(&mut batch, &cur, (seq_len - 1) * DIM, &last_h, 0, DIM);
            nn.layernorm(&mut batch, &last_h, 1, DIM, &self.ln_f_w, &self.ln_f_b, &ln_f_out, LN_EPS);
            nn.layernorm(&mut batch, &ln_f_out, 1, DIM, &self.final_norm_w, &self.final_norm_b, &fn_out, LN_EPS);
            nn.linear_rm(&mut batch, &fn_out, 1, &self.mel_head, &logits_pad, false);
            batch.finish();
            let mut logits = nn.download(&logits_pad, self.mel_head.npad)?;
            logits.truncate(MEL_VOCAB);
            return Ok((logits, None));
        }

        let ln_f_out = nn.alloc(n, "gpt.ln_f");
        let fn_out = nn.alloc(n, "gpt.final_norm");
        let logits_pad = nn.alloc(seq_len * self.mel_head.npad, "gpt.logits_prefill");
        let mut batch = nn.batch("gpt.prefill_head");
        nn.layernorm(&mut batch, &cur, seq_len, DIM, &self.ln_f_w, &self.ln_f_b, &ln_f_out, LN_EPS);
        nn.layernorm(&mut batch, &ln_f_out, seq_len, DIM, &self.final_norm_w, &self.final_norm_b, &fn_out, LN_EPS);
        nn.linear_rm(&mut batch, &fn_out, seq_len, &self.mel_head, &logits_pad, false);
        batch.finish();

        let padded = nn.download(&logits_pad, seq_len * self.mel_head.npad)?;
        let mut logits = Vec::with_capacity(seq_len * MEL_VOCAB);
        for r in 0..seq_len {
            let s = r * self.mel_head.npad;
            logits.extend_from_slice(&padded[s..s + MEL_VOCAB]);
        }

        let dbg = if capture_debug {
            let hs24 = nn.download(&ln_f_out, n)?;
            Some(PrefillDebug {
                hs0: hs0.unwrap(),
                hs1: hs1.unwrap_or_default(),
                hs12: hs12.unwrap_or_default(),
                hs23: hs23.unwrap_or_default(),
                hs24,
                logits: logits.clone(),
            })
        } else {
            None
        };
        Ok((logits, dbg))
    }

    pub fn prefill_debug(&self, nn: &Nn, inputs: &GptInputs) -> Result<PrefillDebug> {
        let (_, dbg) = self.run_prefill(nn, inputs, None, true)?;
        Ok(dbg.unwrap())
    }

    /// Single decode step `j` (1-indexed: consumes token emitted by prefill at j=1).
    fn decode_step(
        &self,
        nn: &Nn,
        scratch: &DecodeScratch,
        cache: &KvCache,
        token: u32,
        step_j: usize,
        prefill_len: usize,
        key_start: usize,
    ) -> Result<Vec<f32>> {
        let tid = token as usize;
        if tid >= self.mel_emb_rows {
            bail!("decode_step: mel token {tid} out of range {}", self.mel_emb_rows);
        }
        let pos_idx = step_j + 1;
        if pos_idx >= self.mel_pos_rows {
            bail!("decode_step: mel pos {pos_idx} out of range {}", self.mel_pos_rows);
        }
        let abs_pos = prefill_len - 1 + step_j;
        if abs_pos >= cache.max_len {
            bail!("decode_step: abs_pos {abs_pos} >= cache max_len {}", cache.max_len);
        }
        let mut emb = vec![0.0f32; DIM];
        let me = &self.mel_emb[tid * DIM..(tid + 1) * DIM];
        let mp = &self.mel_pos_emb[pos_idx * DIM..(pos_idx + 1) * DIM];
        for d in 0..DIM {
            emb[d] = f16_to_f32(me[d]) + f16_to_f32(mp[d]);
        }
        nn.queue.write_buffer(&scratch.x_a, 0, bytemuck::cast_slice(&emb));

        let cur = &scratch.x_a;
        let mut batch = nn.batch("gpt.decode_step");
        for (li, blk) in self.blocks.iter().enumerate() {
            nn.layernorm(&mut batch, cur, 1, DIM, &blk.ln1_w, &blk.ln1_b, &scratch.h, LN_EPS);
            nn.linear_rm(&mut batch, &scratch.h, 1, &blk.c_attn, &scratch.qkv, false);
            nn.split_qkv(&mut batch, &scratch.qkv, 1, DIM, &scratch.q, &scratch.k, &scratch.v);
            nn.copy(&mut batch, &scratch.k, 0, &cache.k[li], abs_pos * DIM, DIM);
            nn.copy(&mut batch, &scratch.v, 0, &cache.v[li], abs_pos * DIM, DIM);
            nn.kv_attn_masked(
                &mut batch,
                &scratch.q,
                &cache.k[li],
                &cache.v[li],
                abs_pos + 1,
                HEADS,
                HD,
                key_start,
                &scratch.attn,
            );
            nn.linear_rm(&mut batch, &scratch.attn, 1, &blk.c_proj, cur, true);

            nn.layernorm(&mut batch, cur, 1, DIM, &blk.ln2_w, &blk.ln2_b, &scratch.h, LN_EPS);
            nn.linear_rm_gelu(&mut batch, &scratch.h, 1, &blk.c_fc, &scratch.act);
            nn.linear_rm(&mut batch, &scratch.act, 1, &blk.c_proj_mlp, cur, true);
        }
        nn.layernorm(&mut batch, cur, 1, DIM, &self.ln_f_w, &self.ln_f_b, &scratch.ln_f, LN_EPS);
        nn.layernorm(&mut batch, &scratch.ln_f, 1, DIM, &self.final_norm_w, &self.final_norm_b, &scratch.fn_out, LN_EPS);
        nn.linear_rm(&mut batch, &scratch.fn_out, 1, &self.mel_head, &scratch.logits, false);
        let mut logits = nn.download_with_batch(&mut batch, &scratch.logits, self.mel_head.npad)?;
        logits.truncate(MEL_VOCAB);
        Ok(logits)
    }

    /// Run prefill + teacher-forced decode steps, returning logits per step
    /// (`[0]` is last row of prefill, `[j]` is step `j` after feeding `next_tokens[j - 1]`).
    pub fn teacher_forced_steps(
        &self,
        nn: &Nn,
        inputs: &GptInputs,
        next_tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        let prefill_len = inputs.embeds_len + 1;
        let max_len = prefill_len + next_tokens.len();
        let cache = KvCache::new(nn, self.blocks.len(), max_len);
        let (prefill_logits, _) = self.run_prefill(nn, inputs, Some(&cache), false)?;
        let mut steps = Vec::with_capacity(next_tokens.len() + 1);
        steps.push(prefill_logits);
        let scratch = self.make_decode_scratch(nn);
        for (idx, &tok) in next_tokens.iter().enumerate() {
            let logits = self.decode_step(nn, &scratch, &cache, tok, idx + 1, prefill_len, inputs.key_start)?;
            steps.push(logits);
        }
        Ok(steps)
    }

    /// Greedy autoregressive generation matching HF `_sample` with `do_sample=False`.
    pub fn generate_greedy(
        &self,
        nn: &Nn,
        inputs: &GptInputs,
        max_new_tokens: usize,
        repetition_penalty: f32,
    ) -> Result<Vec<u32>> {
        let prefill_len = inputs.embeds_len + 1;
        let max_len = (prefill_len + max_new_tokens).min(MAX_ATTN_KEYS);
        let cache = KvCache::new(nn, self.blocks.len(), max_len);
        let (mut logits, _) = self.run_prefill(nn, inputs, Some(&cache), false)?;
        let _bg_cache = nn.begin_bg_cache();

        let mut seen: HashSet<u32> = inputs.input_ids.iter().copied().collect();
        let mut generated = Vec::new();
        let scratch = self.make_decode_scratch(nn);
        let limit = max_new_tokens.min(self.mel_pos_rows.saturating_sub(2)).min(max_len - prefill_len);

        for step in 0..limit {
            apply_repetition_penalty(&mut logits, &seen, repetition_penalty);
            let next = argmax(&logits);
            generated.push(next);
            seen.insert(next);
            if next == STOP_MEL_TOKEN || step + 1 >= limit {
                break;
            }
            logits = self.decode_step(nn, &scratch, &cache, next, step + 1, prefill_len, inputs.key_start)?;
        }
        Ok(generated)
    }

    fn make_decode_scratch(&self, nn: &Nn) -> DecodeScratch {
        self.make_decode_scratch_m(nn, 1)
    }

    fn make_decode_scratch_m(&self, nn: &Nn, m: usize) -> DecodeScratch {
        DecodeScratch {
            x_a: nn.alloc(m * DIM, "gpt.dx_a"),
            h: nn.alloc(m * DIM, "gpt.dh"),
            qkv: nn.alloc(m * DIM * 3, "gpt.dqkv"),
            q: nn.alloc(m * DIM, "gpt.dq"),
            k: nn.alloc(m * DIM, "gpt.dk"),
            v: nn.alloc(m * DIM, "gpt.dv"),
            attn: nn.alloc(m * DIM, "gpt.dattn"),
            fc: nn.alloc(m * DIM * 4, "gpt.dfc"),
            act: nn.alloc(m * DIM * 4, "gpt.dact"),
            ln_f: nn.alloc(m * DIM, "gpt.dlnf"),
            fn_out: nn.alloc(m * DIM, "gpt.dfnorm"),
            logits: nn.alloc(m * self.mel_head.npad, "gpt.dlogits"),
        }
    }

    /// Batched decode step for `2 <= beams <= 8` using shared-prefix f16-packed KV
    /// cache and ancestry indirection (zero KV reorder or per-beam copy dispatches).
    fn decode_step_beam(
        &self,
        nn: &Nn,
        scratch: &DecodeScratch,
        cache: &BeamKvCache,
        tokens: &[u32],
        step_j: usize,
        key_start: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let beams = tokens.len();
        let pos_idx = step_j + 1;
        if pos_idx >= self.mel_pos_rows {
            bail!("decode_step_beam: mel pos {pos_idx} out of range {}", self.mel_pos_rows);
        }
        let gen_idx = step_j - 1;
        if gen_idx >= cache.max_new {
            bail!("decode_step_beam: gen_idx {gen_idx} >= max_new {}", cache.max_new);
        }
        let dst_row = cache.prefix_len + gen_idx * cache.beams;
        let mp = &self.mel_pos_emb[pos_idx * DIM..(pos_idx + 1) * DIM];
        let mut emb = vec![0.0f32; beams * DIM];
        for (b, &tok) in tokens.iter().enumerate() {
            let tid = tok as usize;
            if tid >= self.mel_emb_rows {
                bail!("decode_step_beam: mel token {tid} out of range {}", self.mel_emb_rows);
            }
            let me = &self.mel_emb[tid * DIM..(tid + 1) * DIM];
            let dst = &mut emb[b * DIM..(b + 1) * DIM];
            for d in 0..DIM {
                dst[d] = f16_to_f32(me[d]) + f16_to_f32(mp[d]);
            }
        }
        nn.queue.write_buffer(&scratch.x_a, 0, bytemuck::cast_slice(&emb));

        let n = beams * DIM;
        let cur = &scratch.x_a;
        let mut batch = nn.batch("gpt.decode_beam");
        for (li, blk) in self.blocks.iter().enumerate() {
            nn.layernorm(&mut batch, cur, beams, DIM, &blk.ln1_w, &blk.ln1_b, &scratch.h, LN_EPS);
            nn.linear_rm(&mut batch, &scratch.h, beams, &blk.c_attn, &scratch.qkv, false);
            nn.kv_pack_qkv(&mut batch, &scratch.qkv, beams, DIM, &scratch.q, &cache.k[li], &cache.v[li], dst_row);
            nn.kv_attn_beam(
                &mut batch,
                &scratch.q,
                &cache.k[li],
                &cache.v[li],
                &cache.ancestry,
                cache.prefix_len,
                step_j,
                beams,
                cache.max_new,
                HEADS,
                HD,
                key_start,
                &scratch.attn,
            );
            nn.linear_rm(&mut batch, &scratch.attn, beams, &blk.c_proj, cur, true);

            nn.layernorm(&mut batch, cur, beams, DIM, &blk.ln2_w, &blk.ln2_b, &scratch.h, LN_EPS);
            if beams <= 4 {
                nn.linear_rm_gelu(&mut batch, &scratch.h, beams, &blk.c_fc, &scratch.act);
            } else {
                nn.linear_rm(&mut batch, &scratch.h, beams, &blk.c_fc, &scratch.fc, false);
                nn.gelu_new(&mut batch, &scratch.fc, n * 4, &scratch.act);
            }
            nn.linear_rm(&mut batch, &scratch.act, beams, &blk.c_proj_mlp, cur, true);
        }
        nn.layernorm(&mut batch, cur, beams, DIM, &self.ln_f_w, &self.ln_f_b, &scratch.ln_f, LN_EPS);
        nn.layernorm(&mut batch, &scratch.ln_f, beams, DIM, &self.final_norm_w, &self.final_norm_b, &scratch.fn_out, LN_EPS);
        nn.linear_rm(&mut batch, &scratch.fn_out, beams, &self.mel_head, &scratch.logits, false);

        let padded = nn.download_with_batch(&mut batch, &scratch.logits, beams * self.mel_head.npad)?;
        let mut out = Vec::with_capacity(beams);
        for b in 0..beams {
            let s = b * self.mel_head.npad;
            out.push(padded[s..s + MEL_VOCAB].to_vec());
        }
        Ok(out)
    }

    /// Generate semantic mel codes using greedy, deterministic beam, or beam-sample decoding.
    pub fn generate(&self, nn: &Nn, inputs: &GptInputs, cfg: &GptSampling) -> Result<Vec<u32>> {
        if !cfg.do_sample && cfg.num_beams <= 1 && !cfg.typical_sampling {
            if cfg.max_mel_tokens == 0 {
                bail!("max_mel_tokens must be >= 1");
            }
            if !(cfg.repetition_penalty.is_finite() && cfg.repetition_penalty > 0.0) {
                bail!("repetition_penalty must be > 0, got {}", cfg.repetition_penalty);
            }
            return self.generate_greedy(nn, inputs, cfg.max_mel_tokens, cfg.repetition_penalty);
        }
        self.generate_beam_sample(nn, inputs, cfg)
    }

    /// Beam search (deterministic top-2B when `do_sample=false`, multinomial sampling
    /// when `do_sample=true`) matching HF `transformers_generation_utils`.
    /// Batches `2..=8` beams through `gemv16_m` and reorders KV caches via a single
    /// 1-layer staging buffer (saving ~23/24 of reorder VRAM).
    pub fn generate_beam_sample(
        &self,
        nn: &Nn,
        inputs: &GptInputs,
        cfg: &GptSampling,
    ) -> Result<Vec<u32>> {
        if cfg.num_beams == 0 {
            bail!("num_beams must be >= 1");
        }
        if cfg.max_mel_tokens == 0 {
            bail!("max_mel_tokens must be >= 1");
        }
        if !(cfg.repetition_penalty.is_finite() && cfg.repetition_penalty > 0.0) {
            bail!("repetition_penalty must be > 0, got {}", cfg.repetition_penalty);
        }
        if cfg.typical_sampling && !(cfg.typical_mass.is_finite() && cfg.typical_mass > 0.0 && cfg.typical_mass < 1.0) {
            bail!("typical_mass must be in (0.0, 1.0), got {}", cfg.typical_mass);
        }
        if cfg.do_sample {
            if !(cfg.temperature.is_finite() && cfg.temperature > 0.0) {
                bail!("temperature must be > 0 when do_sample=true, got {}", cfg.temperature);
            }
            if !(cfg.top_p.is_finite() && (0.0..=1.0).contains(&cfg.top_p)) {
                bail!("top_p must be in [0.0, 1.0], got {}", cfg.top_p);
            }
        }
        let beams = cfg.num_beams;
        let prefill_len = inputs.embeds_len + 1;
        let max_new = cfg
            .max_mel_tokens
            .min(self.mel_pos_rows.saturating_sub(2))
            .min(MAX_ATTN_KEYS.saturating_sub(prefill_len));
        let max_len = prefill_len + max_new;

        let use_ancestry = beams > 1 && beams <= 8;
        let beam_kv = if use_ancestry {
            Some(BeamKvCache::new(nn, self.blocks.len(), prefill_len, max_new, beams))
        } else {
            None
        };
        let caches: Vec<KvCache> = if use_ancestry {
            Vec::new()
        } else {
            (0..beams)
                .map(|_| KvCache::new(nn, self.blocks.len(), max_len))
                .collect()
        };
        let (init_logits, _) = if let Some(ref bc) = beam_kv {
            self.run_prefill_with(nn, inputs, None, Some(bc), false)?
        } else {
            self.run_prefill(nn, inputs, Some(&caches[0]), false)?
        };
        let _bg_cache = nn.begin_bg_cache();
        if !use_ancestry && beams > 1 {
            let mut batch = nn.batch("gpt.beam_copy_prefill");
            let copy_len = prefill_len * DIM;
            for b in 1..beams {
                for li in 0..self.blocks.len() {
                    nn.copy(&mut batch, &caches[0].k[li], 0, &caches[b].k[li], 0, copy_len);
                    nn.copy(&mut batch, &caches[0].v[li], 0, &caches[b].v[li], 0, copy_len);
                }
            }
            batch.finish();
        }

        // Only allocate reorder scratch for beams > 8 fallback path.
        let (reorder_k, reorder_v): (Vec<wgpu::Buffer>, Vec<wgpu::Buffer>) = if !use_ancestry && beams > 1 {
            (
                (0..beams).map(|i| nn.alloc(max_len * DIM, &format!("gpt.rk{i}"))).collect(),
                (0..beams).map(|i| nn.alloc(max_len * DIM, &format!("gpt.rv{i}"))).collect(),
            )
        } else {
            (Vec::new(), Vec::new())
        };
        let mut ancestry: Vec<Vec<u32>> = if use_ancestry {
            vec![vec![0u32; max_new]; beams]
        } else {
            Vec::new()
        };
        let scratch = self.make_decode_scratch_m(nn, if use_ancestry { beams } else { 1 });

        let mut beam_logits: Vec<Vec<f32>> = vec![init_logits; beams];
        let mut beam_scores = vec![-1e9f32; beams];
        beam_scores[0] = 0.0;
        let mut beam_seqs: Vec<Vec<u32>> = vec![Vec::new(); beams];
        let mut beam_seen: Vec<HashSet<u32>> =
            vec![inputs.input_ids.iter().copied().collect(); beams];
        let mut finished: Vec<(f32, Vec<u32>)> = Vec::new();
        let mut is_done = false;
        let mut rng = Rng::new(cfg.seed.unwrap_or_else(entropy_seed));
        let min_keep = if beams > 1 { 2 } else { 1 };
        let lp_denom = |len: usize| (len.max(1) as f32).powf(cfg.length_penalty);

        if beams == 1 {
            let mut logits = beam_logits.pop().unwrap();
            let mut seen = beam_seen.pop().unwrap();
            let mut seq = Vec::new();
            for step in 0..max_new {
                apply_repetition_penalty(&mut logits, &seen, cfg.repetition_penalty);
                // Match `model_v2_5.py:752-758`: custom TypicalLogitsWarper runs BEFORE sampling warpers
                // (and applies even when `do_sample=false`).
                if cfg.typical_sampling {
                    apply_typical(&mut logits, cfg.typical_mass, min_keep);
                }
                let next = if cfg.do_sample {
                    if cfg.temperature != 1.0 {
                        let inv_t = 1.0 / cfg.temperature;
                        for v in &mut logits {
                            *v *= inv_t;
                        }
                    }
                    apply_top_k(&mut logits, cfg.top_k, min_keep);
                    apply_top_p(&mut logits, cfg.top_p, min_keep);
                    let probs = softmax(&logits);
                    rng.sample_one(&probs)
                } else {
                    argmax(&logits)
                };
                seq.push(next);
                seen.insert(next);
                if next == STOP_MEL_TOKEN || step + 1 >= max_new {
                    break;
                }
                logits = self.decode_step(nn, &scratch, &caches[0], next, step + 1, prefill_len, inputs.key_start)?;
            }
            return Ok(seq);
        }

        for step in 0..max_new {
            let mut flat_scores = vec![f32::NEG_INFINITY; beams * MEL_VOCAB];
            for b in 0..beams {
                if !beam_scores[b].is_finite() {
                    continue;
                }
                let mut lp = log_softmax(&beam_logits[b]);
                apply_repetition_penalty(&mut lp, &beam_seen[b], cfg.repetition_penalty);
                if cfg.typical_sampling {
                    apply_typical(&mut lp, cfg.typical_mass, min_keep);
                }
                if cfg.do_sample {
                    if cfg.temperature != 1.0 {
                        let inv_t = 1.0 / cfg.temperature;
                        for v in &mut lp {
                            *v *= inv_t;
                        }
                    }
                    apply_top_k(&mut lp, cfg.top_k, min_keep);
                    apply_top_p(&mut lp, cfg.top_p, min_keep);
                }
                let base = b * MEL_VOCAB;
                for v in 0..MEL_VOCAB {
                    flat_scores[base + v] = lp[v] + beam_scores[b];
                }
            }
            let picked = if cfg.do_sample {
                // Compact away -inf entries after top_k/top_p so softmax + sampling run
                // over ~30-90 survivors instead of all beams * 8194 (24,582) logits.
                let mut cand_idx: Vec<usize> = Vec::new();
                let mut cand_scores: Vec<f32> = Vec::new();
                for (i, &s) in flat_scores.iter().enumerate() {
                    if s.is_finite() {
                        cand_idx.push(i);
                        cand_scores.push(s);
                    }
                }
                let probs = softmax(&cand_scores);
                let support = probs.iter().filter(|&&p| p > 0.0).count();
                let k_sample = (2 * beams).min(support);
                let mut p: Vec<usize> = rng
                    .sample_without_replacement(&probs, k_sample)
                    .into_iter()
                    .map(|local| cand_idx[local])
                    .collect();
                p.sort_by(|&a, &b| flat_scores[b].total_cmp(&flat_scores[a]).then_with(|| a.cmp(&b)));
                p
            } else {
                top_k_indices(&flat_scores, 2 * beams)
            };
            if picked.is_empty() {
                break;
            }
            let best_candidate = flat_scores[picked[0]];

            let mut next_scores = Vec::with_capacity(beams);
            let mut next_tokens = Vec::with_capacity(beams);
            let mut next_indices = Vec::with_capacity(beams);

            for (rank, &idx) in picked.iter().enumerate() {
                let b_idx = idx / MEL_VOCAB;
                let tok = (idx % MEL_VOCAB) as u32;
                let score = flat_scores[idx];
                if tok == STOP_MEL_TOKEN {
                    if rank < beams {
                        let mut hyp = beam_seqs[b_idx].clone();
                        hyp.push(tok);
                        let norm_score = score / lp_denom(hyp.len());
                        finished.push((norm_score, hyp));
                    }
                } else {
                    next_scores.push(score);
                    next_tokens.push(tok);
                    next_indices.push(b_idx);
                }
                if next_tokens.len() == beams {
                    break;
                }
            }

            if finished.len() >= beams {
                finished.sort_by(|a, b| b.0.total_cmp(&a.0));
                finished.truncate(beams);
                let bound = if cfg.length_penalty == 0.0 {
                    best_candidate
                } else {
                    best_candidate / lp_denom(step + 1)
                };
                if finished[beams - 1].0 >= bound {
                    is_done = true;
                    break;
                }
            }
            if next_tokens.is_empty() {
                is_done = !finished.is_empty();
                break;
            }
            // Keep inactive beam slots dead (-inf) instead of duplicating EOS candidates.
            while next_tokens.len() < beams {
                next_scores.push(f32::NEG_INFINITY);
                next_tokens.push(0);
                next_indices.push(0);
            }

            let prev_seqs = beam_seqs.clone();
            let prev_seen = beam_seen.clone();
            for b in 0..beams {
                if !next_scores[b].is_finite() {
                    beam_scores[b] = f32::NEG_INFINITY;
                    beam_seqs[b].clear();
                    beam_seen[b].clear();
                    continue;
                }
                let src = next_indices[b];
                let mut s = prev_seqs[src].clone();
                s.push(next_tokens[b]);
                beam_seqs[b] = s;
                let mut sn = prev_seen[src].clone();
                sn.insert(next_tokens[b]);
                beam_seen[b] = sn;
                beam_scores[b] = next_scores[b];
            }

            if step + 1 >= max_new {
                break;
            }

            if let Some(ref bc) = beam_kv {
                let prev_anc = ancestry.clone();
                for b in 0..beams {
                    let src = next_indices[b];
                    if step > 0 {
                        ancestry[b][..step].copy_from_slice(&prev_anc[src][..step]);
                    }
                    ancestry[b][step] = b as u32;
                    let byte_off = (b * max_new * std::mem::size_of::<u32>()) as u64;
                    nn.queue.write_buffer(
                        &bc.ancestry,
                        byte_off,
                        bytemuck::cast_slice(&ancestry[b][..step + 1]),
                    );
                }
                beam_logits = self.decode_step_beam(
                    nn,
                    &scratch,
                    bc,
                    &next_tokens,
                    step + 1,
                    inputs.key_start,
                )?;
            } else {
                let needs_reorder = next_indices.iter().enumerate().any(|(i, &src)| i != src);
                if needs_reorder {
                    let copy_len = (prefill_len + step) * DIM;
                    let mut batch = nn.batch("gpt.beam_reorder");
                    for li in 0..self.blocks.len() {
                        for dst in 0..beams {
                            let src = next_indices[dst];
                            nn.copy(&mut batch, &caches[src].k[li], 0, &reorder_k[dst], 0, copy_len);
                            nn.copy(&mut batch, &caches[src].v[li], 0, &reorder_v[dst], 0, copy_len);
                        }
                        for dst in 0..beams {
                            nn.copy(&mut batch, &reorder_k[dst], 0, &caches[dst].k[li], 0, copy_len);
                            nn.copy(&mut batch, &reorder_v[dst], 0, &caches[dst].v[li], 0, copy_len);
                        }
                    }
                    batch.finish();
                }
                for b in 0..beams {
                    beam_logits[b] = self.decode_step(
                        nn,
                        &scratch,
                        &caches[b],
                        next_tokens[b],
                        step + 1,
                        prefill_len,
                        inputs.key_start,
                    )?;
                }
            }
        }

        // Match HF `BeamSearchScorer.finalize`: skip open beams when `is_done` already triggered.
        if !is_done {
            for b in 0..beams {
                if beam_scores[b].is_finite() {
                    let norm_score = beam_scores[b] / lp_denom(beam_seqs[b].len());
                    finished.push((norm_score, beam_seqs[b].clone()));
                }
            }
        }
        finished.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut best = finished.into_iter().next().map(|(_, s)| s).unwrap_or_default();
        if best.last().copied() != Some(STOP_MEL_TOKEN) && best.len() < max_new {
            best.push(STOP_MEL_TOKEN);
        }
        Ok(best)
    }
}

struct DecodeScratch {
    x_a: wgpu::Buffer,
    h: wgpu::Buffer,
    qkv: wgpu::Buffer,
    q: wgpu::Buffer,
    k: wgpu::Buffer,
    v: wgpu::Buffer,
    attn: wgpu::Buffer,
    fc: wgpu::Buffer,
    act: wgpu::Buffer,
    ln_f: wgpu::Buffer,
    fn_out: wgpu::Buffer,
    logits: wgpu::Buffer,
}

fn apply_repetition_penalty(scores: &mut [f32], seen: &HashSet<u32>, penalty: f32) {
    if penalty == 1.0 {
        return;
    }
    for &id in seen {
        let i = id as usize;
        if i < scores.len() {
            let s = scores[i];
            scores[i] = if s < 0.0 { s * penalty } else { s / penalty };
        }
    }
}

fn argmax(scores: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in scores.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

fn log_softmax(x: &[f32]) -> Vec<f32> {
    let mx = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f64;
    for &v in x {
        if v.is_finite() {
            sum += ((v - mx) as f64).exp();
        }
    }
    let lse = mx as f64 + sum.ln();
    x.iter().map(|&v| (v as f64 - lse) as f32).collect()
}

fn softmax(x: &[f32]) -> Vec<f32> {
    let mx = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !mx.is_finite() {
        return vec![0.0; x.len()];
    }
    let mut out = vec![0.0f32; x.len()];
    let mut sum = 0.0f64;
    for (dst, &v) in out.iter_mut().zip(x) {
        if v.is_finite() && v > -1e30 {
            let e = ((v - mx) as f64).exp();
            *dst = e as f32;
            sum += e;
        }
    }
    if sum > 0.0 {
        let inv = (1.0 / sum) as f32;
        for dst in &mut out {
            *dst *= inv;
        }
    }
    out
}

fn apply_top_k(scores: &mut [f32], top_k: usize, min_keep: usize) {
    if top_k == 0 || top_k >= scores.len() {
        return;
    }
    let k = top_k.max(min_keep).min(scores.len());
    let mut copy = scores.to_vec();
    let (_, &mut thresh, _) = copy.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a));
    for v in scores {
        if *v < thresh {
            *v = f32::NEG_INFINITY;
        }
    }
}

/// Port of `indextts/utils/typical_sampling.py::TypicalLogitsWarper`.
fn apply_typical(scores: &mut [f32], mass: f32, min_keep: usize) {
    if !(mass > 0.0 && mass < 1.0) {
        return;
    }
    let normalized = log_softmax(scores);
    let mut ent = 0.0f64;
    for &lp in &normalized {
        if lp.is_finite() {
            let p = (lp as f64).exp();
            ent -= (lp as f64) * p;
        }
    }
    let mut order: Vec<usize> = (0..scores.len()).collect();
    let shifted: Vec<f32> = normalized
        .iter()
        .map(|&lp| ((-lp as f64) - ent).abs() as f32)
        .collect();
    order.sort_by(|&a, &b| shifted[a].total_cmp(&shifted[b]));
    let sorted_scores: Vec<f32> = order.iter().map(|&i| scores[i]).collect();
    let probs = softmax(&sorted_scores);
    let mut cum = 0.0f32;
    let mut last_ind = 0usize;
    for (pos, &p) in probs.iter().enumerate() {
        cum += p;
        if cum < mass {
            last_ind = pos + 1;
        }
    }
    let last_ind = last_ind.min(order.len() - 1);
    let cutoff = shifted[order[last_ind]];
    for (pos, &idx) in order.iter().enumerate() {
        if pos >= min_keep && shifted[idx] > cutoff {
            scores[idx] = f32::NEG_INFINITY;
        }
    }
}

fn entropy_seed() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let pid = std::process::id() as u64;
    let c = COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut z = nanos ^ pid.rotate_left(21) ^ c.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn top_k_indices(scores: &[f32], k: usize) -> Vec<usize> {
    let mut idxs: Vec<usize> = scores
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| if v.is_finite() { Some(i) } else { None })
        .collect();
    if idxs.is_empty() || k == 0 {
        return Vec::new();
    }
    let keep = k.min(idxs.len());
    if keep < idxs.len() {
        idxs.select_nth_unstable_by(keep - 1, |&a, &b| {
            scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b))
        });
        idxs.truncate(keep);
    }
    idxs.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));
    idxs
}

/// Port of HF `TopPLogitsWarper`: sort ascending and remove tokens with
/// `cumsum(probs) <= 1.0 - top_p`, always keeping at least `min_keep` top tokens.
/// Compacts away `-inf` entries before sorting so `top_k` + `top_p` sorts ~30 items
/// instead of the entire 8194-token vocabulary.
fn apply_top_p(scores: &mut [f32], top_p: f32, min_keep: usize) {
    if top_p >= 1.0 {
        return;
    }
    let mut order: Vec<usize> = scores
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| if v.is_finite() { Some(i) } else { None })
        .collect();
    if order.len() <= min_keep {
        return;
    }
    order.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]).then_with(|| a.cmp(&b)));
    let sorted_scores: Vec<f32> = order.iter().map(|&i| scores[i]).collect();
    let probs = softmax(&sorted_scores);
    let keep_tail = order.len().saturating_sub(min_keep);
    let thresh = 1.0 - top_p;
    let mut cum = 0.0f32;
    for pos in 0..order.len() {
        cum += probs[pos];
        if pos < keep_tail && cum <= thresh {
            scores[order[pos]] = f32::NEG_INFINITY;
        }
    }
}

struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self { state: seed.wrapping_add(0x9e37_79b9_7f4a_7c15) }
    }
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
    fn sample_one(&mut self, probs: &[f32]) -> u32 {
        let u = self.next_f32();
        let mut cum = 0.0f32;
        for (i, &p) in probs.iter().enumerate() {
            cum += p;
            if u < cum && p > 0.0 {
                return i as u32;
            }
        }
        probs
            .iter()
            .enumerate()
            .rev()
            .find(|&(_, &p)| p > 0.0)
            .map(|(i, _)| i as u32)
            .unwrap_or(0)
    }
    fn sample_without_replacement(&mut self, probs: &[f32], k: usize) -> Vec<usize> {
        let mut weights = probs.to_vec();
        let mut out = Vec::with_capacity(k);
        for _ in 0..k {
            let sum: f32 = weights.iter().sum();
            if sum <= 0.0 {
                break;
            }
            let target = self.next_f32() * sum;
            let mut cum = 0.0f32;
            let mut chosen = None;
            for (i, &w) in weights.iter().enumerate() {
                if w <= 0.0 {
                    continue;
                }
                cum += w;
                if target < cum {
                    chosen = Some(i);
                    break;
                }
            }
            let idx = chosen.unwrap_or_else(|| {
                weights
                    .iter()
                    .enumerate()
                    .rev()
                    .find(|&(_, &w)| w > 0.0)
                    .map(|(i, _)| i)
                    .unwrap_or(0)
            });
            out.push(idx);
            weights[idx] = 0.0;
        }
        out
    }
}

/// Remove the first `STOP_MEL_TOKEN` (8193) and everything after it.
pub fn truncate_codes(codes: &[u32]) -> &[u32] {
    match codes.iter().position(|&c| c == STOP_MEL_TOKEN) {
        Some(pos) => &codes[..pos],
        None => codes,
    }
}

/// Port of `IndexTTS2.remove_long_silence`: count `silent_token` across the full
/// row before truncating at the first `stop_mel_token`, and shrink runs when total
/// silent count exceeds `max_consecutive`.
pub fn remove_long_silence(codes: &[u32], silent_token: u32, max_consecutive: usize) -> Vec<u32> {
    let silent_count = codes.iter().filter(|&&c| c == silent_token).count();
    let trimmed = truncate_codes(codes);
    if silent_count <= max_consecutive {
        return trimmed.to_vec();
    }
    let mut out = Vec::with_capacity(trimmed.len());
    let mut run = 0usize;
    for &c in trimmed {
        if c != silent_token {
            out.push(c);
            run = 0;
        } else if run < 10 {
            out.push(c);
            run += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remove_long_silence_counts_full_row_before_truncate() {
        let mut codes = vec![10, 52, 52, 52, 52, 52, 52, 52, 52, 52, 52, 52, 11, STOP_MEL_TOKEN];
        codes.extend(std::iter::repeat_n(52u32, 20));
        // 11 silences before stop + 20 after = 31 > 30, so run before stop is capped at 10.
        let out = remove_long_silence(&codes, 52, 30);
        assert_eq!(out.iter().filter(|&&c| c == 52).count(), 10);
    }

    #[test]
    fn top_k_indices_deterministic_tie_break() {
        let scores = [0.0f32, 2.0, f32::NEG_INFINITY, 2.0, 1.0];
        assert_eq!(top_k_indices(&scores, 3), vec![1, 3, 4]);
    }

    #[test]
    fn top_p_respects_min_keep_and_exact_boundary() {
        let mut scores = [0.0f32, 0.0, 0.0, 0.0];
        apply_top_p(&mut scores, 0.5, 1);
        // Ascending cumsum: 0.25, 0.50 (<= 0.5 removed), 0.75, 1.00 kept.
        assert_eq!(scores.iter().filter(|&&v| v.is_finite()).count(), 2);

        let mut scores2 = [0.0f32, 0.0];
        apply_top_p(&mut scores2, 0.0, 2);
        assert_eq!(scores2.iter().filter(|&&v| v.is_finite()).count(), 2);
    }
}
