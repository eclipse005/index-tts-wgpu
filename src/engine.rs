//! Stateful, reusable `IndexTtsEngine` aligned 1:1 with `indextts/infer_v2_5.py::IndexTTS2`.
//!
//! Features:
//! - Resident mode (keeps `GPT + Codec + S2Mel + BigVGAN` resident on GPU; lazy-loads
//!   `W2vGpu` / `SpkGpu` only on reference-audio cache miss and `QwenEmotion` on demand)
//!   AND staged mode (loads/frees each stage for ultra-low peak VRAM).
//! - Reference speaker & emotion feature caching (`spk_w2v`, `emo_w2v`, `style`,
//!   `ref_mel`, `prompt_condition`).
//! - Full API alignment: `use_random`, `normalize_emo_vec`, `remove_long_silence`,
//!   `typical_sampling`/`typical_mass`, `length_penalty`, `stream_return` with
//!   `quick_streaming_tokens`, `low_vram` auto-chunking (>40 chars), `glossary`
//!   load/save, and in-memory `(sample_rate, Vec<i16>)` return when `output_path` is `None`.

use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Instant, UNIX_EPOCH};

use crate::audio;
use crate::bigvgan::BigVgan;
use crate::bigvgan_gpu::BigVganGpu;
use crate::codec::Codec;
use crate::codec_v2::CodecV2;
use crate::config::{AudioCfg, ModelCfg, ModelVersion, Paths};
use crate::gpt::{remove_long_silence, truncate_codes, GptModel, GptSampling};
use crate::gpu::device::{is_auto_spec, is_cpu_spec, open_device, DeviceState};
use crate::nn::Nn;
use crate::qwen_emo::QwenEmotion;
use crate::s2mel::S2Mel;
use crate::spk::CAMPPlus;
use crate::spk_gpu::SpkGpu;
use crate::spm::SpmTokenizer;
use crate::tiktoken::{lang_to_token, Tiktoken};
use crate::tn::{GlossaryEntry, TextNormalizer};
use crate::w2v::W2vCpu;
use crate::w2v_gpu::W2vGpu;
use crate::weights::Weights;

const EMO_BIAS: [f32; 8] = [0.9375, 0.875, 1.0, 1.0, 0.9375, 0.9375, 0.6875, 0.5625];
const MAX_REF_SECONDS: f32 = 15.0;
const MAX_SPK_CACHE_BYTES: usize = 192 * 1024 * 1024;
const MAX_EMO_CACHE_BYTES: usize = 64 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct EngineOptions {
    pub device: Option<String>,
    /// Keep GPT/Codec/S2Mel/BigVGAN resident across calls (~2.2–3.2 GB VRAM).
    /// Set `false` for ultra-low-VRAM staged loading per call.
    pub resident: bool,
    /// Load QwenEmotion when `use_emo_text=true` (and keep it resident if `resident=true`).
    pub use_qwen_emo: bool,
    /// Automatically split long text (>40 chars) on punctuation when not streaming.
    pub low_vram: bool,
    pub glossary_path: Option<String>,
    /// Token budget for QwenEmotion generation when `use_emo_text=true` (clamped to `MAX_ATTN_KEYS`).
    pub qwen_max_new_tokens: usize,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            device: None,
            resident: true,
            use_qwen_emo: false,
            low_vram: false,
            glossary_path: None,
            qwen_max_new_tokens: 256,
        }
    }
}

#[derive(Debug, Clone)]
pub struct InferParams {
    pub text: String,
    pub lang: String,
    pub spk_audio_prompt: String,
    pub output_path: Option<String>,
    pub emo_audio_prompt: Option<String>,
    pub emo_alpha: f32,
    pub emo_vector: Option<[f32; 8]>,
    pub use_emo_text: bool,
    pub emo_text: Option<String>,
    pub use_random: bool,
    pub interval_silence_ms: u32,
    pub verbose: bool,
    pub max_text_tokens_per_segment: usize,
    pub quick_streaming_tokens: usize,
    pub duration_factor: f64,
    pub text_normalization: bool,
    pub diffusion_steps: usize,
    pub cfg_rate: f32,
    pub sampling: GptSampling,
}

impl Default for InferParams {
    fn default() -> Self {
        Self {
            text: String::new(),
            lang: "ZH".to_string(),
            spk_audio_prompt: String::new(),
            output_path: None,
            emo_audio_prompt: None,
            emo_alpha: 1.0,
            emo_vector: None,
            use_emo_text: false,
            emo_text: None,
            use_random: false,
            interval_silence_ms: 200,
            verbose: false,
            max_text_tokens_per_segment: 120,
            quick_streaming_tokens: 0,
            duration_factor: 1.0,
            text_normalization: true,
            diffusion_steps: 25,
            cfg_rate: 0.7,
            sampling: GptSampling::default(),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct InferStats {
    pub prompt_s: f32,
    pub qwen_emo_s: f32,
    pub gpt_s: f32,
    pub s2mel_s: f32,
    pub bigvgan_s: f32,
    pub total_s: f32,
    pub audio_s: f32,
    pub segments: usize,
    pub total_codes: usize,
    pub prompt_cache_hit: bool,
    pub emo_cache_hit: bool,
    pub hit_cap: bool,
}

pub struct InferResult {
    pub sample_rate: u32,
    pub pcm16: Vec<i16>,
    pub stats: InferStats,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RefKey {
    path: PathBuf,
    len: u64,
    modified_ns: u128,
}

fn ref_key(path: &str) -> Result<RefKey> {
    let meta = std::fs::metadata(path).with_context(|| format!("stat {path}"))?;
    let canon = std::fs::canonicalize(path).unwrap_or_else(|_| PathBuf::from(path));
    let modified_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    Ok(RefKey {
        path: canon,
        len: meta.len(),
        modified_ns,
    })
}

struct SpkCache {
    key: RefKey,
    bytes: usize,
    w2v_emb: Arc<Vec<f32>>,
    w2v_rows: usize,
    style: Arc<Vec<f32>>,
    ref_mel_tm: Arc<Vec<f32>>,
    ref_mel_frames: usize,
    prompt_cond: Option<Arc<Vec<f32>>>,
    spk_lat: Option<Arc<Vec<f32>>>,
    emovec: Option<Arc<Vec<f32>>>,
}

impl SpkCache {
    fn recalc_bytes(&mut self) {
        let mut elems = self.w2v_emb.len() + self.style.len() + self.ref_mel_tm.len();
        if let Some(ref v) = self.prompt_cond {
            elems += v.len();
        }
        if let Some(ref v) = self.spk_lat {
            elems += v.len();
        }
        if let Some(ref v) = self.emovec {
            elems += v.len();
        }
        self.bytes = elems * std::mem::size_of::<f32>();
    }
}

struct EmoCache {
    key: RefKey,
    bytes: usize,
    w2v_emb: Arc<Vec<f32>>,
    w2v_rows: usize,
    emovec: Option<Arc<Vec<f32>>>,
}

impl EmoCache {
    fn recalc_bytes(&mut self) {
        let mut elems = self.w2v_emb.len();
        if let Some(ref v) = self.emovec {
            elems += v.len();
        }
        self.bytes = elems * std::mem::size_of::<f32>();
    }
}

fn touch_spk(cache: &mut Vec<SpkCache>, key: &RefKey) -> Option<usize> {
    let idx = cache.iter().position(|c| &c.key == key)?;
    let last = cache.len() - 1;
    if idx != last {
        let entry = cache.remove(idx);
        cache.push(entry);
    }
    Some(last)
}

fn touch_emo(cache: &mut Vec<EmoCache>, key: &RefKey) -> Option<usize> {
    let idx = cache.iter().position(|c| &c.key == key)?;
    let last = cache.len() - 1;
    if idx != last {
        let entry = cache.remove(idx);
        cache.push(entry);
    }
    Some(last)
}

fn evict_spk(cache: &mut Vec<SpkCache>) {
    let mut total: usize = cache.iter().map(|c| c.bytes).sum();
    while total > MAX_SPK_CACHE_BYTES && cache.len() > 1 {
        total = total.saturating_sub(cache.remove(0).bytes);
    }
}

fn evict_emo(cache: &mut Vec<EmoCache>) {
    let mut total: usize = cache.iter().map(|c| c.bytes).sum();
    while total > MAX_EMO_CACHE_BYTES && cache.len() > 1 {
        total = total.saturating_sub(cache.remove(0).bytes);
    }
}

enum CodecModel {
    V25(Codec),
    V2(CodecV2),
}

impl CodecModel {
    fn load(nn: &Nn, paths: &Paths) -> Result<Self> {
        match paths.version {
            ModelVersion::V2 => Ok(Self::V2(CodecV2::load(nn, &paths.codec)?)),
            ModelVersion::V25 => Ok(Self::V25(Codec::load(nn, &paths.codec)?)),
        }
    }
}

enum TokenizerModel {
    V25(Tiktoken),
    V2(SpmTokenizer),
}

enum EngineTarget {
    Gpu(DeviceState),
    Cpu,
}

impl EngineTarget {
    fn resolve(spec: Option<&str>) -> Result<Self> {
        if is_cpu_spec(spec) {
            return Ok(Self::Cpu);
        }
        if is_auto_spec(spec) {
            return match open_device(Some("auto")) {
                Ok(dev) => Ok(Self::Gpu(dev)),
                Err(err) => {
                    eprintln!(
                        "[device] no usable hardware GPU ({err:#}); falling back to pure-Rust CPU backend"
                    );
                    Ok(Self::Cpu)
                }
            };
        }
        Ok(Self::Gpu(open_device(spec)?))
    }

    fn open_nn(&self) -> Nn {
        match self {
            EngineTarget::Gpu(dev) => Nn::open_on(dev),
            EngineTarget::Cpu => Nn::open_cpu(),
        }
    }
}

enum W2vBackend {
    Gpu(W2vGpu),
    Cpu(W2vCpu),
}

impl W2vBackend {
    fn load(target: &EngineTarget, weights: &Path, stats: &Path) -> Result<Self> {
        match target {
            EngineTarget::Gpu(dev) => Ok(Self::Gpu(W2vGpu::load_on(dev, weights, stats)?)),
            EngineTarget::Cpu => Ok(Self::Cpu(W2vCpu::load(weights, stats)?)),
        }
    }

    fn forward_with_mask(&self, features: &[f32], rows: usize, mask: &[u32]) -> Result<Vec<f32>> {
        match self {
            W2vBackend::Gpu(g) => g.forward_with_mask(features, rows, mask),
            W2vBackend::Cpu(c) => c.forward_with_mask(features, rows, mask),
        }
    }
}

enum SpkBackend {
    Gpu(SpkGpu),
    Cpu(CAMPPlus),
}

impl SpkBackend {
    fn load(target: &EngineTarget, model_path: &Path) -> Result<Self> {
        match target {
            EngineTarget::Gpu(dev) => Ok(Self::Gpu(SpkGpu::load_on(dev, model_path)?)),
            EngineTarget::Cpu => Ok(Self::Cpu(CAMPPlus::load(model_path)?)),
        }
    }

    fn forward(&self, fbank: &[f32], frames: usize) -> Result<Vec<f32>> {
        match self {
            SpkBackend::Gpu(g) => g.forward(fbank, frames),
            SpkBackend::Cpu(c) => c.forward(fbank, frames),
        }
    }
}

enum BigVganBackend {
    Gpu(BigVganGpu),
    Cpu(BigVgan),
}

impl BigVganBackend {
    fn load(target: &EngineTarget, paths: &Paths) -> Result<Self> {
        match target {
            EngineTarget::Gpu(dev) => Ok(Self::Gpu(BigVganGpu::load_on(
                dev,
                &paths.bigvgan_weights,
                paths.bigvgan_cfg()?,
            )?)),
            EngineTarget::Cpu => Ok(Self::Cpu(BigVgan::load(
                &paths.bigvgan_weights,
                paths.bigvgan_cfg()?,
            )?)),
        }
    }

    fn forward(&self, mel: &[f32], frames: usize) -> Result<Vec<f32>> {
        match self {
            BigVganBackend::Gpu(g) => g.forward(mel, frames),
            BigVganBackend::Cpu(c) => c.forward(mel, frames),
        }
    }
}

struct ResidentModels {
    nn: Nn,
    gpt: GptModel,
    codec: CodecModel,
    s2mel: S2Mel,
    bigvgan: BigVganBackend,
    qwen_emo: Option<QwenEmotion>,
    w2v: Option<W2vBackend>,
    spk: Option<SpkBackend>,
}

/// Reusable IndexTTS-2.0 / 2.5 inference engine mirroring `indextts/infer_v2*.py::IndexTTS2`.
pub struct IndexTtsEngine {
    paths: Paths,
    model_cfg: ModelCfg,
    audio_cfg: AudioCfg,
    opts: EngineOptions,
    target: EngineTarget,
    tok: TokenizerModel,
    tn: TextNormalizer,
    spk_matrix: Vec<f32>,
    emo_matrix: Vec<f32>,
    spk_cache: Vec<SpkCache>,
    emo_cache: Vec<EmoCache>,
    resident: Option<ResidentModels>,
    rand_state: u64,
}

impl IndexTtsEngine {
    pub fn new(paths: Paths, opts: EngineOptions) -> Result<Self> {
        let model_cfg = paths.model_cfg();
        let audio_cfg = AudioCfg::default();
        let tok = match paths.version {
            ModelVersion::V2 => TokenizerModel::V2(SpmTokenizer::load(&paths.tokenizer)?),
            ModelVersion::V25 => TokenizerModel::V25(Tiktoken::load(&paths.tokenizer)?),
        };
        let mut tn = TextNormalizer::load_with_model_dir(paths.gpt.parent())?;
        if let Some(ref gpath) = opts.glossary_path {
            tn.load_glossary_yaml(Path::new(gpath))?;
        } else if let Some(dir) = paths.gpt.parent() {
            let default_g = dir.join("glossary.yaml");
            if default_g.is_file() {
                tn.load_glossary_yaml(&default_g)?;
            }
        }
        let spk_matrix = load_matrix(&paths.spk_matrix, &model_cfg.emo_num, 192)?;
        let emo_matrix = load_matrix(&paths.emo_matrix, &model_cfg.emo_num, 1280)?;

        let target = EngineTarget::resolve(opts.device.as_deref())?;
        let resident = if opts.resident {
            let nn = target.open_nn();
            let gpt = GptModel::load(&nn, &paths.gpt)?;
            let codec = CodecModel::load(&nn, &paths)?;
            let s2mel = S2Mel::load(&nn, &paths.s2mel)?;
            let bigvgan = BigVganBackend::load(&target, &paths)?;
            let qwen_emo = if opts.use_qwen_emo {
                let qdir = paths
                    .qwen_dir
                    .as_deref()
                    .context("use_qwen_emo=true requires qwen0.6bemo4-merge under the model root")?;
                Some(QwenEmotion::load(&nn, qdir)?)
            } else {
                None
            };
            Some(ResidentModels {
                nn,
                gpt,
                codec,
                s2mel,
                bigvgan,
                qwen_emo,
                w2v: None,
                spk: None,
            })
        } else {
            None
        };

        Ok(Self {
            paths,
            model_cfg,
            audio_cfg,
            opts,
            target,
            tok,
            tn,
            spk_matrix,
            emo_matrix,
            spk_cache: Vec::new(),
            emo_cache: Vec::new(),
            resident,
            rand_state: entropy_seed(),
        })
    }

    pub fn load_glossary(&mut self, entries: impl IntoIterator<Item = (String, GlossaryEntry)>) {
        self.tn.load_glossary(entries);
    }

    pub fn load_glossary_yaml(&mut self, path: &Path) -> Result<()> {
        self.tn.load_glossary_yaml(path)
    }

    pub fn save_glossary_yaml(&self, path: &Path) -> Result<()> {
        self.tn.save_glossary_yaml(path)
    }

    pub fn clear_prompt_cache(&mut self) {
        self.spk_cache.clear();
        self.emo_cache.clear();
    }

    /// Exact port of `IndexTTS2.normalize_emo_vec`.
    pub fn normalize_emo_vec(mut emo_vector: [f32; 8], apply_bias: bool) -> [f32; 8] {
        if apply_bias {
            for i in 0..8 {
                emo_vector[i] *= EMO_BIAS[i];
            }
        }
        let sum: f32 = emo_vector.iter().sum();
        if sum > 0.8 {
            let scale = 0.8 / sum;
            for v in &mut emo_vector {
                *v *= scale;
            }
        }
        emo_vector
    }

    fn next_rand_u64(&mut self) -> u64 {
        self.rand_state = self.rand_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        splitmix64(self.rand_state)
    }

    fn ensure_prompts(
        &mut self,
        spk_path: &str,
        emo_path: &str,
    ) -> Result<(RefKey, RefKey, bool, bool)> {
        let spk_key = ref_key(spk_path)?;
        let same_as_spk = emo_path == spk_path;
        let emo_key = if same_as_spk {
            spk_key.clone()
        } else {
            ref_key(emo_path)?
        };
        let same_as_spk = emo_key == spk_key;

        let need_spk = touch_spk(&mut self.spk_cache, &spk_key).is_none();
        let need_emo = !same_as_spk && touch_emo(&mut self.emo_cache, &emo_key).is_none();

        if need_spk || need_emo {
            // Prepare CPU audio features before borrowing resident GPU encoders.
            let spk_inputs = if need_spk {
                let (raw_wav, sr) = load_and_cut(spk_path, MAX_REF_SECONDS)?;
                // Align with `infer_v2_5.py` (`librosa.load(sr=22050)` then `Resample(22050, 16000)`);
                // avoid lossy 16k->22k->16k round-trip when input is already 16 kHz.
                let (wav_22k, wav_16k) = if sr == 22050 {
                    let w16 = audio::resample(&raw_wav, 22050, 16000);
                    (raw_wav, w16)
                } else if sr == 16000 {
                    let w22 = audio::resample(&raw_wav, 16000, 22050);
                    (w22, raw_wav)
                } else {
                    let w22 = audio::resample(&raw_wav, sr, 22050);
                    let w16 = audio::resample(&w22, 22050, 16000);
                    (w22, w16)
                };
                let (ref_mel_cm, ref_mel_frames) = audio::mel_spectrogram(
                    &wav_22k,
                    self.audio_cfg.sample_rate,
                    self.audio_cfg.n_fft,
                    self.audio_cfg.hop_length,
                    self.audio_cfg.win_length,
                    self.audio_cfg.n_mels,
                    self.audio_cfg.fmin,
                    self.audio_cfg.fmax,
                )?;
                let ref_mel_tm = cm_to_tm(&ref_mel_cm, 80, ref_mel_frames);
                let (wf, wm, wr) = audio::w2v_bert_features_with_mask(&wav_16k);
                let fbank = audio::kaldi_fbank_16k(&wav_16k);
                let fbank_frames = fbank.len() / 80;
                Some((ref_mel_tm, ref_mel_frames, wf, wm, wr, fbank, fbank_frames))
            } else {
                None
            };
            let emo_inputs = if need_emo {
                let (ewav, esr) = load_and_cut(emo_path, MAX_REF_SECONDS)?;
                let e16 = if esr == 16000 {
                    ewav
                } else {
                    audio::resample(&ewav, esr, 16000)
                };
                let (ef, em, er) = audio::w2v_bert_features_with_mask(&e16);
                Some((ef, em, er))
            } else {
                None
            };

            let keep_encoders = self.resident.is_some() && !self.opts.low_vram;
            let (spk_out, emo_out) = if keep_encoders {
                let res = self.resident.as_mut().unwrap();
                if res.w2v.is_none() {
                    res.w2v = Some(W2vBackend::load(
                        &self.target,
                        &self.paths.w2v_weights,
                        &self.paths.w2v_stats,
                    )?);
                }
                let spk_out = if let Some((ref_mel_tm, ref_mel_frames, wf, wm, wr, fbank, fbank_frames)) = spk_inputs {
                    let w2v_emb = res.w2v.as_ref().unwrap().forward_with_mask(&wf, wr, &wm)?;
                    if res.spk.is_none() {
                        res.spk = Some(SpkBackend::load(&self.target, &self.paths.campplus)?);
                    }
                    let style = res.spk.as_ref().unwrap().forward(&fbank, fbank_frames)?;
                    Some((w2v_emb, wr, style, ref_mel_tm, ref_mel_frames))
                } else {
                    None
                };
                let emo_out = if let Some((ef, em, er)) = emo_inputs {
                    let emb = res.w2v.as_ref().unwrap().forward_with_mask(&ef, er, &em)?;
                    Some((emb, er))
                } else {
                    None
                };
                (spk_out, emo_out)
            } else {
                let w2v = W2vBackend::load(&self.target, &self.paths.w2v_weights, &self.paths.w2v_stats)?;
                let spk_out = if let Some((ref_mel_tm, ref_mel_frames, wf, wm, wr, fbank, fbank_frames)) = spk_inputs {
                    let w2v_emb = w2v.forward_with_mask(&wf, wr, &wm)?;
                    let spk = SpkBackend::load(&self.target, &self.paths.campplus)?;
                    let style = spk.forward(&fbank, fbank_frames)?;
                    Some((w2v_emb, wr, style, ref_mel_tm, ref_mel_frames))
                } else {
                    None
                };
                let emo_out = if let Some((ef, em, er)) = emo_inputs {
                    let emb = w2v.forward_with_mask(&ef, er, &em)?;
                    Some((emb, er))
                } else {
                    None
                };
                (spk_out, emo_out)
            };

            if let Some((w2v_emb, wr, style, ref_mel_tm, ref_mel_frames)) = spk_out {
                let mut entry = SpkCache {
                    key: spk_key.clone(),
                    bytes: 0,
                    w2v_emb: Arc::new(w2v_emb),
                    w2v_rows: wr,
                    style: Arc::new(style),
                    ref_mel_tm: Arc::new(ref_mel_tm),
                    ref_mel_frames,
                    prompt_cond: None,
                    spk_lat: None,
                    emovec: None,
                };
                entry.recalc_bytes();
                self.spk_cache.push(entry);
                evict_spk(&mut self.spk_cache);
            }
            if let Some((emb, er)) = emo_out {
                let mut entry = EmoCache {
                    key: emo_key.clone(),
                    bytes: 0,
                    w2v_emb: Arc::new(emb),
                    w2v_rows: er,
                    emovec: None,
                };
                entry.recalc_bytes();
                self.emo_cache.push(entry);
                evict_emo(&mut self.emo_cache);
            }
        }
        Ok((spk_key, emo_key, !need_spk, same_as_spk || !need_emo))
    }

    fn blend_emo_vector(
        &mut self,
        style: &[f32],
        emo_vec_raw: [f32; 8],
        emo_alpha: f32,
        use_random: bool,
        emo_seed: Option<u64>,
        base_emovec: &[f32],
    ) -> Vec<f32> {
        // Match `infer_v2_5.py::infer_generator`: scale by clamped emo_alpha and truncate to 4 decimals.
        let alpha = emo_alpha.clamp(0.0, 1.0);
        let mut w = emo_vec_raw;
        if alpha != 1.0 {
            for x in &mut w {
                *x = ((*x * alpha * 10000.0) as i32) as f32 / 10000.0;
            }
        }
        let mut seeded_state = emo_seed.unwrap_or(0);
        let style_norm = l2_norm(style);
        let mut emo_mat = vec![0.0f32; 1280];
        let mut row_off = 0usize;
        let emo_num = self.model_cfg.emo_num;
        for (g, &cnt) in emo_num.iter().enumerate() {
            let chosen = if use_random {
                let r = if emo_seed.is_some() {
                    seeded_state = seeded_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                    (splitmix64(seeded_state) % (cnt.max(1) as u64)) as usize
                } else {
                    (self.next_rand_u64() % (cnt.max(1) as u64)) as usize
                };
                row_off + r
            } else {
                let mut best_row = row_off;
                let mut best_sim = f32::NEG_INFINITY;
                for r in row_off..row_off + cnt {
                    let row = &self.spk_matrix[r * 192..(r + 1) * 192];
                    let dot: f32 = style.iter().zip(row).map(|(a, b)| a * b).sum();
                    let sim = dot / (style_norm * l2_norm(row)).max(1e-12);
                    if sim > best_sim {
                        best_sim = sim;
                        best_row = r;
                    }
                }
                best_row
            };
            let erow = &self.emo_matrix[chosen * 1280..(chosen + 1) * 1280];
            let wg = w[g];
            for d in 0..1280 {
                emo_mat[d] += wg * erow[d];
            }
            row_off += cnt;
        }
        let wsum: f32 = w.iter().sum();
        let keep = 1.0 - wsum;
        base_emovec
            .iter()
            .zip(&emo_mat)
            .map(|(b, e)| e + keep * b)
            .collect()
    }

    fn prepare_segments(&self, params: &InferParams) -> Result<(Vec<Vec<u32>>, u32, String)> {
        let prepared = self
            .tn
            .prepare_text(&params.text, &params.lang, params.text_normalization);
        match &self.tok {
            TokenizerModel::V25(tok) => {
                let lang_prefix = format!("<|{}|> ", params.lang.to_ascii_lowercase());
                let segments = self.tn.split_text_by_tokens_with_limit(
                    tok,
                    &prepared,
                    params.max_text_tokens_per_segment,
                    &lang_prefix,
                    self.model_cfg.max_text_tokens,
                )?;
                let lang_id = lang_to_token(&params.lang);
                let mut seg_tokens = Vec::with_capacity(segments.len());
                for seg in &segments {
                    let mut ids = tok.encode(&format!("{lang_prefix}{seg}"))?;
                    ids.push(self.model_cfg.stop_text_token);
                    seg_tokens.push(ids);
                }
                Ok((seg_tokens, lang_id, prepared))
            }
            TokenizerModel::V2(spm) => {
                let toks = spm.tokenize(&prepared);
                if toks.is_empty() {
                    bail!("input text produced zero tokens after normalization");
                }
                let segments = spm.split_segments(
                    &toks,
                    params.max_text_tokens_per_segment.min(self.model_cfg.max_text_tokens),
                    params.quick_streaming_tokens,
                );
                let seg_tokens: Vec<Vec<u32>> = segments
                    .iter()
                    .map(|s| spm.convert_tokens_to_ids(s))
                    .collect();
                Ok((seg_tokens, 0, prepared))
            }
        }
    }

    fn make_seg_seeds(
        &mut self,
        base_seed: Option<u64>,
        chunk_idx: usize,
        count: usize,
    ) -> (Option<u64>, Vec<(u64, u64)>) {
        let emo_seed = base_seed
            .map(|s| splitmix64(s ^ 0xE30_5EED_u64.wrapping_add(chunk_idx as u64)));
        let seg_seeds = (0..count)
            .map(|i| match base_seed {
                Some(s) => (
                    splitmix64(
                        s ^ ((chunk_idx as u64) << 32)
                            ^ (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15),
                    ),
                    splitmix64(
                        s ^ 0xCF3_0001_u64
                            ^ ((chunk_idx as u64) << 32)
                            ^ (i as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9),
                    ),
                ),
                None => (self.next_rand_u64(), self.next_rand_u64()),
            })
            .collect();
        (emo_seed, seg_seeds)
    }

    /// Synthesize speech, matching `IndexTTS2.infer`.
    pub fn infer(&mut self, params: &InferParams) -> Result<InferResult> {
        let mut full_f32: Vec<f32> = Vec::new();
        let did_chunk = self.opts.low_vram && params.text.chars().count() > 40;
        let mut stats = self.infer_with_callback(params, false, |chunk| {
            full_f32.extend_from_slice(chunk);
        })?;
        // Fade once: low_vram chunking already fades each chunk individually.
        if !did_chunk {
            audio::fade_out_tail(&mut full_f32, self.audio_cfg.sample_rate, 20.0);
        }
        stats.audio_s = full_f32.len() as f32 / self.audio_cfg.sample_rate as f32;
        if let Some(ref out_path) = params.output_path {
            audio::write_pcm16_wav(out_path, &full_f32, self.audio_cfg.sample_rate)?;
        }
        let pcm16: Vec<i16> = full_f32
            .iter()
            .map(|&s| (s * 32767.0).clamp(-32767.0, 32767.0) as i16)
            .collect();
        Ok(InferResult {
            sample_rate: self.audio_cfg.sample_rate,
            pcm16,
            stats,
        })
    }

    /// Streaming synthesis matching `IndexTTS2.infer(..., stream_return=True)`.
    /// Calls `on_chunk` with normalized `[-1, 1]` f32 audio for each segment and
    /// each inter-segment (plus trailing) silence interval as soon as it is
    /// produced. `stats.audio_s` counts all emitted samples including trailing silence.
    pub fn infer_stream<F>(&mut self, params: &InferParams, mut on_chunk: F) -> Result<InferStats>
    where
        F: FnMut(&[f32]),
    {
        let mut emitted = 0usize;
        let mut stats = self.infer_with_callback(params, true, |chunk| {
            emitted += chunk.len();
            on_chunk(chunk);
        })?;
        stats.audio_s = emitted as f32 / self.audio_cfg.sample_rate as f32;
        Ok(stats)
    }

    fn infer_with_callback<F>(
        &mut self,
        params: &InferParams,
        stream_return: bool,
        mut on_chunk: F,
    ) -> Result<InferStats>
    where
        F: FnMut(&[f32]),
    {
        if params.text.trim().is_empty() {
            bail!("input text is empty");
        }
        let t_total = Instant::now();
        let mut stats = InferStats::default();
        let silence_len =
            (self.audio_cfg.sample_rate as f32 * params.interval_silence_ms as f32 / 1000.0) as usize;
        let silence_buf = vec![0.0f32; silence_len];

        // Match `IndexTTS2.infer` low_vram automatic punctuation chunking.
        if self.opts.low_vram && !stream_return && params.text.chars().count() > 40 {
            let chunks = self.tn.split_text_by_punctuation(&params.text, 40);
            if params.verbose {
                eprintln!("[low_vram] split into {} chunks", chunks.len());
            }
            stats.prompt_cache_hit = true;
            stats.emo_cache_hit = true;
            for (i, chunk_text) in chunks.iter().enumerate() {
                let mut sub = params.clone();
                sub.text = chunk_text.clone();
                sub.interval_silence_ms = 0;
                sub.output_path = None;
                let mut chunk_f32: Vec<f32> = Vec::new();
                let s = self.run_single(&sub, false, i, &mut |seg| {
                    chunk_f32.extend_from_slice(seg);
                })?;
                audio::fade_out_tail(&mut chunk_f32, self.audio_cfg.sample_rate, 20.0);
                on_chunk(&chunk_f32);
                stats.prompt_s += s.prompt_s;
                stats.qwen_emo_s += s.qwen_emo_s;
                stats.gpt_s += s.gpt_s;
                stats.s2mel_s += s.s2mel_s;
                stats.bigvgan_s += s.bigvgan_s;
                stats.segments += s.segments;
                stats.total_codes += s.total_codes;
                stats.prompt_cache_hit &= s.prompt_cache_hit;
                stats.emo_cache_hit &= s.emo_cache_hit;
                stats.hit_cap |= s.hit_cap;
                if i + 1 < chunks.len() && silence_len > 0 {
                    on_chunk(&silence_buf);
                }
            }
            stats.total_s = t_total.elapsed().as_secs_f32();
            return Ok(stats);
        }

        let mut s = self.run_single(params, stream_return, 0, &mut on_chunk)?;
        s.total_s = t_total.elapsed().as_secs_f32();
        Ok(s)
    }

    fn run_single<F>(
        &mut self,
        params: &InferParams,
        stream_return: bool,
        chunk_idx: usize,
        on_chunk: &mut F,
    ) -> Result<InferStats>
    where
        F: FnMut(&[f32]),
    {
        let mut stats = InferStats::default();
        let t_total = Instant::now();
        let save_stream_path = if stream_return {
            params.output_path.clone()
        } else {
            None
        };
        let mut stream_save_buf: Vec<f32> = Vec::new();

        let (seg_tokens, lang_id, prepared) = self.prepare_segments(params)?;
        stats.segments = seg_tokens.len();
        if params.verbose {
            eprintln!(
                "[text] {} segment(s), lang={} (id={lang_id}), normalized={prepared:?}",
                seg_tokens.len(),
                params.lang
            );
        }

        // Match `infer_v2_5.py::infer_generator`: Qwen activates strictly on `use_emo_text`.
        let emo_vector = if params.use_emo_text {
            if !self.opts.use_qwen_emo {
                bail!(
                    "use_emo_text=true requires QwenEmotion (enable EngineOptions::use_qwen_emo / --use_emo_text)"
                );
            }
            let qdir = self
                .paths
                .qwen_dir
                .as_deref()
                .context("use_emo_text=true requires qwen0.6bemo4-merge under the model root")?;
            let qtext = params.emo_text.as_deref().unwrap_or(&params.text);
            let t_qe = Instant::now();
            let ev = if let Some(ref mut res) = self.resident {
                if res.qwen_emo.is_none() {
                    res.qwen_emo = Some(QwenEmotion::load(&res.nn, qdir)?);
                }
                res.qwen_emo
                    .as_ref()
                    .unwrap()
                    .infer_vector_with_limit(&res.nn, qtext, self.opts.qwen_max_new_tokens)?
            } else {
                let nn = self.target.open_nn();
                let qe = QwenEmotion::load(&nn, qdir)?;
                qe.infer_vector_with_limit(&nn, qtext, self.opts.qwen_max_new_tokens)?
            };
            stats.qwen_emo_s = t_qe.elapsed().as_secs_f32();
            if params.verbose {
                eprintln!("[qwen_emo] text={qtext:?} -> {ev:?} ({:.2}s)", stats.qwen_emo_s);
            }
            Some(ev)
        } else {
            params.emo_vector
        };

        let emo_path = if emo_vector.is_some() {
            params.spk_audio_prompt.as_str()
        } else {
            params
                .emo_audio_prompt
                .as_deref()
                .unwrap_or(&params.spk_audio_prompt)
        };
        let eff_alpha = if emo_vector.is_some() || emo_path == params.spk_audio_prompt {
            1.0
        } else {
            params.emo_alpha
        };

        if !params.duration_factor.is_finite() || params.duration_factor <= 0.0 {
            bail!("duration_factor must be finite and > 0, got {}", params.duration_factor);
        }

        let t_p = Instant::now();
        let (spk_key, emo_key, spk_hit, emo_hit) =
            self.ensure_prompts(&params.spk_audio_prompt, emo_path)?;
        let same_ref = emo_key == spk_key;
        stats.prompt_cache_hit = spk_hit;
        stats.emo_cache_hit = emo_hit;
        stats.prompt_s = t_p.elapsed().as_secs_f32();

        let (spk_w2v, spk_rows, style, ref_mel_tm, ref_mel_frames, mut prompt_cond_cached, mut spk_lat_cached, mut spk_emo_cached) = {
            let sc = self
                .spk_cache
                .iter()
                .find(|c| c.key == spk_key)
                .expect("spk_cache populated by ensure_prompts");
            (
                Arc::clone(&sc.w2v_emb),
                sc.w2v_rows,
                Arc::clone(&sc.style),
                Arc::clone(&sc.ref_mel_tm),
                sc.ref_mel_frames,
                sc.prompt_cond.clone(),
                sc.spk_lat.clone(),
                sc.emovec.clone(),
            )
        };
        let (emo_w2v, emo_rows, mut emo_vec_cached) = if same_ref {
            (Arc::clone(&spk_w2v), spk_rows, spk_emo_cached.clone())
        } else {
            let ec = self
                .emo_cache
                .iter()
                .find(|c| c.key == emo_key)
                .expect("emo_cache populated by ensure_prompts");
            (Arc::clone(&ec.w2v_emb), ec.w2v_rows, ec.emovec.clone())
        };

        let silence_len =
            (self.audio_cfg.sample_rate as f32 * params.interval_silence_ms as f32 / 1000.0) as usize;
        let silence_buf = vec![0.0f32; silence_len];

        if self.resident.is_some() {
            let spk_lat: Arc<Vec<f32>>;
            let spk_emovec: Arc<Vec<f32>>;
            let emo_emovec: Arc<Vec<f32>>;
            {
                let res = self.resident.as_ref().unwrap();
                let t_g = Instant::now();
                if let Some(cached) = spk_lat_cached.take() {
                    spk_lat = cached;
                } else {
                    spk_lat = Arc::new(compute_spk_lat(&res.gpt, &res.nn, &style, &spk_w2v, spk_rows)?);
                }
                if let Some(cached) = spk_emo_cached.take() {
                    spk_emovec = cached;
                } else {
                    spk_emovec = Arc::new(res.gpt.get_emovec(&res.nn, &spk_w2v, spk_rows)?);
                }
                if same_ref {
                    emo_emovec = Arc::clone(&spk_emovec);
                } else if let Some(cached) = emo_vec_cached.take() {
                    emo_emovec = cached;
                } else {
                    emo_emovec = Arc::new(res.gpt.get_emovec(&res.nn, &emo_w2v, emo_rows)?);
                }
                stats.gpt_s += t_g.elapsed().as_secs_f32();
                if prompt_cond_cached.is_none() {
                    let t_pr = Instant::now();
                    let pc = compute_prompt_cond(
                        &res.s2mel,
                        &res.codec,
                        &res.nn,
                        &spk_w2v,
                        spk_rows,
                        ref_mel_frames,
                    )?;
                    stats.prompt_s += t_pr.elapsed().as_secs_f32();
                    prompt_cond_cached = Some(Arc::new(pc));
                }
            }
            if let Some(sc) = self.spk_cache.iter_mut().find(|c| c.key == spk_key) {
                sc.prompt_cond = prompt_cond_cached.clone();
                sc.spk_lat = Some(Arc::clone(&spk_lat));
                sc.emovec = Some(Arc::clone(&spk_emovec));
                sc.recalc_bytes();
                evict_spk(&mut self.spk_cache);
            }
            if !same_ref {
                if let Some(ec) = self.emo_cache.iter_mut().find(|c| c.key == emo_key) {
                    ec.emovec = Some(Arc::clone(&emo_emovec));
                    ec.recalc_bytes();
                    evict_emo(&mut self.emo_cache);
                }
            }
            let mut base_emovec = blend_base_emo(&spk_emovec, &emo_emovec, same_ref, eff_alpha);
            let prompt_cond = prompt_cond_cached.unwrap();
            let (emo_seed, seg_seeds) = self.make_seg_seeds(params.sampling.seed, chunk_idx, seg_tokens.len());
            if let Some(ev) = emo_vector {
                base_emovec = self.blend_emo_vector(
                    &style,
                    ev,
                    params.emo_alpha,
                    params.use_random,
                    emo_seed,
                    &base_emovec,
                );
            }
            let res = self.resident.as_ref().unwrap();
            let conds = build_conds_latent(&res.gpt, &spk_lat, &base_emovec)?;

            for (i, toks) in seg_tokens.iter().enumerate() {
                let (gpt_seed, noise_seed) = seg_seeds[i];
                let t_g = Instant::now();
                let inputs = prepare_gpt_inputs(&res.gpt, &conds, toks, lang_id)?;
                let mut sc = params.sampling.clone();
                sc.seed = Some(gpt_seed);
                let raw_codes = res.gpt.generate(&res.nn, &inputs, &sc)?;
                if !raw_codes.contains(&self.model_cfg.stop_mel_token) {
                    stats.hit_cap = true;
                }
                let trimmed = truncate_codes(&raw_codes).to_vec();
                let gpt_lat = if res.gpt.is_v2() && !trimmed.is_empty() {
                    Some(res.gpt.forward_latent_v2(&res.nn, &conds, toks, &trimmed)?)
                } else {
                    None
                };
                stats.gpt_s += t_g.elapsed().as_secs_f32();
                stats.total_codes += trimmed.len();
                if params.verbose {
                    eprintln!(
                        "[gpt] seg {}/{}: raw={} trimmed={}",
                        i + 1,
                        seg_tokens.len(),
                        raw_codes.len(),
                        trimmed.len()
                    );
                }
                if trimmed.is_empty() {
                    continue;
                }

                let t_s = Instant::now();
                let (s_infer, s_infer_t) = build_s_infer(
                    &res.codec,
                    &res.s2mel,
                    &res.nn,
                    &trimmed,
                    gpt_lat.as_deref(),
                )?;
                let target_len =
                    ((s_infer_t as f64) * 1.72 * params.duration_factor).max(1.0) as usize;
                let cond = res
                    .s2mel
                    .cond_from_s_infer(&res.nn, &s_infer, s_infer_t, target_len)?;
                let total_t = ref_mel_frames + target_len;
                let mut mu = vec![0.0f32; total_t * 512];
                mu[..ref_mel_frames * 512].copy_from_slice(&prompt_cond);
                mu[ref_mel_frames * 512..].copy_from_slice(&cond);
                let noise = gaussian_noise(total_t * 80, noise_seed);
                let mel_tm = res.s2mel.solve_euler(
                    &res.nn,
                    &mu,
                    total_t,
                    ref_mel_frames,
                    &ref_mel_tm,
                    &style,
                    &noise,
                    params.diffusion_steps,
                    params.cfg_rate,
                )?;
                let vc_cm = tm_to_cm(&mel_tm[ref_mel_frames * 80..], target_len, 80);
                stats.s2mel_s += t_s.elapsed().as_secs_f32();

                let t_b = Instant::now();
                let wav = res.bigvgan.forward(&vc_cm, target_len)?;
                stats.bigvgan_s += t_b.elapsed().as_secs_f32();
                if save_stream_path.is_some() {
                    if !stream_save_buf.is_empty() && silence_len > 0 {
                        stream_save_buf.extend_from_slice(&silence_buf);
                    }
                    stream_save_buf.extend_from_slice(&wav);
                }
                on_chunk(&wav);
                if (i + 1 < seg_tokens.len() || stream_return) && silence_len > 0 {
                    on_chunk(&silence_buf);
                }
            }
        } else {
            // Staged low-VRAM / low-RAM mode.
            let (emo_seed, seg_seeds) = self.make_seg_seeds(params.sampling.seed, chunk_idx, seg_tokens.len());
            let t_g = Instant::now();
            let (spk_lat, spk_emovec, emo_emovec, seg_codes, seg_latents) = {
                let nn = self.target.open_nn();
                let gpt = GptModel::load(&nn, &self.paths.gpt)?;
                let spk_lat = match spk_lat_cached.take() {
                    Some(v) => v,
                    None => Arc::new(compute_spk_lat(&gpt, &nn, &style, &spk_w2v, spk_rows)?),
                };
                let spk_emovec = match spk_emo_cached.take() {
                    Some(v) => v,
                    None => Arc::new(gpt.get_emovec(&nn, &spk_w2v, spk_rows)?),
                };
                let emo_emovec = if same_ref {
                    Arc::clone(&spk_emovec)
                } else {
                    match emo_vec_cached.take() {
                        Some(v) => v,
                        None => Arc::new(gpt.get_emovec(&nn, &emo_w2v, emo_rows)?),
                    }
                };
                let mut emovec = blend_base_emo(&spk_emovec, &emo_emovec, same_ref, eff_alpha);
                if let Some(ev) = emo_vector {
                    emovec = self.blend_emo_vector(
                        &style,
                        ev,
                        params.emo_alpha,
                        params.use_random,
                        emo_seed,
                        &emovec,
                    );
                }
                let conds = build_conds_latent(&gpt, &spk_lat, &emovec)?;
                let mut codes_out = Vec::with_capacity(seg_tokens.len());
                let mut lat_out: Vec<Option<Vec<f32>>> = Vec::with_capacity(seg_tokens.len());
                for (i, toks) in seg_tokens.iter().enumerate() {
                    let inputs = prepare_gpt_inputs(&gpt, &conds, toks, lang_id)?;
                    let mut sc = params.sampling.clone();
                    sc.seed = Some(seg_seeds[i].0);
                    let raw = gpt.generate(&nn, &inputs, &sc)?;
                    if !raw.contains(&self.model_cfg.stop_mel_token) {
                        stats.hit_cap = true;
                    }
                    let trimmed = truncate_codes(&raw).to_vec();
                    let gpt_lat = if gpt.is_v2() && !trimmed.is_empty() {
                        Some(gpt.forward_latent_v2(&nn, &conds, toks, &trimmed)?)
                    } else {
                        None
                    };
                    stats.total_codes += trimmed.len();
                    codes_out.push(trimmed);
                    lat_out.push(gpt_lat);
                }
                (spk_lat, spk_emovec, emo_emovec, codes_out, lat_out)
            };
            if let Some(sc) = self.spk_cache.iter_mut().find(|c| c.key == spk_key) {
                sc.spk_lat = Some(spk_lat);
                sc.emovec = Some(spk_emovec);
                sc.recalc_bytes();
                evict_spk(&mut self.spk_cache);
            }
            if !same_ref {
                if let Some(ec) = self.emo_cache.iter_mut().find(|c| c.key == emo_key) {
                    ec.emovec = Some(emo_emovec);
                    ec.recalc_bytes();
                    evict_emo(&mut self.emo_cache);
                }
            }
            stats.gpt_s = t_g.elapsed().as_secs_f32();

            let t_s = Instant::now();
            let mut vc_targets: Vec<(Vec<f32>, usize)> = Vec::with_capacity(seg_codes.len());
            {
                let nn = self.target.open_nn();
                let codec = CodecModel::load(&nn, &self.paths)?;
                let s2mel = S2Mel::load(&nn, &self.paths.s2mel)?;
                let prompt_cond = match prompt_cond_cached {
                    Some(pc) => pc,
                    None => {
                        let t_pr = Instant::now();
                        let pc = Arc::new(compute_prompt_cond(
                            &s2mel,
                            &codec,
                            &nn,
                            &spk_w2v,
                            spk_rows,
                            ref_mel_frames,
                        )?);
                        stats.prompt_s += t_pr.elapsed().as_secs_f32();
                        if let Some(sc) = self.spk_cache.iter_mut().find(|c| c.key == spk_key) {
                            sc.prompt_cond = Some(Arc::clone(&pc));
                            sc.recalc_bytes();
                            evict_spk(&mut self.spk_cache);
                        }
                        pc
                    }
                };
                for (i, codes) in seg_codes.iter().enumerate() {
                    if codes.is_empty() {
                        continue;
                    }
                    let (s_infer, s_infer_t) = build_s_infer(
                        &codec,
                        &s2mel,
                        &nn,
                        codes,
                        seg_latents[i].as_deref(),
                    )?;
                    let target_len =
                        ((s_infer_t as f64) * 1.72 * params.duration_factor).max(1.0) as usize;
                    let cond = s2mel.cond_from_s_infer(&nn, &s_infer, s_infer_t, target_len)?;
                    let total_t = ref_mel_frames + target_len;
                    let mut mu = vec![0.0f32; total_t * 512];
                    mu[..ref_mel_frames * 512].copy_from_slice(&prompt_cond);
                    mu[ref_mel_frames * 512..].copy_from_slice(&cond);
                    let noise = gaussian_noise(total_t * 80, seg_seeds[i].1);
                    let mel_tm = s2mel.solve_euler(
                        &nn,
                        &mu,
                        total_t,
                        ref_mel_frames,
                        &ref_mel_tm,
                        &style,
                        &noise,
                        params.diffusion_steps,
                        params.cfg_rate,
                    )?;
                    vc_targets.push((tm_to_cm(&mel_tm[ref_mel_frames * 80..], target_len, 80), target_len));
                }
            }
            stats.s2mel_s = t_s.elapsed().as_secs_f32();

            let t_b = Instant::now();
            let bv = BigVganBackend::load(&self.target, &self.paths)?;
            for (i, (vc_cm, frames)) in vc_targets.iter().enumerate() {
                let wav = bv.forward(vc_cm, *frames)?;
                if save_stream_path.is_some() {
                    if !stream_save_buf.is_empty() && silence_len > 0 {
                        stream_save_buf.extend_from_slice(&silence_buf);
                    }
                    stream_save_buf.extend_from_slice(&wav);
                }
                on_chunk(&wav);
                if (i + 1 < vc_targets.len() || stream_return) && silence_len > 0 {
                    on_chunk(&silence_buf);
                }
            }
            stats.bigvgan_s = t_b.elapsed().as_secs_f32();
        }
        if let Some(ref out_path) = save_stream_path {
            audio::fade_out_tail(&mut stream_save_buf, self.audio_cfg.sample_rate, 20.0);
            audio::write_pcm16_wav(out_path, &stream_save_buf, self.audio_cfg.sample_rate)?;
        }
        stats.total_s = t_total.elapsed().as_secs_f32();
        Ok(stats)
    }

    pub fn remove_long_silence(codes: &[u32], silent_token: u32, max_consecutive: usize) -> Vec<u32> {
        remove_long_silence(codes, silent_token, max_consecutive)
    }
}

fn compute_spk_lat(
    gpt: &GptModel,
    nn: &Nn,
    style: &[f32],
    spk_w2v: &[f32],
    spk_rows: usize,
) -> Result<Vec<f32>> {
    if gpt.is_v2() {
        let (enc, h_out) = gpt.spk_conformer_forward(nn, spk_w2v, spk_rows)?;
        gpt.spk_perceiver_forward(nn, &enc, h_out)
    } else {
        gpt.spk_latent(nn, style)
    }
}

fn compute_prompt_cond(
    s2mel: &S2Mel,
    codec: &CodecModel,
    nn: &Nn,
    spk_w2v: &[f32],
    spk_rows: usize,
    ref_mel_frames: usize,
) -> Result<Vec<f32>> {
    match codec {
        CodecModel::V25(_) => s2mel.prompt_condition(nn, spk_w2v, spk_rows, ref_mel_frames),
        CodecModel::V2(cv2) => {
            let (_codes, s_ref) = cv2.quantize(nn, spk_w2v, spk_rows)?;
            s2mel.prompt_condition(nn, &s_ref, spk_rows, ref_mel_frames)
        }
    }
}

fn build_conds_latent(gpt: &GptModel, spk_lat: &[f32], emovec: &[f32]) -> Result<Vec<f32>> {
    if gpt.is_v2() {
        gpt.conds_latent_v2(spk_lat, emovec)
    } else {
        gpt.conds_latent(spk_lat, emovec)
    }
}

fn prepare_gpt_inputs(
    gpt: &GptModel,
    conds: &[f32],
    toks: &[u32],
    lang_id: u32,
) -> Result<crate::gpt::GptInputs> {
    if gpt.is_v2() {
        gpt.prepare_inputs_v2(conds, toks)
    } else {
        gpt.prepare_inputs(conds, toks, lang_id)
    }
}

fn build_s_infer(
    codec: &CodecModel,
    s2mel: &S2Mel,
    nn: &Nn,
    codes: &[u32],
    gpt_lat: Option<&[f32]>,
) -> Result<(Vec<f32>, usize)> {
    match codec {
        CodecModel::V25(c) => {
            let s_infer = c.decode(nn, codes)?;
            let t = s_infer.len() / 1024;
            Ok((s_infer, t))
        }
        CodecModel::V2(c) => {
            let lat = gpt_lat.context("IndexTTS-2.0 requires GPT continuous latent")?;
            let t = codes.len();
            let vq = c.vq2emb(nn, codes)?;
            let lat_proj = s2mel.project_gpt_latent(nn, lat, t)?;
            if vq.len() != lat_proj.len() {
                bail!("IndexTTS-2.0 s_infer mismatch: vq {} vs gpt_layer {}", vq.len(), lat_proj.len());
            }
            let s_infer: Vec<f32> = vq.iter().zip(&lat_proj).map(|(a, b)| a + b).collect();
            Ok((s_infer, t))
        }
    }
}

fn blend_base_emo(base: &[f32], emo: &[f32], same_ref: bool, alpha: f32) -> Vec<f32> {
    if same_ref {
        base.to_vec()
    } else {
        base.iter()
            .zip(emo)
            .map(|(b, e)| b + alpha * (e - b))
            .collect()
    }
}

fn load_matrix(path: &Path, emo_num: &[usize; 8], cols: usize) -> Result<Vec<f32>> {
    let w = Weights::open(path)?;
    let v = match &w {
        Weights::Pt(pt) => {
            let name = pt
                .names()
                .next()
                .with_context(|| format!("empty tensor archive {}", path.display()))?
                .to_string();
            w.get(&name)?
        }
        Weights::Safe(_) => bail!("expected .pt tensor archive at {}", path.display()),
    };
    let (r, c) = v.mat(&path.display().to_string())?;
    let expected: usize = emo_num.iter().sum();
    if r != expected || c != cols {
        bail!("{}: expected shape ({expected}, {cols}), got ({r}, {c})", path.display());
    }
    Ok(v.data.to_vec())
}

fn load_and_cut(path: &str, max_seconds: f32) -> Result<(Vec<f32>, u32)> {
    let (mut wav, sr) = audio::read_audio(path)?;
    let max_samples = (sr as f32 * max_seconds) as usize;
    if wav.len() > max_samples {
        wav.truncate(max_samples);
    }
    Ok((wav, sr))
}

fn cm_to_tm(x: &[f32], c: usize, t: usize) -> Vec<f32> {
    let mut o = vec![0.0f32; c * t];
    for cc in 0..c {
        for tt in 0..t {
            o[tt * c + cc] = x[cc * t + tt];
        }
    }
    o
}

fn tm_to_cm(x: &[f32], t: usize, c: usize) -> Vec<f32> {
    let mut o = vec![0.0f32; c * t];
    for tt in 0..t {
        for cc in 0..c {
            o[cc * t + tt] = x[tt * c + cc];
        }
    }
    o
}

fn l2_norm(x: &[f32]) -> f32 {
    x.iter().map(|v| v * v).sum::<f32>().sqrt()
}

fn splitmix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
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
    splitmix64(nanos ^ pid.rotate_left(21) ^ c.wrapping_mul(0x9e37_79b9_7f4a_7c15))
}

fn gaussian_noise(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut next_f = || -> f32 {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = splitmix64(state);
        ((z >> 40) as f32 + 0.5) / ((1u64 << 24) as f32)
    };
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let u1 = next_f().max(1e-7);
        let u2 = next_f();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f32::consts::PI * u2;
        out.push(r * theta.cos());
        if out.len() < len {
            out.push(r * theta.sin());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_spk(name: &str, bytes: usize) -> SpkCache {
        SpkCache {
            key: RefKey {
                path: PathBuf::from(name),
                len: 1,
                modified_ns: 1,
            },
            bytes,
            w2v_emb: Arc::new(Vec::new()),
            w2v_rows: 0,
            style: Arc::new(Vec::new()),
            ref_mel_tm: Arc::new(Vec::new()),
            ref_mel_frames: 0,
            prompt_cond: None,
            spk_lat: None,
            emovec: None,
        }
    }

    #[test]
    fn spk_lru_touch_and_evict_respect_budget() {
        let mut cache = vec![
            mk_spk("a", 80 * 1024 * 1024),
            mk_spk("b", 80 * 1024 * 1024),
        ];
        // Touching "a" makes it most-recent so "b" is evicted when "c" pushes total > 192 MiB.
        assert_eq!(touch_spk(&mut cache, &RefKey { path: PathBuf::from("a"), len: 1, modified_ns: 1 }), Some(1));
        cache.push(mk_spk("c", 80 * 1024 * 1024));
        evict_spk(&mut cache);
        let names: Vec<_> = cache.iter().map(|c| c.key.path.to_str().unwrap()).collect();
        assert_eq!(names, vec!["a", "c"]);
    }

    #[test]
    fn blend_base_emo_interpolates_linearly() {
        let b = [1.0f32, 2.0, 3.0];
        let e = [3.0f32, 6.0, 3.0];
        assert_eq!(blend_base_emo(&b, &e, true, 0.25), vec![1.0, 2.0, 3.0]);
        assert_eq!(blend_base_emo(&b, &e, false, 0.25), vec![1.5, 3.0, 3.0]);
    }
}
