//! Checkpoint discovery, hyper-parameters and audio configuration.

use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::path::{Path, PathBuf};

/// Audio front-end constants for the 22 kHz pipeline.
#[derive(Debug, Clone)]
pub struct AudioCfg {
    pub sample_rate: u32,
    pub prompt_sample_rate: u32,
    pub n_fft: usize,
    pub hop_length: usize,
    pub win_length: usize,
    pub n_mels: usize,
    pub fmin: f32,
    pub fmax: Option<f32>,
}

impl Default for AudioCfg {
    fn default() -> Self {
        Self {
            sample_rate: 22050,
            prompt_sample_rate: 16000,
            n_fft: 1024,
            hop_length: 256,
            win_length: 1024,
            n_mels: 80,
            fmin: 0.0,
            fmax: None,
        }
    }
}

/// The subset of BigVGAN's `config.json` the graph reads.
#[derive(Debug, Clone, Deserialize)]
pub struct BigVganCfg {
    pub upsample_rates: Vec<usize>,
    pub upsample_kernel_sizes: Vec<usize>,
    pub upsample_initial_channel: usize,
    pub resblock_kernel_sizes: Vec<usize>,
    pub resblock_dilation_sizes: Vec<Vec<usize>>,
    pub resblock: String,
    pub activation: String,
    #[serde(default)]
    pub snake_logscale: bool,
    #[serde(default = "default_true")]
    pub use_tanh_at_final: bool,
    #[serde(default = "default_true")]
    pub use_bias_at_final: bool,
    pub num_mels: usize,
    pub sampling_rate: u32,
}

fn default_true() -> bool {
    true
}

impl BigVganCfg {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("read BigVGAN config {}", path.display()))?;
        let cfg: BigVganCfg = serde_json::from_str(&text)
            .with_context(|| format!("parse BigVGAN config {}", path.display()))?;
        if cfg.activation != "snake" && cfg.activation != "snakebeta" {
            bail!("BigVGAN activation {:?} is not supported", cfg.activation);
        }
        if cfg.resblock != "1" && cfg.resblock != "2" {
            bail!("BigVGAN resblock {:?} is not supported", cfg.resblock);
        }
        Ok(cfg)
    }
}

/// Model checkpoint family detected from `config.yaml` and tokenizer files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelVersion {
    V2,
    V25,
}

/// Every checkpoint file the pipeline opens, resolved from one root.
#[derive(Debug, Clone)]
pub struct Paths {
    pub version: ModelVersion,
    pub gpt: PathBuf,
    pub s2mel: PathBuf,
    pub codec: PathBuf,
    pub bigvgan_weights: PathBuf,
    pub bigvgan_config: PathBuf,
    pub w2v_weights: PathBuf,
    pub w2v_config: PathBuf,
    pub campplus: PathBuf,
    pub tokenizer: PathBuf,
    pub w2v_stats: PathBuf,
    pub pinyin_vocab: PathBuf,
    pub emo_matrix: PathBuf,
    pub spk_matrix: PathBuf,
    pub qwen_dir: Option<PathBuf>,
    pub spm_bpe: Option<PathBuf>,
    pub semantic_codec_v2: Option<PathBuf>,
}

fn walk(root: &Path, depth: usize, out: &mut Vec<PathBuf>) -> Result<()> {
    if depth == 0 {
        return Ok(());
    }
    let entries = match std::fs::read_dir(root) {
        Ok(e) => e,
        Err(_) => return Ok(()),
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            walk(&path, depth - 1, out)?;
        } else {
            out.push(path);
        }
    }
    Ok(())
}

fn pick(files: &[PathBuf], name: &str, what: &str) -> Result<PathBuf> {
    let mut hits: Vec<&PathBuf> = files
        .iter()
        .filter(|p| p.file_name().map(|f| f == name).unwrap_or(false))
        .collect();
    hits.sort_by_key(|p| p.components().count());
    hits.first()
        .map(|p| (*p).clone())
        .with_context(|| format!("no {name} under the model root ({what}); pass --model_dir"))
}

/// High-level checkpoint hyperparameters parsed from `config.yaml` (with IndexTTS-2.5 defaults).
#[derive(Debug, Clone)]
pub struct ModelCfg {
    pub version: ModelVersion,
    pub emo_num: [usize; 8],
    pub max_mel_tokens: usize,
    pub max_text_tokens: usize,
    pub number_text_tokens: usize,
    pub start_mel_token: u32,
    pub stop_mel_token: u32,
    pub start_text_token: u32,
    pub stop_text_token: u32,
}

impl Default for ModelCfg {
    fn default() -> Self {
        Self {
            version: ModelVersion::V25,
            emo_num: [3, 17, 2, 8, 4, 5, 10, 24],
            max_mel_tokens: 1815,
            max_text_tokens: 600,
            number_text_tokens: 60509,
            start_mel_token: 8192,
            stop_mel_token: 8193,
            start_text_token: 0,
            stop_text_token: 1,
        }
    }
}

impl ModelCfg {
    pub fn load(path: &Path) -> Self {
        let mut cfg = Self::default();
        let Ok(text) = std::fs::read_to_string(path) else {
            return cfg;
        };
        for raw in text.lines() {
            let line = raw.split('#').next().unwrap_or("").trim();
            if let Some((k, v)) = line.split_once(':') {
                let val = v.trim();
                match k.trim() {
                    "version" => {
                        if val.starts_with("2.0") || val == "2" {
                            cfg.version = ModelVersion::V2;
                        } else if val.starts_with("2.5") {
                            cfg.version = ModelVersion::V25;
                        }
                    }
                    "number_text_tokens" => {
                        if let Ok(n) = val.parse() {
                            cfg.number_text_tokens = n;
                        }
                    }
                    "max_mel_tokens" => {
                        if let Ok(n) = val.parse() {
                            cfg.max_mel_tokens = n;
                        }
                    }
                    "max_text_tokens" => {
                        if let Ok(n) = val.parse() {
                            cfg.max_text_tokens = n;
                        }
                    }
                    "start_mel_token" => {
                        if let Ok(n) = val.parse() {
                            cfg.start_mel_token = n;
                        }
                    }
                    "stop_mel_token" => {
                        if let Ok(n) = val.parse() {
                            cfg.stop_mel_token = n;
                        }
                    }
                    "start_text_token" => {
                        if let Ok(n) = val.parse() {
                            cfg.start_text_token = n;
                        }
                    }
                    "stop_text_token" => {
                        if let Ok(n) = val.parse() {
                            cfg.stop_text_token = n;
                        }
                    }
                    "emo_num" => {
                        let inner = val.trim_start_matches('[').trim_end_matches(']');
                        let nums: Vec<usize> = inner
                            .split(',')
                            .filter_map(|s| s.trim().parse().ok())
                            .collect();
                        if nums.len() == 8 {
                            cfg.emo_num.copy_from_slice(&nums);
                        }
                    }
                    _ => {}
                }
            }
        }
        cfg
    }
}

impl Paths {
    pub fn model_cfg(&self) -> ModelCfg {
        ModelCfg::load(&self.gpt.with_file_name("config.yaml"))
    }

    pub fn discover(root: Option<&Path>) -> Result<Self> {
        match root {
            Some(p) => Self::discover_all(&[p.to_path_buf()]),
            None => Self::discover_all(&default_roots()),
        }
    }

    pub fn discover_all(roots: &[PathBuf]) -> Result<Self> {
        if roots.is_empty() {
            bail!("no model root given (pass --model_dir or set INDEX_TTS_MODEL_DIR)");
        }
        for root in roots {
            if !root.is_dir() {
                bail!("model root {} is not a directory", root.display());
            }
        }
        let mut files = Vec::new();
        for root in roots {
            walk(root, 6, &mut files)?;
        }
        let bigvgan_weights = pick(&files, "bigvgan_generator.pt", "BigVGAN")?;
        let bigvgan_config = bigvgan_weights.with_file_name("config.json");
        let w2v_weights = files
            .iter()
            .find(|p| p.file_name().map(|f| f == "model.safetensors").unwrap_or(false)
                && p.to_string_lossy().contains("w2v-bert"))
            .cloned()
            .with_context(|| "no w2v-bert model.safetensors under the model root")?;
        let w2v_config = w2v_weights.with_file_name("config.json");
        let qwen_dir = files
            .iter()
            .find(|p| p.file_name().map(|f| f == "tokenizer.json").unwrap_or(false)
                && p.to_string_lossy().contains("qwen"))
            .and_then(|p| p.parent().map(Path::to_path_buf));
        let gpt = pick(&files, "gpt.pth", "GPT")?;
        let s2mel = pick(&files, "s2mel.pth", "s2mel")?;
        let cfg_yaml = gpt.with_file_name("config.yaml");
        let cfg_version = ModelCfg::load(&cfg_yaml).version;
        let tiktoken_opt = files
            .iter()
            .find(|p| p.file_name().map(|f| f == "multilingual_zh_ja_yue_char_del.tiktoken").unwrap_or(false))
            .cloned();
        let bpe_opt = files
            .iter()
            .find(|p| p.file_name().map(|f| f == "bpe.model").unwrap_or(false))
            .cloned();
        let version = if bpe_opt.is_some() && (tiktoken_opt.is_none() || cfg_version == ModelVersion::V2) {
            ModelVersion::V2
        } else if tiktoken_opt.is_some() {
            ModelVersion::V25
        } else {
            cfg_version
        };

        let (codec, tokenizer, pinyin_vocab, spm_bpe, semantic_codec_v2) = match version {
            ModelVersion::V2 => {
                let sc_v2 = files
                    .iter()
                    .find(|p| {
                        let fname = p.file_name().and_then(|f| f.to_str()).unwrap_or("");
                        fname == "semantic_codec_model.safetensors"
                            || (fname == "model.safetensors" && p.to_string_lossy().contains("semantic_codec"))
                    })
                    .cloned()
                    .with_context(|| {
                        "IndexTTS-2.0 requires semantic_codec_model.safetensors (MaskGCT RepCodec) under the model root"
                    })?;
                let bpe = bpe_opt.with_context(|| "IndexTTS-2.0 requires bpe.model under the model root")?;
                let pinyin = files
                    .iter()
                    .find(|p| p.file_name().map(|f| f == "pinyin.vocab").unwrap_or(false))
                    .cloned()
                    .unwrap_or_else(|| gpt.with_file_name("pinyin.vocab"));
                (sc_v2.clone(), bpe.clone(), pinyin, Some(bpe), Some(sc_v2))
            }
            ModelVersion::V25 => {
                let codec = pick(&files, "codec.pth", "semantic codec")?;
                let tok = tiktoken_opt
                    .with_context(|| "no multilingual_zh_ja_yue_char_del.tiktoken under the model root (tokenizer); pass --model_dir")?;
                let pinyin = pick(&files, "pinyin.vocab", "pinyin vocab")?;
                (codec, tok, pinyin, None, None)
            }
        };

        Ok(Self {
            version,
            gpt,
            s2mel,
            codec,
            bigvgan_weights,
            bigvgan_config,
            w2v_weights,
            w2v_config,
            campplus: pick(&files, "campplus_cn_common.bin", "CAMPPlus")?,
            tokenizer,
            w2v_stats: pick(&files, "wav2vec2bert_stats.pt", "Wav2Vec2-BERT stats")?,
            pinyin_vocab,
            emo_matrix: pick(&files, "feat2.pt", "emo matrix")?,
            spk_matrix: pick(&files, "feat1.pt", "spk matrix")?,
            qwen_dir,
            spm_bpe,
            semantic_codec_v2,
        })
    }

    pub fn bigvgan_cfg(&self) -> Result<BigVganCfg> {
        BigVganCfg::load(&self.bigvgan_config)
    }
}

pub fn roots_from_env() -> Vec<PathBuf> {
    default_roots()
}

fn default_roots() -> Vec<PathBuf> {
    if let Some(value) = std::env::var_os("INDEX_TTS_MODEL_DIR") {
        let roots: Vec<PathBuf> = std::env::split_paths(&value)
            .filter(|p| !p.as_os_str().is_empty())
            .collect();
        if !roots.is_empty() {
            return roots;
        }
    }
    for rel in ["checkpoints", "checkpoints_25", "checkpoints_2"] {
        let p = PathBuf::from(rel);
        if p.is_dir() {
            return vec![p];
        }
    }
    Vec::new()
}
