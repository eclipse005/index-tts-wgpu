//! CLI entry for IndexTTS-2.5 Rust/wgpu.

use anyhow::{bail, Result};
use clap::{Parser, Subcommand};
use serde::Serialize;
use std::path::PathBuf;
use std::time::Instant;

use index_tts_wgpu::audio;
use index_tts_wgpu::config::Paths;
use index_tts_wgpu::engine::{EngineOptions, IndexTtsEngine, InferParams};
use index_tts_wgpu::gpt::GptSampling;
use index_tts_wgpu::tiktoken::{lang_to_token, Tiktoken, LANGUAGES};
use index_tts_wgpu::tn::TextNormalizer;

#[derive(Parser)]
#[command(
    name = "index-tts",
    version,
    about = "IndexTTS-2.5 inference in Rust + wgpu (WAV/MP3/FLAC/OGG/M4A/AAC, pure-Rust multilingual TN)"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// List all wgpu adapters and capabilities, marking the selected adapter.
    Devices {
        /// Optional device selector (auto, discrete, integrated, cpu, vulkan:N, metal:N, gl:N, #N, N, or substring).
        #[arg(long)]
        device: Option<String>,
    },
    /// Preview pure-Rust multilingual text normalization (zero model/GPU load).
    Normalize {
        /// Input text to normalize.
        #[arg(long)]
        text: String,
        /// Language code (e.g. ZH, EN, JA, ES, FR, DE, PT, CS, IT, RU, AR, YUE, zh-CN, en-US).
        #[arg(long, default_value = "ZH")]
        lang: String,
        /// Optional checkpoint directory (used to auto-discover glossary.yaml, MeCab dict, and tokenizer).
        #[arg(long, alias = "model_dir")]
        model_dir: Option<PathBuf>,
        /// Optional glossary YAML path.
        #[arg(long)]
        glossary: Option<String>,
        /// Disable text normalization (only Unicode cleanup, casing, and annotation handling).
        #[arg(long)]
        no_tn: bool,
        /// Maximum text tokens per segment when displaying token segmentation.
        #[arg(long, alias = "max_text_tokens_per_segment", default_value_t = 120)]
        max_text_tokens_per_segment: usize,
        /// Print machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Synthesize speech from text and a reference speaker audio file.
    Tts {
        /// Text to synthesize.
        #[arg(long)]
        text: String,
        /// Reference speaker audio path (WAV, MP3, FLAC, OGG/Vorbis, M4A/MP4/AAC/ALAC, AIFF, MKV).
        #[arg(long, alias = "spk_audio", alias = "voice")]
        spk_audio: String,
        /// Output WAV path (22050 Hz, 16-bit PCM).
        #[arg(short, long, default_value = "output.wav")]
        out: String,
        /// Language code (any of the 106 IndexTTS codes, e.g. ZH, EN, JA, ES, FR, DE, PT, CS, IT, RU, AR, YUE).
        #[arg(long, default_value = "ZH")]
        lang: String,
        /// Checkpoint directory (defaults to INDEX_TTS_MODEL_DIR or ./checkpoints).
        #[arg(long, alias = "model_dir")]
        model_dir: Option<PathBuf>,
        /// Compute adapter selector (auto, discrete, integrated, cpu, vulkan:N, metal:N, gl:N, #N, N, or substring).
        #[arg(long)]
        device: Option<String>,
        /// Optional emotion reference audio path (WAV, MP3, FLAC, OGG/Vorbis, M4A/MP4/AAC/ALAC, AIFF, MKV).
        #[arg(long, alias = "emo_audio")]
        emo_audio: Option<String>,
        /// Emotion blend weight (0.0..=1.0).
        #[arg(long, alias = "emo_alpha", default_value_t = 1.0)]
        emo_alpha: f32,
        /// Optional 8-element comma-separated emotion vector (happy,angry,sad,afraid,disgusted,melancholic,surprised,calm).
        #[arg(long, alias = "emo_vector")]
        emo_vector: Option<String>,
        /// Pick random emotion matrix entries instead of cosine-similarity match.
        #[arg(long, alias = "use_random")]
        use_random: bool,
        /// Infer emotion vector from text using QwenEmotion.
        #[arg(long, alias = "use_emo_text")]
        use_emo_text: bool,
        /// Text prompt for QwenEmotion (used when --use-emo-text is set; defaults to --text).
        #[arg(long, alias = "emo_text")]
        emo_text: Option<String>,
        /// Maximum generated tokens for QwenEmotion when --use-emo-text is set.
        #[arg(long, alias = "qwen_max_new_tokens", default_value_t = 256)]
        qwen_max_new_tokens: usize,
        /// Duration scaling factor (> 0.0).
        #[arg(long, alias = "duration_factor", default_value_t = 1.0)]
        duration_factor: f64,
        /// Maximum text tokens per synthesized segment.
        #[arg(long, alias = "max_text_tokens_per_segment", default_value_t = 120)]
        max_text_tokens_per_segment: usize,
        /// Silence inserted between segments in milliseconds.
        #[arg(long, alias = "interval_silence", default_value_t = 200)]
        interval_silence: u32,
        /// Disable text normalization.
        #[arg(long)]
        no_tn: bool,
        /// Optional glossary YAML path.
        #[arg(long)]
        glossary: Option<String>,
        /// Disable sampling and use greedy single-beam decoding.
        #[arg(long)]
        greedy: bool,
        /// Sampling temperature (>= 0.0).
        #[arg(long, default_value_t = 0.8)]
        temperature: f32,
        /// Top-p nucleus sampling threshold (0.0..=1.0].
        #[arg(long, alias = "top_p", default_value_t = 0.8)]
        top_p: f32,
        /// Top-k sampling limit.
        #[arg(long, alias = "top_k", default_value_t = 30)]
        top_k: usize,
        /// Number of beams for beam-sample decoding (>= 1).
        #[arg(long, alias = "num_beams", default_value_t = 3)]
        num_beams: usize,
        /// Repetition penalty (> 0.0).
        #[arg(long, alias = "repetition_penalty", default_value_t = 10.0)]
        repetition_penalty: f32,
        /// Beam search length penalty.
        #[arg(long, alias = "length_penalty", default_value_t = 0.0)]
        length_penalty: f32,
        /// Enable typical sampling warper.
        #[arg(long, alias = "typical_sampling")]
        typical_sampling: bool,
        /// Typical sampling mass threshold (0.0..=1.0].
        #[arg(long, alias = "typical_mass", default_value_t = 0.9)]
        typical_mass: f32,
        /// Maximum generated mel tokens per segment (>= 1).
        #[arg(long, alias = "max_mel_tokens", default_value_t = 1500)]
        max_mel_tokens: usize,
        /// Random seed for sampling and diffusion noise.
        #[arg(long)]
        seed: Option<u64>,
        /// Number of CFM Euler diffusion steps (>= 1).
        #[arg(long, alias = "diffusion_steps", default_value_t = 25)]
        diffusion_steps: usize,
        /// CFM classifier-free guidance rate (>= 0.0).
        #[arg(long, alias = "cfg_rate", default_value_t = 0.7)]
        cfg_rate: f32,
        /// Enable automatic >40-char punctuation chunking.
        #[arg(long, alias = "low_vram")]
        low_vram: bool,
        /// Keep models resident in memory/VRAM during the command (default staged low-VRAM/RAM loading).
        #[arg(long)]
        resident: bool,
        /// Use streaming synthesis (`infer_stream`), logging TTFB and chunk progress before writing `--out`.
        #[arg(long)]
        stream: bool,
        /// Emit an early first chunk once this many GPT tokens are generated (requires `--stream`).
        #[arg(long, alias = "quick_streaming_tokens", default_value_t = 0)]
        quick_streaming_tokens: usize,
        /// Suppress non-error progress output on stderr.
        #[arg(short, long)]
        quiet: bool,
        /// Print structured JSON summary to stdout.
        #[arg(long)]
        json: bool,
    },
    /// Benchmark resident Engine load time, prompt caching, and warm RTF across cases.
    Bench {
        /// Reference speaker audio path (WAV, MP3, FLAC, OGG/Vorbis, M4A/MP4/AAC/ALAC, AIFF, MKV).
        #[arg(long, alias = "spk_audio", alias = "voice")]
        spk_audio: String,
        /// Checkpoint directory (defaults to INDEX_TTS_MODEL_DIR or ./checkpoints).
        #[arg(long, alias = "model_dir")]
        model_dir: Option<PathBuf>,
        /// Compute adapter selector.
        #[arg(long)]
        device: Option<String>,
        /// Load QwenEmotion as well.
        #[arg(long, alias = "use_qwen_emo")]
        use_qwen_emo: bool,
        /// Number of beams for beam-sample cases.
        #[arg(long, alias = "num_beams", default_value_t = 3)]
        num_beams: usize,
        /// Random seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
}

#[derive(Serialize)]
struct TtsJsonReport {
    output: String,
    lang: String,
    sample_rate: u32,
    audio_s: f32,
    total_s: f32,
    rtf: f32,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    ttfb_s: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    chunks: Option<usize>,
    prompt_s: f32,
    qwen_emo_s: f32,
    gpt_s: f32,
    s2mel_s: f32,
    bigvgan_s: f32,
    segments: usize,
    total_codes: usize,
    hit_cap: bool,
}

#[derive(Serialize)]
struct NormalizeJsonReport {
    lang: String,
    lang_id: u32,
    ja_mecab_dict: bool,
    prepared: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    segments: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    token_counts: Option<Vec<usize>>,
}

fn parse_emo_vector(s: &str) -> Result<[f32; 8]> {
    let vals: Vec<f32> = s
        .split(',')
        .map(|p| p.trim().parse::<f32>())
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if vals.len() != 8 {
        bail!("--emo-vector expects 8 comma-separated floats, got {}", vals.len());
    }
    if vals.iter().any(|v| !v.is_finite()) {
        bail!("--emo-vector values must all be finite");
    }
    Ok(vals.try_into().unwrap())
}

fn resolve_cli_lang(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    let lower = trimmed.to_ascii_lowercase();
    if let Some(&exact) = LANGUAGES.iter().find(|&&l| l == lower) {
        return Ok(exact.to_string());
    }
    let mapped = match lower.as_str() {
        "zh-cn" | "zh-tw" | "zh-hans" | "zh-hant" | "cmn" => Some("zh"),
        "zhen" => Some("zh/en"),
        "en-us" | "en-gb" | "en-au" => Some("en"),
        _ => lower.split_once('-').map(|(base, _)| base).filter(|b| LANGUAGES.contains(b)),
    };
    if let Some(code) = mapped {
        return Ok(code.to_string());
    }
    bail!(
        "unsupported --lang {raw:?}; expected one of the {} IndexTTS language codes (e.g. zh, en, ja, es, fr, de, pt, cs, it, ru, ar, yue, zh/en, en/zh)",
        LANGUAGES.len()
    )
}

#[allow(clippy::too_many_arguments)]
fn validate_tts_params(
    emo_alpha: f32,
    duration_factor: f64,
    temperature: f32,
    top_p: f32,
    repetition_penalty: f32,
    typical_mass: f32,
    cfg_rate: f32,
    num_beams: usize,
    diffusion_steps: usize,
    max_mel_tokens: usize,
    max_text_tokens_per_segment: usize,
    qwen_max_new_tokens: usize,
    stream: bool,
    quick_streaming_tokens: usize,
) -> Result<()> {
    if !emo_alpha.is_finite() || !(0.0..=1.0).contains(&emo_alpha) {
        bail!("--emo-alpha must be finite in 0.0..=1.0, got {emo_alpha}");
    }
    if !duration_factor.is_finite() || duration_factor <= 0.0 {
        bail!("--duration-factor must be finite and > 0.0, got {duration_factor}");
    }
    if !temperature.is_finite() || temperature < 0.0 {
        bail!("--temperature must be finite and >= 0.0, got {temperature}");
    }
    if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
        bail!("--top-p must be finite in (0.0, 1.0], got {top_p}");
    }
    if !repetition_penalty.is_finite() || repetition_penalty <= 0.0 {
        bail!("--repetition-penalty must be finite and > 0.0, got {repetition_penalty}");
    }
    if !typical_mass.is_finite() || typical_mass <= 0.0 || typical_mass > 1.0 {
        bail!("--typical-mass must be finite in (0.0, 1.0], got {typical_mass}");
    }
    if !cfg_rate.is_finite() || cfg_rate < 0.0 {
        bail!("--cfg-rate must be finite and >= 0.0, got {cfg_rate}");
    }
    if num_beams == 0 {
        bail!("--num-beams must be >= 1");
    }
    if diffusion_steps == 0 {
        bail!("--diffusion-steps must be >= 1");
    }
    if max_mel_tokens == 0 {
        bail!("--max-mel-tokens must be >= 1");
    }
    if max_text_tokens_per_segment == 0 {
        bail!("--max-text-tokens-per-segment must be >= 1");
    }
    if qwen_max_new_tokens == 0 {
        bail!("--qwen-max-new-tokens must be >= 1");
    }
    if quick_streaming_tokens > 0 && !stream {
        bail!("--quick-streaming-tokens requires --stream");
    }
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Devices { device } => {
            use index_tts_wgpu::gpu::device::{enumerate_adapters, is_auto_spec, is_cpu_spec, open_device};
            let spec = device.as_deref();
            let cpu_threads = rayon::current_num_threads();
            let (_instance, adapters) = enumerate_adapters();
            let (selected_gpu, selected_cpu, auto_fallback) = if is_cpu_spec(spec) {
                (None, true, false)
            } else if is_auto_spec(spec) {
                match open_device(Some("auto")) {
                    Ok(dev) => (Some(dev), false, false),
                    Err(err) => {
                        eprintln!("[device] no usable hardware GPU ({err:#}); auto falls back to pure-Rust CPU backend");
                        (None, true, true)
                    }
                }
            } else {
                (Some(open_device(spec)?), false, false)
            };
            for (i, a) in adapters.iter().enumerate() {
                let info = a.get_info();
                let feats = a.features();
                let mark = if selected_gpu.as_ref().is_some_and(|s| s.report.index == i) { "*" } else { " " };
                let f16 = feats.contains(wgpu::Features::SHADER_F16);
                let sg = feats.contains(wgpu::Features::SUBGROUP);
                let arr = feats.contains(
                    wgpu::Features::BUFFER_BINDING_ARRAY
                        | wgpu::Features::STORAGE_RESOURCE_BINDING_ARRAY
                        | wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
                );
                let max_buf_gb = a.limits().max_buffer_size as f64 / (1024.0 * 1024.0 * 1024.0);
                println!(
                    "{mark} #{i} {} ({:?}, {:?}) vendor 0x{:04x} device 0x{:04x} [f16={f16} subgroups={sg} bind_arr={arr} max_buf={max_buf_gb:.2}GB]",
                    info.name, info.backend, info.device_type, info.vendor, info.device
                );
            }
            let cpu_mark = if selected_cpu { "*" } else { " " };
            println!("{cpu_mark} cpu (pure-Rust rayon, {cpu_threads} threads)");
            if let Some(sel) = selected_gpu {
                println!("selected: {}", sel.report.summary());
            } else if auto_fallback {
                println!("selected: cpu (pure-Rust, {cpu_threads} threads) [auto fallback]");
            } else {
                println!("selected: cpu (pure-Rust, {cpu_threads} threads)");
            }
        }
        Command::Normalize {
            text,
            lang,
            model_dir,
            glossary,
            no_tn,
            max_text_tokens_per_segment,
            json,
        } => {
            let lang_norm = resolve_cli_lang(&lang)?;
            if max_text_tokens_per_segment == 0 {
                bail!("--max-text-tokens-per-segment must be >= 1");
            }
            let discovered_dir = model_dir
                .clone()
                .or_else(|| std::env::var_os("INDEX_TTS_MODEL_DIR").map(PathBuf::from));
            let mut tn = TextNormalizer::load_with_model_dir(discovered_dir.as_deref())?;
            if let Some(ref g) = glossary {
                tn.load_glossary_yaml(std::path::Path::new(g))?;
            } else if let Some(ref dir) = discovered_dir {
                let default_g = dir.join("glossary.yaml");
                if default_g.is_file() {
                    tn.load_glossary_yaml(&default_g)?;
                }
            }
            let prepared = tn.prepare_text(&text, &lang_norm, !no_tn);
            let mut segments = None;
            let mut token_counts = None;
            if let Ok(paths) = Paths::discover(model_dir.as_deref()) {
                match paths.version {
                    index_tts_wgpu::config::ModelVersion::V25 => {
                        if let Ok(tok) = Tiktoken::load(&paths.tokenizer) {
                            let prefix = format!("<|{lang_norm}|> ");
                            if let Ok(segs) = tn.split_text_by_tokens(&tok, &prepared, max_text_tokens_per_segment, &prefix) {
                                let counts: Vec<usize> = segs
                                    .iter()
                                    .filter_map(|s| tok.encode(&format!("{prefix}{s}")).ok().map(|v| v.len()))
                                    .collect();
                                segments = Some(segs);
                                token_counts = Some(counts);
                            }
                        }
                    }
                    index_tts_wgpu::config::ModelVersion::V2 => {
                        if let Ok(spm) = index_tts_wgpu::spm::SpmTokenizer::load(&paths.tokenizer) {
                            let toks = spm.tokenize(&prepared);
                            let segs = spm.split_segments(&toks, max_text_tokens_per_segment, 0);
                            let counts: Vec<usize> = segs.iter().map(|s| s.len()).collect();
                            segments = Some(segs.into_iter().map(|s| s.join("")).collect());
                            token_counts = Some(counts);
                        }
                    }
                }
            }
            if json {
                let rep = NormalizeJsonReport {
                    lang: lang_norm.clone(),
                    lang_id: lang_to_token(&lang_norm),
                    ja_mecab_dict: tn.has_ja_mecab_dict(),
                    prepared,
                    segments,
                    token_counts,
                };
                println!("{}", serde_json::to_string_pretty(&rep)?);
            } else {
                println!("{prepared}");
                if let (Some(segs), Some(counts)) = (segments, token_counts) {
                    eprintln!(
                        "[norm] lang={lang_norm} (id={}) mecab={} segments={} tokens={counts:?}",
                        lang_to_token(&lang_norm),
                        tn.has_ja_mecab_dict(),
                        segs.len(),
                    );
                }
            }
        }
        Command::Tts {
            text,
            spk_audio,
            out,
            lang,
            model_dir,
            device,
            emo_audio,
            emo_alpha,
            emo_vector,
            use_random,
            use_emo_text,
            emo_text,
            qwen_max_new_tokens,
            duration_factor,
            max_text_tokens_per_segment,
            interval_silence,
            no_tn,
            glossary,
            greedy,
            temperature,
            top_p,
            top_k,
            num_beams,
            repetition_penalty,
            length_penalty,
            typical_sampling,
            typical_mass,
            max_mel_tokens,
            seed,
            diffusion_steps,
            cfg_rate,
            low_vram,
            resident,
            stream,
            quick_streaming_tokens,
            quiet,
            json,
        } => {
            let lang_norm = resolve_cli_lang(&lang)?;
            let eff_beams = if greedy { 1 } else { num_beams };
            validate_tts_params(
                emo_alpha,
                duration_factor,
                temperature,
                top_p,
                repetition_penalty,
                typical_mass,
                cfg_rate,
                eff_beams,
                diffusion_steps,
                max_mel_tokens,
                max_text_tokens_per_segment,
                qwen_max_new_tokens,
                stream,
                quick_streaming_tokens,
            )?;
            let paths = Paths::discover(model_dir.as_deref())?;
            let opts = EngineOptions {
                device,
                resident,
                use_qwen_emo: use_emo_text,
                low_vram,
                glossary_path: glossary,
                qwen_max_new_tokens,
                ..Default::default()
            };
            let mut engine = IndexTtsEngine::new(paths, opts)?;
            let params = InferParams {
                text,
                lang: lang_norm.clone(),
                spk_audio_prompt: spk_audio,
                output_path: if stream { None } else { Some(out.clone()) },
                emo_audio_prompt: emo_audio,
                emo_alpha,
                emo_vector: emo_vector.as_deref().map(parse_emo_vector).transpose()?,
                use_emo_text,
                emo_text,
                use_random,
                interval_silence_ms: interval_silence,
                verbose: !quiet,
                max_text_tokens_per_segment,
                quick_streaming_tokens: if stream { quick_streaming_tokens } else { 0 },
                duration_factor,
                text_normalization: !no_tn,
                diffusion_steps,
                cfg_rate,
                sampling: GptSampling {
                    do_sample: !greedy,
                    top_p,
                    top_k,
                    temperature,
                    num_beams: eff_beams,
                    repetition_penalty,
                    length_penalty,
                    max_mel_tokens,
                    typical_sampling,
                    typical_mass,
                    seed,
                },
            };

            let (s, sr, ttfb_s, chunks) = if stream {
                let t0 = Instant::now();
                let mut ttfb: Option<f32> = None;
                let mut chunk_count = 0usize;
                let mut pcm: Vec<f32> = Vec::new();
                let stats = engine.infer_stream(&params, |chunk| {
                    if chunk.is_empty() {
                        return;
                    }
                    chunk_count += 1;
                    if ttfb.is_none() {
                        let elapsed = t0.elapsed().as_secs_f32();
                        ttfb = Some(elapsed);
                        if !quiet {
                            eprintln!(
                                "[stream] chunk #{chunk_count} ({} samples) ttfb={elapsed:.2}s",
                                chunk.len(),
                            );
                        }
                    } else if !quiet {
                        eprintln!("[stream] chunk #{chunk_count} ({} samples)", chunk.len());
                    }
                    pcm.extend_from_slice(chunk);
                })?;
                let sr = 22050u32;
                audio::write_pcm16_wav(&out, &pcm, sr)?;
                (stats, sr, ttfb, Some(chunk_count))
            } else {
                let res = engine.infer(&params)?;
                (res.stats, res.sample_rate, None, None)
            };

            let rtf = if s.audio_s > 0.0 { s.total_s / s.audio_s } else { 0.0 };
            if !quiet {
                let extra = match (ttfb_s, chunks) {
                    (Some(t), Some(c)) => format!(" ttfb={t:.2}s chunks={c}"),
                    _ => String::new(),
                };
                eprintln!(
                    "[done] {out}: {:.2}s audio, total={:.2}s (prompt={:.2}s qwen={:.2}s gpt={:.2}s s2mel={:.2}s bigvgan={:.2}s), RTF={rtf:.3}{extra}",
                    s.audio_s, s.total_s, s.prompt_s, s.qwen_emo_s, s.gpt_s, s.s2mel_s, s.bigvgan_s
                );
            }
            if json {
                let rep = TtsJsonReport {
                    output: out,
                    lang: lang_norm,
                    sample_rate: sr,
                    audio_s: s.audio_s,
                    total_s: s.total_s,
                    rtf,
                    stream,
                    ttfb_s,
                    chunks,
                    prompt_s: s.prompt_s,
                    qwen_emo_s: s.qwen_emo_s,
                    gpt_s: s.gpt_s,
                    s2mel_s: s.s2mel_s,
                    bigvgan_s: s.bigvgan_s,
                    segments: s.segments,
                    total_codes: s.total_codes,
                    hit_cap: s.hit_cap,
                };
                println!("{}", serde_json::to_string_pretty(&rep)?);
            }
        }
        Command::Bench {
            spk_audio,
            model_dir,
            device,
            use_qwen_emo,
            num_beams,
            seed,
        } => {
            let paths = Paths::discover(model_dir.as_deref())?;
            let t_load = Instant::now();
            let mut engine = IndexTtsEngine::new(
                paths,
                EngineOptions {
                    device,
                    resident: true,
                    use_qwen_emo,
                    low_vram: true,
                    glossary_path: None,
                    ..Default::default()
                },
            )?;
            println!("resident load: {:.2}s", t_load.elapsed().as_secs_f32());

            let cases: Vec<(&str, &str, &str, bool, usize)> = vec![
                ("zh_greedy", "ZH", "大家好，这是一段测试语音。", false, 1),
                ("zh_short", "ZH", "大家好，这是一段测试语音。", true, num_beams),
                ("en_short", "EN", "Hello world, it is twelve point five dollars in 2026.", true, num_beams),
                ("zh_warm", "ZH", "今天天气不错，欢迎体验语音合成引擎。", true, num_beams),
                (
                    "long_chunked",
                    "ZH",
                    "第一句话用于测试长文本自动切分和缓存复用。第二句话介绍通用跨平台图形计算架构，支持不同厂商的独立显卡与集成显卡。第三句话确认音色一致性、语速自然度和整体推理效率达到预期。",
                    true,
                    num_beams,
                ),
            ];
            for (name, lang, text, do_sample, beams) in cases {
                let p = InferParams {
                    text: text.to_string(),
                    lang: lang.to_string(),
                    spk_audio_prompt: spk_audio.clone(),
                    output_path: None,
                    sampling: GptSampling {
                        do_sample,
                        num_beams: beams,
                        seed: Some(seed),
                        ..Default::default()
                    },
                    ..Default::default()
                };
                let res = engine.infer(&p)?;
                let s = res.stats;
                let rtf = if s.audio_s > 0.0 { s.total_s / s.audio_s } else { 0.0 };
                let tok_s = if s.gpt_s > 0.0 { s.total_codes as f32 / s.gpt_s } else { 0.0 };
                println!(
                    "{name:12} audio={:.2}s total={:.2}s RTF={rtf:.3} | prompt={:.2}s(hit={}) gpt={:.2}s({}tok, {tok_s:.1}tok/s) s2mel={:.2}s bv={:.2}s segs={}",
                    s.audio_s,
                    s.total_s,
                    s.prompt_s,
                    s.prompt_cache_hit,
                    s.gpt_s,
                    s.total_codes,
                    s.s2mel_s,
                    s.bigvgan_s,
                    s.segments,
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_lang_and_flag_validation() {
        assert_eq!(resolve_cli_lang("ZH").unwrap(), "zh");
        assert_eq!(resolve_cli_lang("zh-CN").unwrap(), "zh");
        assert_eq!(resolve_cli_lang("zhen").unwrap(), "zh/en");
        assert_eq!(resolve_cli_lang("en-GB").unwrap(), "en");
        assert_eq!(resolve_cli_lang("pt-BR").unwrap(), "pt");
        assert_eq!(resolve_cli_lang("fr").unwrap(), "fr");
        assert_eq!(resolve_cli_lang("cs").unwrap(), "cs");
        assert_eq!(resolve_cli_lang("ja-JP").unwrap(), "ja");
        assert!(resolve_cli_lang("not-a-lang").is_err());

        assert!(validate_tts_params(1.0, 1.0, 0.8, 0.8, 10.0, 0.9, 0.7, 3, 25, 1500, 120, 256, false, 0).is_ok());
        assert!(validate_tts_params(1.5, 1.0, 0.8, 0.8, 10.0, 0.9, 0.7, 3, 25, 1500, 120, 256, false, 0).is_err());
        assert!(validate_tts_params(1.0, 0.0, 0.8, 0.8, 10.0, 0.9, 0.7, 3, 25, 1500, 120, 256, false, 0).is_err());
        assert!(validate_tts_params(1.0, 1.0, 0.8, 0.8, 10.0, 0.9, 0.7, 3, 25, 1500, 120, 256, false, 16).is_err());
        assert!(validate_tts_params(1.0, 1.0, 0.8, 0.8, 10.0, 0.9, 0.7, 3, 25, 1500, 120, 256, true, 16).is_ok());

        let parsed = Cli::try_parse_from([
            "index-tts",
            "tts",
            "--text",
            "hello",
            "--spk-audio",
            "ref.mp3",
            "--lang",
            "FR",
            "--stream",
            "--quick-streaming-tokens",
            "24",
            "--qwen-max-new-tokens",
            "128",
            "--json",
            "-q",
        ])
        .unwrap();
        assert!(matches!(parsed.command, Command::Tts { stream: true, quick_streaming_tokens: 24, qwen_max_new_tokens: 128, json: true, quiet: true, .. }));
        assert!(Cli::try_parse_from(["index-tts", "normalize", "--lang", "DE", "--text", "14:30 Uhr", "--json"]).is_ok());
    }
}
