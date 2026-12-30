//! Convenience one-shot synthesis wrapper over [`crate::engine::IndexTtsEngine`].

use anyhow::Result;

use crate::config::Paths;
use crate::engine::{EngineOptions, IndexTtsEngine, InferParams};
use crate::gpt::GptSampling;

#[derive(Debug, Clone)]
pub struct TtsRequest {
    pub text: String,
    pub lang: String,
    pub spk_audio: String,
    pub emo_audio: Option<String>,
    pub emo_alpha: f32,
    pub emo_vector: Option<[f32; 8]>,
    pub use_emo_text: bool,
    pub emo_text: Option<String>,
    pub use_random: bool,
    pub duration_factor: f64,
    pub max_text_tokens_per_segment: usize,
    pub interval_silence_ms: u32,
    pub text_normalization: bool,
    pub diffusion_steps: usize,
    pub cfg_rate: f32,
    pub device: Option<String>,
    pub resident: bool,
    pub low_vram: bool,
    pub verbose: bool,
    pub sampling: GptSampling,
    pub glossary_path: Option<String>,
}

impl Default for TtsRequest {
    fn default() -> Self {
        Self {
            text: String::new(),
            lang: "ZH".to_string(),
            spk_audio: String::new(),
            emo_audio: None,
            emo_alpha: 1.0,
            emo_vector: None,
            use_emo_text: false,
            emo_text: None,
            use_random: false,
            duration_factor: 1.0,
            max_text_tokens_per_segment: 120,
            interval_silence_ms: 200,
            text_normalization: true,
            diffusion_steps: 25,
            cfg_rate: 0.7,
            device: None,
            resident: false,
            low_vram: false,
            verbose: true,
            sampling: GptSampling::default(),
            glossary_path: None,
        }
    }
}

pub struct TtsTiming {
    pub prompt_s: f32,
    pub qwen_emo_s: f32,
    pub gpt_s: f32,
    pub s2mel_s: f32,
    pub bigvgan_s: f32,
    pub total_s: f32,
    pub audio_s: f32,
    pub segments: usize,
    pub total_codes: usize,
}

/// Run one-shot IndexTTS-2.5 synthesis and write a 22050 Hz 16-bit PCM WAV to `output_path`.
pub fn synthesize(paths: &Paths, req: &TtsRequest, output_path: &str) -> Result<(Vec<f32>, TtsTiming)> {
    let opts = EngineOptions {
        device: req.device.clone(),
        resident: req.resident,
        use_qwen_emo: req.use_emo_text,
        low_vram: req.low_vram,
        glossary_path: req.glossary_path.clone(),
        ..Default::default()
    };
    let mut engine = IndexTtsEngine::new(paths.clone(), opts)?;
    let params = InferParams {
        text: req.text.clone(),
        lang: req.lang.clone(),
        spk_audio_prompt: req.spk_audio.clone(),
        output_path: Some(output_path.to_string()),
        emo_audio_prompt: req.emo_audio.clone(),
        emo_alpha: req.emo_alpha,
        emo_vector: req.emo_vector,
        use_emo_text: req.use_emo_text,
        emo_text: req.emo_text.clone(),
        use_random: req.use_random,
        interval_silence_ms: req.interval_silence_ms,
        verbose: req.verbose,
        max_text_tokens_per_segment: req.max_text_tokens_per_segment,
        quick_streaming_tokens: 0,
        duration_factor: req.duration_factor,
        text_normalization: req.text_normalization,
        diffusion_steps: req.diffusion_steps,
        cfg_rate: req.cfg_rate,
        sampling: req.sampling.clone(),
    };
    let res = engine.infer(&params)?;
    let s = res.stats;
    if req.verbose {
        eprintln!(
            "[done] {output_path}: {:.2}s audio, total={:.2}s (prompt={:.2}s qwen={:.2}s gpt={:.2}s s2mel={:.2}s bigvgan={:.2}s), RTF={:.3}",
            s.audio_s,
            s.total_s,
            s.prompt_s,
            s.qwen_emo_s,
            s.gpt_s,
            s.s2mel_s,
            s.bigvgan_s,
            if s.audio_s > 0.0 { s.total_s / s.audio_s } else { 0.0 }
        );
    }
    let wav_f32: Vec<f32> = res.pcm16.into_iter().map(|v| v as f32 / 32767.0).collect();
    Ok((
        wav_f32,
        TtsTiming {
            prompt_s: s.prompt_s,
            qwen_emo_s: s.qwen_emo_s,
            gpt_s: s.gpt_s,
            s2mel_s: s.s2mel_s,
            bigvgan_s: s.bigvgan_s,
            total_s: s.total_s,
            audio_s: s.audio_s,
            segments: s.segments,
            total_codes: s.total_codes,
        },
    ))
}
