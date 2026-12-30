use anyhow::{Context, Result};
use index_tts_wgpu::config::Paths;
use index_tts_wgpu::engine::{EngineOptions, IndexTtsEngine, InferParams};
use index_tts_wgpu::gpt::GptSampling;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Deserialize)]
struct Case {
    id: String,
    lang: String,
    spk: String,
    text: String,
    #[serde(default)]
    emo_audio: Option<String>,
    #[serde(default = "default_one")]
    emo_alpha: f32,
    #[serde(default)]
    emo_vector: Option<[f32; 8]>,
    #[serde(default)]
    use_emo_text: bool,
    #[serde(default)]
    emo_text: Option<String>,
    #[serde(default = "default_one_f64")]
    duration_factor: f64,
    #[serde(default = "default_silence")]
    interval_silence: u32,
    #[serde(default = "default_true")]
    do_sample: bool,
    #[serde(default = "default_beams")]
    num_beams: usize,
    #[serde(default = "default_rep")]
    repetition_penalty: f32,
    #[serde(default)]
    typical_sampling: bool,
    #[serde(default = "default_typical_mass")]
    typical_mass: f32,
    #[serde(default = "default_true")]
    text_normalization: bool,
}

fn default_one() -> f32 { 1.0 }
fn default_one_f64() -> f64 { 1.0 }
fn default_silence() -> u32 { 200 }
fn default_true() -> bool { true }
fn default_beams() -> usize { 3 }
fn default_rep() -> f32 { 10.0 }
fn default_typical_mass() -> f32 { 0.9 }

#[derive(Serialize)]
struct CaseResult {
    id: String,
    ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sr: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    dur_s: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rms: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    peak: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    elapsed_s: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    gpt_s: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    s2mel_s: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    bigvgan_s: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    segments: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    total_codes: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    hit_cap: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_cache_hit: Option<bool>,
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let scratch = PathBuf::from(
        args.get(1)
            .context("usage: parity_matrix <scratch_dir>")?,
    );
    let cases_path = scratch.join("parity_cases.json");
    let out_dir = scratch.join("rs_out");
    std::fs::create_dir_all(&out_dir)?;

    let cases: Vec<Case> = serde_json::from_slice(&std::fs::read(&cases_path)?)?;
    let paths = Paths::discover(None)?;
    let t0 = Instant::now();
    let mut engine = IndexTtsEngine::new(
        paths,
        EngineOptions {
            device: None,
            resident: true,
            use_qwen_emo: true,
            low_vram: false,
            glossary_path: None,
            ..Default::default()
        },
    )?;
    println!("[rs] loaded in {:.2}s", t0.elapsed().as_secs_f32());

    let mut results = Vec::new();
    for c in &cases {
        let out_wav = out_dir.join(format!("{}.wav", c.id));
        let params = InferParams {
            text: c.text.clone(),
            lang: c.lang.clone(),
            spk_audio_prompt: c.spk.clone(),
            output_path: Some(out_wav.to_string_lossy().into_owned()),
            emo_audio_prompt: c.emo_audio.clone(),
            emo_alpha: c.emo_alpha,
            emo_vector: c.emo_vector,
            use_emo_text: c.use_emo_text,
            emo_text: c.emo_text.clone(),
            duration_factor: c.duration_factor,
            interval_silence_ms: c.interval_silence,
            text_normalization: c.text_normalization,
            sampling: GptSampling {
                do_sample: c.do_sample,
                num_beams: c.num_beams,
                repetition_penalty: c.repetition_penalty,
                typical_sampling: c.typical_sampling,
                typical_mass: c.typical_mass,
                seed: Some(42),
                ..Default::default()
            },
            ..Default::default()
        };
        let ts = Instant::now();
        let rec = match engine.infer(&params) {
            Ok(res) => {
                let dt = ts.elapsed().as_secs_f32();
                let mut sum_sq = 0.0f64;
                let mut peak = 0.0f32;
                for &s in &res.pcm16 {
                    let v = s as f32 / 32768.0;
                    sum_sq += (v as f64) * (v as f64);
                    peak = peak.max(v.abs());
                }
                let rms = if res.pcm16.is_empty() {
                    0.0
                } else {
                    (sum_sq / res.pcm16.len() as f64).sqrt() as f32
                };
                let dur = res.pcm16.len() as f32 / res.sample_rate as f32;
                CaseResult {
                    id: c.id.clone(),
                    ok: true,
                    error: None,
                    sr: Some(res.sample_rate),
                    dur_s: Some((dur * 1000.0).round() / 1000.0),
                    rms: Some((rms * 100000.0).round() / 100000.0),
                    peak: Some((peak * 100000.0).round() / 100000.0),
                    elapsed_s: Some((dt * 100.0).round() / 100.0),
                    gpt_s: Some((res.stats.gpt_s * 100.0).round() / 100.0),
                    s2mel_s: Some((res.stats.s2mel_s * 100.0).round() / 100.0),
                    bigvgan_s: Some((res.stats.bigvgan_s * 100.0).round() / 100.0),
                    segments: Some(res.stats.segments),
                    total_codes: Some(res.stats.total_codes),
                    hit_cap: Some(res.stats.hit_cap),
                    prompt_cache_hit: Some(res.stats.prompt_cache_hit),
                }
            }
            Err(e) => CaseResult {
                id: c.id.clone(),
                ok: false,
                error: Some(format!("{e:#}")),
                sr: None,
                dur_s: None,
                rms: None,
                peak: None,
                elapsed_s: None,
                gpt_s: None,
                s2mel_s: None,
                bigvgan_s: None,
                segments: None,
                total_codes: None,
                hit_cap: None,
                prompt_cache_hit: None,
            },
        };
        println!(
            "[rs] {}: ok={} dur={:?}s codes={:?} segs={:?} cap={:?} dt={:?}s err={:?}",
            rec.id, rec.ok, rec.dur_s, rec.total_codes, rec.segments, rec.hit_cap, rec.elapsed_s, rec.error
        );
        results.push(rec);
    }
    let out_json = Path::new(&scratch).join("rs_results.json");
    std::fs::write(&out_json, serde_json::to_vec_pretty(&results)?)?;
    let failed: Vec<&str> = results
        .iter()
        .filter(|r| !r.ok)
        .map(|r| r.id.as_str())
        .collect();
    if !failed.is_empty() {
        anyhow::bail!("parity_matrix: {} case(s) failed: {}", failed.len(), failed.join(", "));
    }
    println!("[rs] DONE");
    Ok(())
}
