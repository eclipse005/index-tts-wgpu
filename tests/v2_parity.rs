use anyhow::Result;
use index_tts_wgpu::bigvgan_gpu::BigVganGpu;
use index_tts_wgpu::codec_v2::CodecV2;
use index_tts_wgpu::config::{ModelVersion, Paths};
use index_tts_wgpu::golden;
use index_tts_wgpu::gpt::{GptModel, GptSampling};
use index_tts_wgpu::nn::Nn;
use index_tts_wgpu::s2mel::S2Mel;
use index_tts_wgpu::spm::{tokenize_by_cjk_char, SpmTokenizer};
use serde::Deserialize;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Deserialize)]
struct SpmCase {
    raw: String,
    pre: String,
    pieces: Vec<String>,
    ids: Vec<u32>,
}

fn gdir() -> PathBuf {
    std::env::var_os("INDEX_TTS_GOLDEN_V2")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/.golden/v2")))
}

fn model_dir() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("INDEX_TTS_V2_MODEL_DIR") {
        let pb = PathBuf::from(p);
        if pb.is_dir() {
            return Some(pb);
        }
    }
    let fallback = PathBuf::from("checkpoints_2");
    if fallback.is_dir() {
        return Some(fallback);
    }
    None
}

fn load(name: &str) -> golden::Npy {
    golden::read_npy(&gdir().join(format!("{name}.npy")))
        .unwrap_or_else(|e| panic!("{name}: {e:#}"))
}

fn report(name: &str, got: &[f32], want: &[f32], max_rel_l2: f32) {
    assert_eq!(got.len(), want.len(), "{name} len mismatch ({} != {})", got.len(), want.len());
    let (ma, _, l2) = golden::compare(got, want);
    println!("{name}: len={} max_abs={ma:.3e} rel_l2={l2:.3e}", got.len());
    assert!(l2 <= max_rel_l2, "{name}: rel_l2 {l2:.3e} > {max_rel_l2:.3e} (max_abs={ma:.3e})");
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

fn cm_to_tm(x: &[f32], c: usize, t: usize) -> Vec<f32> {
    let mut o = vec![0.0f32; c * t];
    for cc in 0..c {
        for tt in 0..t {
            o[tt * c + cc] = x[cc * t + tt];
        }
    }
    o
}

#[test]
fn index_tts_v2_stages_match_golden() -> Result<()> {
    let Some(mdir) = model_dir() else {
        println!("[skip] set INDEX_TTS_V2_MODEL_DIR to run IndexTTS-2.0 parity test");
        return Ok(());
    };
    if !gdir().join("meta.json").is_file() {
        println!("[skip] missing {}", gdir().display());
        return Ok(());
    }

    let t0 = Instant::now();
    let paths = Paths::discover(Some(&mdir))?;
    assert_eq!(paths.version, ModelVersion::V2, "expected ModelVersion::V2 for {}", mdir.display());
    println!("discovered v2 paths in {:.2}s: codec={} tok={}", t0.elapsed().as_secs_f32(), paths.codec.display(), paths.tokenizer.display());

    // 1. SentencePiece exact parity
    let spm = SpmTokenizer::load(&paths.tokenizer)?;
    println!("spm vocab={}", spm.vocab_size());
    let cases_json = std::fs::read(gdir().join("spm_cases.json"))?;
    let cases: Vec<SpmCase> = serde_json::from_slice(&cases_json)?;
    for c in &cases {
        let pre = tokenize_by_cjk_char(&c.raw, true);
        assert_eq!(pre, c.pre, "tokenize_by_cjk_char mismatch for {:?}", c.raw);
        let got_pieces = spm.encode_pieces(&pre);
        let got_ids = spm.encode_ids(&pre);
        assert_eq!(got_pieces, c.pieces, "spm pieces mismatch for {:?}", c.raw);
        assert_eq!(got_ids, c.ids, "spm ids mismatch for {:?}", c.raw);
    }
    println!("spm_cases: {}/{} exact match!", cases.len(), cases.len());

    let dev = std::env::var("INDEX_TTS_TEST_DEVICE").ok();
    let nn = Nn::open(dev.as_deref())?;
    let codec = CodecV2::load(&nn, &paths.codec)?;
    let s2mel = S2Mel::load(&nn, &paths.s2mel)?;
    let gpt = GptModel::load(&nn, &paths.gpt)?;
    assert!(gpt.is_v2());
    assert!(s2mel.has_gpt_layer());

    // 2. Semantic codec quantize + prompt condition
    let w2v_emb = load("w2v_emb");
    let w2v_t = w2v_emb.shape[1];
    let (got_sref_codes, got_sref) = codec.quantize(&nn, &w2v_emb.data, w2v_t)?;
    let want_sref_codes: Vec<u32> = load("codec_s_ref_codes").data.iter().map(|&v| v as u32).collect();
    let code_matches = got_sref_codes.iter().zip(&want_sref_codes).filter(|(a, b)| a == b).count();
    println!("codec_s_ref_codes exact: {code_matches}/{}", want_sref_codes.len());
    report("codec_s_ref", &got_sref, &load("codec_s_ref").data, 5e-2);

    let ref_mel = load("ref_mel");
    let ref_frames = ref_mel.shape[2];
    let want_sref = load("codec_s_ref");
    let prompt_cond = s2mel.prompt_condition(&nn, &want_sref.data, w2v_t, ref_frames)?;
    report("prompt_condition", &prompt_cond, &load("prompt_condition").data, 5e-3);

    // 3. GPT v2 conditioning (speaker Conformer/Perceiver + emo Conformer/Perceiver + speed_emb)
    let (spk_enc, spk_h) = gpt.spk_conformer_forward(&nn, &w2v_emb.data, w2v_t)?;
    report("spk_conformer_out", &spk_enc, &load("spk_conformer_out").data, 5e-3);
    let spk_perc = gpt.spk_perceiver_forward(&nn, &spk_enc, spk_h)?;
    report("spk_perc", &spk_perc, &load("spk_perc").data, 5e-3);

    let (emo_enc, emo_h) = gpt.emo_conformer_forward(&nn, &w2v_emb.data, w2v_t)?;
    report("emo_conformer_out", &emo_enc, &load("emo_conformer_out").data, 5e-3);
    let emo_perc = gpt.emo_perceiver_forward(&nn, &emo_enc, emo_h)?;
    report("emo_perc", &emo_perc, &load("emo_perc").data, 5e-3);
    let emo_vec = gpt.emo_vec_from_perc(&nn, &emo_perc)?;
    report("emo_vec", &emo_vec, &load("emo_vec").data, 5e-3);

    let conds = gpt.conds_latent_v2(&spk_perc, &emo_vec)?;
    report("gpt_conds_latent", &conds, &load("gpt_conds_latent").data, 5e-3);

    let text_ids: Vec<u32> = load("text_ids").data.iter().map(|&v| v as u32).collect();
    let inputs = gpt.prepare_inputs_v2(&conds, &text_ids)?;
    let want_ids: Vec<u32> = load("gpt_input_ids").data.iter().map(|&v| v as u32).collect();
    assert_eq!(inputs.input_ids, want_ids, "gpt_input_ids mismatch");
    report("gpt_inputs_embeds", &inputs.inputs_embeds, &load("gpt_inputs_embeds").data, 5e-3);

    // 4. Greedy generation
    let greedy_want_full: Vec<u32> = load("gpt_greedy_codes").data.iter().map(|&v| v as u32).collect();
    let greedy_cfg = GptSampling {
        do_sample: false,
        num_beams: 1,
        repetition_penalty: 1.0,
        max_mel_tokens: 200,
        ..Default::default()
    };
    let got_codes = gpt.generate(&nn, &inputs, &greedy_cfg)?;
    let first_diff = got_codes.iter().zip(&greedy_want_full).position(|(a, b)| a != b);
    println!(
        "gpt_v2 greedy: len={} (want {}), first_diff={first_diff:?}, first8={:?} (want {:?})",
        got_codes.len(),
        greedy_want_full.len(),
        &got_codes[..got_codes.len().min(8)],
        &greedy_want_full[..greedy_want_full.len().min(8)],
    );

    // 5. Teacher-forced second GPT forward -> gpt_layer -> vq2emb -> s_infer
    let codes_trim: Vec<u32> = greedy_want_full
        .iter()
        .copied()
        .take_while(|&c| c != 8193)
        .collect();
    let want_conds = load("gpt_conds_latent").data;
    let got_lat = gpt.forward_latent_v2(&nn, &want_conds, &text_ids, &codes_trim)?;
    report("gpt_latent", &got_lat, &load("gpt_latent").data, 5e-3);
    let got_lat_proj = s2mel.project_gpt_latent(&nn, &got_lat, codes_trim.len())?;
    report("gpt_layer_out", &got_lat_proj, &load("gpt_layer_out").data, 5e-3);
    let got_vq = codec.vq2emb(&nn, &codes_trim)?;
    report("codec_vq2emb", &got_vq, &load("codec_vq2emb").data, 5e-3);
    let got_s_infer: Vec<f32> = got_vq.iter().zip(&got_lat_proj).map(|(a, b)| a + b).collect();
    report("s_infer", &got_s_infer, &load("s_infer").data, 5e-3);

    // 6. S2Mel + BigVGAN (teacher-forced from golden s_infer + noise)
    let want_s_infer = load("s_infer").data;
    let target_len = load("s2mel_target_lengths").data[0] as usize;
    let cond = s2mel.cond_from_s_infer(&nn, &want_s_infer, codes_trim.len(), target_len)?;
    report("s2mel_cond", &cond, &load("s2mel_cond").data, 5e-3);

    let mu = load("s2mel_cat_condition").data;
    let total_t = mu.len() / 512;
    let noise_cm = load("s2mel_noise").data;
    let noise_tm = cm_to_tm(&noise_cm, 80, total_t);
    let ref_mel_tm = cm_to_tm(&ref_mel.data, 80, ref_frames);
    let style = load("style").data;
    let mel_tm = s2mel.solve_euler(&nn, &mu, total_t, ref_frames, &ref_mel_tm, &style, &noise_tm, 25, 0.7)?;
    let mel_cm = tm_to_cm(&mel_tm, total_t, 80);
    report("s2mel_mel", &mel_cm, &load("s2mel_mel").data, 2e-2);
    let vc_cm = tm_to_cm(&mel_tm[ref_frames * 80..], target_len, 80);
    report("s2mel_vc_target", &vc_cm, &load("s2mel_vc_target").data, 2e-2);

    let want_vc = load("s2mel_vc_target").data;
    let wav = if nn.is_cpu() {
        let bv = index_tts_wgpu::bigvgan::BigVgan::load(&paths.bigvgan_weights, paths.bigvgan_cfg()?)?;
        bv.forward(&want_vc, target_len)?
    } else {
        let bv = BigVganGpu::load_on(&nn.device_state(), &paths.bigvgan_weights, paths.bigvgan_cfg()?)?;
        bv.forward(&want_vc, target_len)?
    };
    report("bigvgan_wav", &wav, &load("bigvgan_wav").data, 5e-3);

    Ok(())
}
