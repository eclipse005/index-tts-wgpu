use index_tts_wgpu::config::Paths;
use index_tts_wgpu::golden;
use index_tts_wgpu::gpt::GptModel;
use index_tts_wgpu::nn::Nn;
use std::path::PathBuf;
use std::time::Instant;

fn gdir() -> PathBuf {
    std::env::var_os("INDEX_TTS_GOLDEN")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/.golden")))
}

fn load(name: &str) -> golden::Npy {
    golden::read_npy(&gdir().join(format!("{name}.npy")))
        .unwrap_or_else(|e| panic!("{name}: {e:#}"))
}

fn report(name: &str, got: &[f32], want: &[f32], max_rel_l2: f32) {
    assert_eq!(got.len(), want.len(), "{name} len mismatch");
    let (ma, _, l2) = golden::compare(got, want);
    println!("{name}: len={} max_abs={ma:.3e} rel_l2={l2:.3e}", got.len());
    assert!(l2 <= max_rel_l2, "{name}: rel_l2 {l2:.3e} > {max_rel_l2:.3e} (max_abs={ma:.3e})");
}

fn report_skip_row0(name: &str, got: &[f32], want: &[f32], row_dim: usize, max_rel_l2: f32) {
    assert_eq!(got.len(), want.len(), "{name} len mismatch");
    assert_eq!(got.len() % row_dim, 0, "{name} len not divisible by {row_dim}");
    let (ma, _, l2) = golden::compare(&got[row_dim..], &want[row_dim..]);
    println!("{name} (rows 1..): len={} max_abs={ma:.3e} rel_l2={l2:.3e}", got.len() - row_dim);
    assert!(l2 <= max_rel_l2, "{name} rows 1..: rel_l2 {l2:.3e} > {max_rel_l2:.3e} (max_abs={ma:.3e})");
}

#[test]
fn gpt_stages_match_golden() -> Result<(), anyhow::Error> {
    let t0 = Instant::now();
    let paths = Paths::discover(None)?;
    let dev = std::env::var("INDEX_TTS_TEST_DEVICE").ok();
    let nn = Nn::open(dev.as_deref())?;
    let gpt = GptModel::load(&nn, &paths.gpt)?;
    println!("gpt load: {:.2}s ({} layers)", t0.elapsed().as_secs_f32(), gpt.num_layers());

    // 1. Conditioning
    let style = load("style");
    let spk_lat = gpt.spk_latent(&nn, &style.data)?;
    report("gpt_spk_latent", &spk_lat, &load("gpt_spk_latent").data, 5e-3);

    let w2v_emb = load("w2v_emb");
    let t_enc = Instant::now();
    let (emo_enc, h_out) = gpt.emo_conformer_forward(&nn, &w2v_emb.data, 121)?;
    println!("emo_conformer ({} -> {}): {:.3}s", 121, h_out, t_enc.elapsed().as_secs_f32());
    assert_eq!(h_out, 60);
    report("emo_enc_out", &emo_enc, &load("emo_enc_out").data, 5e-3);

    let emo_perc = gpt.emo_perceiver_forward(&nn, &emo_enc, h_out)?;
    report("emo_perc", &emo_perc, &load("emo_perc").data, 5e-3);

    let emo_vec = gpt.emo_vec_from_perc(&nn, &emo_perc)?;
    report("emo_vec", &emo_vec, &load("emo_vec").data, 5e-3);
    report("emovec", &emo_vec, &load("emovec").data, 5e-3);

    let conds = gpt.conds_latent(&spk_lat, &emo_vec)?;
    report("gpt_conds_latent", &conds, &load("gpt_conds_latent").data, 5e-3);

    // 2. Inputs preparation
    let text_padded: Vec<u32> = load("text_tokens_padded").data.iter().map(|&v| v as u32).collect();
    let lang_id = load("lang_id").data[0] as u32;
    let inputs = gpt.prepare_inputs(&conds, &text_padded, lang_id)?;
    let want_ids: Vec<u32> = load("gpt_input_ids").data.iter().map(|&v| v as u32).collect();
    assert_eq!(inputs.input_ids, want_ids, "gpt_input_ids mismatch");
    assert_eq!(inputs.key_start, 1, "expected key_start=1");
    report("gpt_inputs_embeds", &inputs.inputs_embeds, &load("gpt_inputs_embeds").data, 5e-3);

    // 3. Prefill hidden states & logits
    let t_pre = Instant::now();
    let dbg = gpt.prefill_debug(&nn, &inputs)?;
    println!("gpt prefill (22 tokens): {:.3}s", t_pre.elapsed().as_secs_f32());
    report("gpt_hs0", &dbg.hs0, &load("gpt_hs0").data, 5e-3);
    report_skip_row0("gpt_hs1", &dbg.hs1, &load("gpt_hs1").data, 1280, 2e-3);
    report_skip_row0("gpt_hs12", &dbg.hs12, &load("gpt_hs12").data, 1280, 2e-3);
    report_skip_row0("gpt_hs23", &dbg.hs23, &load("gpt_hs23").data, 1280, 2e-3);
    report_skip_row0("gpt_hs24", &dbg.hs24, &load("gpt_hs24").data, 1280, 2e-3);
    report_skip_row0("gpt_logits_prefill", &dbg.logits, &load("gpt_logits_prefill").data, 8194, 5e-3);
    report_skip_row0("gpt_logits_step0", &dbg.logits, &load("gpt_logits_step0").data, 8194, 5e-3);

    // 4. Teacher-forced decode steps 1 & 2 using greedy codes
    let greedy_want: Vec<u32> = load("gpt_greedy_codes").data.iter().map(|&v| v as u32).collect();
    let steps = gpt.teacher_forced_steps(&nn, &inputs, &greedy_want[..2])?;
    report("gpt_logits_step1", &steps[1], &load("gpt_logits_step1").data, 5e-3);
    report("gpt_logits_step2", &steps[2], &load("gpt_logits_step2").data, 5e-3);

    // 5. Full greedy generation (dump_golden.py used default repetition_penalty=1.0)
    let t_gen = Instant::now();
    let got_codes = gpt.generate_greedy(&nn, &inputs, 200, 1.0)?;
    let dt = t_gen.elapsed().as_secs_f32();
    let first_diff = got_codes
        .iter()
        .zip(&greedy_want)
        .position(|(a, b)| a != b);
    println!(
        "gpt greedy: len={} (want {}), time={dt:.2}s ({:.1} ms/tok), first_diff={first_diff:?}, first5={:?} (want {:?})",
        got_codes.len(),
        greedy_want.len(),
        dt * 1000.0 / got_codes.len().max(1) as f32,
        &got_codes[..got_codes.len().min(5)],
        &greedy_want[..greedy_want.len().min(5)],
    );
    assert_eq!(got_codes, greedy_want, "gpt_greedy_codes mismatch");

    // 6. Deterministic beam=3 regression check (catches beam_cache prefill / kv_attn_beam bugs)
    let beam_cfg = index_tts_wgpu::gpt::GptSampling {
        do_sample: false,
        num_beams: 3,
        repetition_penalty: 1.0,
        max_mel_tokens: 40,
        ..Default::default()
    };
    let beam_codes = gpt.generate(&nn, &inputs, &beam_cfg)?;
    println!(
        "gpt beam3 (det, max=40): len={}, first5={:?} (greedy first5={:?})",
        beam_codes.len(),
        &beam_codes[..beam_codes.len().min(5)],
        &greedy_want[..greedy_want.len().min(5)],
    );
    assert!(!beam_codes.is_empty(), "beam3 produced no codes");
    assert_eq!(
        beam_codes[0], greedy_want[0],
        "beam3 prefill top-1 token diverged from greedy ({} != {})",
        beam_codes[0], greedy_want[0]
    );
    if gdir().join("gpt_beam3_det_codes.npy").is_file() {
        let beam3_want: Vec<u32> = load("gpt_beam3_det_codes")
            .data
            .iter()
            .map(|&v| v as u32)
            .collect();
        let beam_diff = beam_codes
            .iter()
            .zip(&beam3_want)
            .position(|(a, b)| a != b);
        println!(
            "gpt beam3 golden compare: len={} (want {}), first_diff={beam_diff:?}",
            beam_codes.len(),
            beam3_want.len(),
        );
        assert_eq!(beam_codes, beam3_want, "gpt_beam3_det_codes mismatch");
    } else {
        println!("gpt beam3 golden skipped: .golden/gpt_beam3_det_codes.npy absent");
    }
    Ok(())
}
