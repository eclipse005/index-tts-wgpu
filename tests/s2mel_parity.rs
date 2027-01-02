use index_tts_wgpu::config::Paths;
use index_tts_wgpu::golden;
use index_tts_wgpu::nn::Nn;
use index_tts_wgpu::s2mel::S2Mel;
use std::path::PathBuf;

fn gdir() -> PathBuf {
    std::env::var_os("INDEX_TTS_GOLDEN")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/.golden")))
}
fn load(n: &str) -> golden::Npy { golden::read_npy(&gdir().join(format!("{n}.npy"))).unwrap_or_else(|e| panic!("{n}: {e:#}")) }
fn report(name: &str, got: &[f32], want: &[f32], max_abs: f32) {
    let (ma, _, l2) = golden::compare(got, want);
    println!("{name}: len {} max_abs={ma:.3e} rel_l2={l2:.3e}", got.len());
    assert_eq!(got.len(), want.len(), "{name} len");
    assert!(ma <= max_abs, "{name}: max_abs {ma} > {max_abs}");
}
fn ch_to_tm(n: &golden::Npy, c: usize, t: usize) -> Vec<f32> {
    let mut o = vec![0.0f32; c * t];
    for cc in 0..c { for tt in 0..t { o[tt * c + cc] = n.data[cc * t + tt]; } }
    o
}

#[test]
fn s2mel_stages_match_golden() -> Result<(), anyhow::Error> {
    let paths = Paths::discover(None)?;
    let dev = std::env::var("INDEX_TTS_TEST_DEVICE").ok();
    let nn = Nn::open(dev.as_deref())?;
    let s2m = S2Mel::load(&nn, &paths.s2mel)?;
    // prompt_condition
    let emb = load("w2v_emb"); // [1,121,1024] time-major
    let pc = s2m.prompt_condition(&nn, &emb.data, 121, 210)?;
    let want_pc = load("prompt_condition"); // [1,210,512]
    report("prompt_condition", &pc, &want_pc.data, 2e-3);
    // cond from s_infer
    let si = load("s_infer"); // [1,154,1024]
    let cond = s2m.cond_from_s_infer(&nn, &si.data, 154, 264)?;
    let want_cond = load("s2mel_cond"); // [1,264,512]
    report("s2mel_cond", &cond, &want_cond.data, 2e-3);
    // euler solve
    let t = 474usize;
    let mut mu = vec![0.0f32; t * 512];
    mu[..210 * 512].copy_from_slice(&pc);
    mu[210 * 512..].copy_from_slice(&cond);
    let ref_mel = load("ref_mel"); // [1,80,210]
    let ref_tm = ch_to_tm(&ref_mel, 80, 210);
    let style = load("style");
    let noise = load("s2mel_noise"); // [1,80,474]
    let noise_tm = ch_to_tm(&noise, 80, t);
    let x = s2m.solve_euler(&nn, &mu, t, 210, &ref_tm, &style.data, &noise_tm, 25, 0.7)?;
    let want_mel = load("s2mel_mel"); // [1,80,474]
    let want_tm = ch_to_tm(&want_mel, 80, t);
    let (ma, _, l2) = golden::compare(&x, &want_tm);
    println!("s2mel_mel: max_abs={ma:.4e} rel_l2={l2:.4e}");
    assert!(l2 < 5e-3, "s2mel_mel rel_l2 {l2}");
    // Verify cfg_rate == 0.0 runs conditional-only branch cleanly and produces finite mel.
    let x_nocfg = s2m.solve_euler(&nn, &mu, t, 210, &ref_tm, &style.data, &noise_tm, 2, 0.0)?;
    assert_eq!(x_nocfg.len(), t * 80);
    assert!(x_nocfg.iter().all(|v| v.is_finite()), "cfg_rate=0 produced non-finite output");
    assert!(x_nocfg[..210 * 80].iter().all(|&v| v == 0.0), "cfg_rate=0 must keep prompt zeroed");
    Ok(())
}
