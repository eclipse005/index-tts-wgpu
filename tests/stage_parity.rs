//! Golden parity checks for the prompt-encoder and vocoder stages.

use anyhow::Result;
use index_tts_wgpu::audio;
use index_tts_wgpu::bigvgan_gpu::BigVganGpu;
use index_tts_wgpu::config::{AudioCfg, Paths};
use index_tts_wgpu::golden;
use index_tts_wgpu::spk_gpu::SpkGpu;
use index_tts_wgpu::w2v_gpu::W2vGpu;
use std::path::PathBuf;

fn golden_dir() -> PathBuf {
    std::env::var_os("INDEX_TTS_GOLDEN")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/.golden")))
}

fn load(name: &str) -> golden::Npy {
    golden::read_npy(&golden_dir().join(format!("{name}.npy"))).unwrap_or_else(|e| panic!("{name}: {e:#}"))
}

fn report(name: &str, got: &[f32], want: &golden::Npy, max_abs: f32, max_l2: f32) {
    assert_eq!(got.len(), want.numel(), "{name}: length {} vs {}", got.len(), want.numel());
    let (ma, mr, l2) = golden::compare(got, &want.data);
    println!("{name}: shape {:?} max_abs={ma:.3e} max_rel={mr:.3e} rel_l2={l2:.3e}", want.shape);
    assert!(ma <= max_abs, "{name}: max_abs {ma} > {max_abs}");
    assert!(l2 <= max_l2, "{name}: rel_l2 {l2} > {max_l2}");
}

fn test_device() -> Option<String> {
    std::env::var("INDEX_TTS_TEST_DEVICE").ok()
}

fn is_cpu_test() -> bool {
    test_device().as_deref().is_some_and(|s| s.trim().eq_ignore_ascii_case("cpu"))
}

#[test]
fn prompt_and_vocoder_stages_match_golden() -> Result<()> {
    let paths = Paths::discover(None)?;
    let wav16 = load("wav_16k").data;
    let wav22 = load("wav_22k").data;
    let use_cpu = is_cpu_test();

    // W2V feature extractor (SeamlessM4T)
    let (feats, mask, rows) = audio::w2v_bert_features_with_mask(&wav16);
    let want_feats = load("w2v_features");
    assert_eq!(rows, want_feats.shape[1]);
    report("w2v_features", &feats, &want_feats, 2e-4, 2e-4);
    let want_mask = load("w2v_mask");
    assert_eq!(mask.len(), want_mask.data.len());
    for (i, (&g, &w)) in mask.iter().zip(&want_mask.data).enumerate() {
        assert_eq!(g as f32, w, "w2v_mask[{i}]");
    }

    // W2V-BERT semantic encoder (17 layers + stats normalization)
    let emb = if use_cpu {
        let w2v = index_tts_wgpu::w2v::W2vCpu::load(&paths.w2v_weights, &paths.w2v_stats)?;
        w2v.forward_with_mask(&feats, rows, &mask)?
    } else {
        let w2v = W2vGpu::load(&paths.w2v_weights, &paths.w2v_stats, test_device().as_deref())?;
        w2v.forward_with_mask(&feats, rows, &mask)?
    };
    report("w2v_emb", &emb, &load("w2v_emb"), 5e-2, 2e-3);

    // CAMPPlus style
    let fbank = audio::kaldi_fbank_16k(&wav16);
    let want_fbank = load("fbank");
    let frames = want_fbank.shape[0];
    report("fbank", &fbank, &want_fbank, 2e-2, 2e-3);
    let style = if use_cpu {
        let spk = index_tts_wgpu::spk::CAMPPlus::load(&paths.campplus)?;
        spk.forward(&fbank, frames)?
    } else {
        let spk = SpkGpu::load(&paths.campplus, test_device().as_deref())?;
        spk.forward(&fbank, frames)?
    };
    report("style", &style, &load("style"), 2e-2, 2e-3);

    // Reference mel
    let cfg = AudioCfg::default();
    let (mel, mel_frames) = audio::mel_spectrogram(
        &wav22, cfg.sample_rate, cfg.n_fft, cfg.hop_length, cfg.win_length, cfg.n_mels, cfg.fmin, cfg.fmax,
    )?;
    let want_mel = load("ref_mel");
    assert_eq!(mel_frames, want_mel.shape[2]);
    report("ref_mel", &mel, &want_mel, 2e-3, 2e-3);

    // BigVGAN
    let vc = load("s2mel_vc_target");
    let vc_frames = vc.shape[2];
    let wav = if use_cpu {
        let bv = index_tts_wgpu::bigvgan::BigVgan::load(&paths.bigvgan_weights, paths.bigvgan_cfg()?)?;
        bv.forward(&vc.data, vc_frames)?
    } else {
        let bv = BigVganGpu::load(&paths.bigvgan_weights, paths.bigvgan_cfg()?, test_device().as_deref())?;
        bv.forward(&vc.data, vc_frames)?
    };
    report("bigvgan_wav", &wav, &load("bigvgan_wav"), 2e-3, 2e-3);
    Ok(())
}

#[test]
fn codec_decode_matches_golden() -> Result<()> {
    let paths = Paths::discover(None)?;
    let nn = index_tts_wgpu::nn::Nn::open(test_device().as_deref())?;
    let codec = index_tts_wgpu::codec::Codec::load(&nn, &paths.codec)?;
    let codes = load("gpt_greedy_codes").data;
    let stop = codes.iter().position(|&c| c as u32 == 8193).unwrap();
    let codes: Vec<u32> = codes[..stop].iter().map(|&c| c as u32).collect();
    let got = codec.decode(&nn, &codes)?;
    let want = load("s_infer");
    println!("s_infer got len {} want {:?}", got.len(), want.shape);
    report("s_infer", &got, &want, 5e-3, 5e-3);
    Ok(())
}
