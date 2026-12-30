//! Per-op GPU timing profiler for Wave 4 `s2mel` and `gpt` beam decode.
//! Run: `cargo run --release --example stage_profile -- [--device <sel>]`

use anyhow::Result;
use std::time::Instant;

use index_tts_wgpu::config::Paths;
use index_tts_wgpu::nn::Nn;
use index_tts_wgpu::weights::View;

fn randn(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            ((s >> 8) as f32 / 8388608.0) - 1.0
        })
        .collect()
}

fn time_op(nn: &Nn, label: &str, iters: usize, mut f: impl FnMut(&mut index_tts_wgpu::gpu::dispatch::Batch<'_>)) -> f64 {
    let mut b = nn.batch("warm");
    f(&mut b);
    b.finish();
    let _ = nn.device.poll(wgpu::PollType::wait_indefinitely());

    let t0 = Instant::now();
    let mut b = nn.batch("prof");
    for _ in 0..iters {
        f(&mut b);
    }
    b.finish();
    let _ = nn.device.poll(wgpu::PollType::wait_indefinitely());
    let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    println!("  {label:34} {ms:8.4} ms/call");
    ms
}

fn main() -> Result<()> {
    let mut dev_spec: Option<String> = None;
    let args: Vec<String> = std::env::args().collect();
    for i in 1..args.len() {
        if args[i] == "--device" && i + 1 < args.len() {
            dev_spec = Some(args[i + 1].clone());
        }
    }
    let _ = Paths::discover(None);
    let nn = Nn::open(dev_spec.as_deref())?;
    println!("Device: {}", nn.report.summary());

    // Typical zh_short s2mel dimensions: t = 474, prompt = 210 -> wn_t = 280, bs = 2.
    let (t, prompt_len, bs) = (474usize, 210usize, 2usize);
    let wn_start = prompt_len.saturating_sub(16);
    let wn_t = t - wn_start;
    let t2 = t * bs;
    let t2_wn = wn_t * bs;
    let h = 512usize;
    let ff = 1536usize;

    let x512 = nn.upload(&randn(t2 * h, 1), "x512");
    let x1536 = nn.upload(&randn(t2 * ff, 2), "x1536");
    let out512 = nn.alloc(t2 * h, "out512");
    let out1024 = nn.alloc(t2_wn * 1024, "out1024");
    let out1536 = nn.alloc(t2 * ff, "out1536");
    let qkv = nn.upload(&randn(t2 * 1536, 3), "qkv");
    let w1 = nn.upload(&randn(t2 * ff, 6), "w1");
    let w3 = nn.upload(&randn(t2 * ff, 7), "w3");
    let mods = nn.upload(&randn(25 * 1024, 8), "mods");
    let norm_w = nn.upload(&randn(h, 9), "nw");
    let t2g = nn.upload(&randn(25 * 8192, 10), "t2g");
    let acts = nn.upload(&randn(t2_wn * h, 11), "acts");
    let out_acc = nn.alloc(t2_wn * h, "out_acc");
    let xw = nn.alloc(t2_wn * h, "xw");
    let rope_freqs = nn.upload(&randn(t * 64, 12), "rf");
    let t_freq25 = nn.upload(&randn(25 * 256, 13), "tf25");
    let t1_25 = nn.upload(&randn(25 * 512, 14), "t1_25");
    let mod_out25 = nn.alloc(25 * 1024, "mo25");
    let t2g25 = nn.alloc(25 * 8192, "t2g25");

    let mk_lin = |n: usize, kk: usize, seed: u32| {
        let w = randn(n * kk, seed);
        let b = randn(n, seed + 1);
        nn.lin16(&View { shape: vec![n, kk], data: &w }, Some(&View { shape: vec![n], data: &b }), false).unwrap()
    };
    let mk_lin_rm = |n: usize, kk: usize, seed: u32| {
        let w = randn(n * kk, seed);
        let b = randn(n, seed + 1);
        nn.lin16_rm(&View { shape: vec![n, kk], data: &w }, Some(&View { shape: vec![n], data: &b }), false).unwrap()
    };
    let wqkv = mk_lin(1536, 512, 20);
    let wo = mk_lin(512, 512, 22);
    let w2 = mk_lin(512, 1536, 24);
    let skip_l = mk_lin(512, 512, 26);
    let mod_proj = mk_lin(1024, 512, 27);
    let wn_cond = mk_lin(8192, 512, 28);
    let wn_in = nn.conv16(&randn(1024 * 512 * 5, 30), Some(&randn(1024, 31)), 1024, 512, 5)?;
    let wn_rs = nn.conv16(&randn(1024 * 512, 32), Some(&randn(1024, 33)), 1024, 512, 1)?;
    let wn_rs_last = nn.conv16(&randn(512 * 512, 34), Some(&randn(512, 35)), 512, 512, 1)?;

    println!("\n=== s2mel Wave 4 breakdown (t={t}, wn_t={wn_t}, bs={bs}, t2={t2}) ===");
    let _bg = nn.begin_bg_cache();
    let t_mod_all = time_op(&nn, "hoisted mod proj (m=25, 512->1024)", 20, |b| nn.linear(b, &t1_25, 25, &mod_proj, &mod_out25, false));
    let t_wn_cond = time_op(&nn, "hoisted wn.cond (m=25, 512->8192)", 20, |b| nn.linear(b, &t1_25, 25, &wn_cond, &t2g25, false));
    let t_wqkv = time_op(&nn, "linear wqkv/w1 (512->1536)", 20, |b| nn.linear(b, &x512, t2, &wqkv, &out1536, false));
    let t_w3_f = time_op(&nn, "linear_silu_mul w3 (512->1536)", 20, |b| nn.linear_silu_mul(b, &x512, t2, &wqkv, &w1, &w3));
    let t_wo = time_op(&nn, "linear wo/skip (512->512)", 20, |b| nn.linear(b, &x512, t2, &wo, &out512, false));
    let t_wo_add = time_op(&nn, "linear wo add (512->512)", 20, |b| nn.linear(b, &x512, t2, &wo, &out512, true));
    let t_w2 = time_op(&nn, "linear w2 (1536->512)", 20, |b| nn.linear(b, &x1536, t2, &w2, &out512, false));
    let t_skip_add = time_op(&nn, "linear skip_b add (512->512)", 20, |b| nn.linear(b, &x512, t2, &skip_l, &out512, true));
    let t_adaln = time_op(&nn, "adaln (t2, 512)", 40, |b| nn.adaln(b, &x512, t2, h, &norm_w, &mods, 0, 1e-5, &out512));
    let t_rope = time_op(&nn, "rope_qkv_dit (t=474, bs=2)", 40, |b| nn.rope_qkv_dit(b, &rope_freqs, &qkv, t, bs));
    let t_attn = time_op(&nn, "attn_qkv_dit (t=474, bs=2)", 20, |b| nn.attn_qkv_dit(b, &qkv, t, bs, &out512));
    let t_axpy = time_op(&nn, "axpy (t2*512)", 40, |b| nn.axpy(b, &x512, &out512, 1.0, t2 * h, &qkv));
    let t_copy = time_op(&nn, "copy (t2*512)", 40, |b| nn.copy(b, &x512, 0, &out512, 0, t2 * h));
    let t_wn_in = time_op(&nn, "wn k5_reflect (wn_t, 512->1024)", 10, |b| nn.conv1d_k5_reflect(b, &xw, wn_t, bs, &wn_in, &out1024, false));
    let t_wn_gate = time_op(&nn, "wn_gate (t2_wn, 512)", 40, |b| nn.wn_gate(b, &out1024, &t2g, t2_wn, h, 0, &acts));
    let t_wn_rs = time_op(&nn, "wn res_skip k1 (512->1024)", 20, |b| nn.conv1d_pad_batched(b, &acts, wn_t, bs, &wn_rs, &out1024, false, 0xffffffff));
    let t_wn_rs_l = time_op(&nn, "wn res_skip7 k1 (512->512)", 20, |b| nn.conv1d_pad_batched(b, &acts, wn_t, bs, &wn_rs_last, &out512, false, 0xffffffff));
    let t_wn_upd = time_op(&nn, "wn_update (t2_wn)", 40, |b| nn.wn_update(b, &out1024, &xw, &out_acc, t2_wn));

    let _ = t_freq25;
    let dit_lin = 25.0 * (13.0 * (2.0 * t_wqkv + t_w3_f + t_w2 + t_wo_add) + 6.0 * (t_wo + t_skip_add));
    let dit_attn = 25.0 * 13.0 * t_attn;
    let dit_elt = 25.0 * (13.0 * (2.0 * t_adaln + t_rope + t_axpy + t_copy) + 6.0 * t_copy);
    let wn_k5 = 25.0 * 8.0 * t_wn_in;
    let wn_k1 = 25.0 * (7.0 * t_wn_rs + t_wn_rs_l);
    let wn_elt = 25.0 * (8.0 * t_wn_gate + 7.0 * t_wn_upd);
    let mods_tot = 28.0 * t_mod_all + t_wn_cond;
    println!("\nEstimated 25-step totals (t={t}, wn_t={wn_t}, bs={bs}):");
    println!("  Hoisted mods : {mods_tot:7.1} ms");
    println!("  DiT linear   : {dit_lin:7.1} ms");
    println!("  DiT attn     : {dit_attn:7.1} ms");
    println!("  DiT norms/elt: {dit_elt:7.1} ms");
    println!("  WaveNet k5   : {wn_k5:7.1} ms");
    println!("  WaveNet k1   : {wn_k1:7.1} ms");
    println!("  WaveNet elt  : {wn_elt:7.1} ms");
    println!("  TOTAL est    : {:7.1} ms", mods_tot + dit_lin + dit_attn + dit_elt + wn_k5 + wn_k1 + wn_elt);

    // GPT beam=3 decode step breakdown (with Lin16Rm + ALL non-linear ops!)
    let (dim, heads_g, hd_g, prefix, gen, beams, max_new) = (1280usize, 20usize, 64usize, 100usize, 70usize, 3usize, 1500usize);
    let gx = nn.upload(&randn(beams * dim, 40), "gx");
    let g_q = nn.alloc(beams * dim, "gq");
    let g_k = nn.alloc(beams * dim, "gk");
    let g_v = nn.alloc(beams * dim, "gv");
    let g_lnw = nn.upload(&randn(dim, 42), "glnw");
    let g_lnb = nn.upload(&randn(dim, 43), "glnb");
    let gfc_in = nn.upload(&randn(beams * dim * 4, 41), "gfc_in");
    let g_cattn = mk_lin_rm(dim * 3, dim, 50);
    let g_cproj = mk_lin_rm(dim, dim, 52);
    let g_cfc = mk_lin_rm(dim * 4, dim, 54);
    let g_cmlp = mk_lin_rm(dim, dim * 4, 56);
    let g_head = mk_lin_rm(8194, dim, 58);
    let g_out3 = nn.alloc(beams * dim * 3, "gout3");
    let g_out = nn.alloc(beams * dim, "gout");
    let g_out4 = nn.alloc(beams * dim * 4, "gout4");
    let g_gelu = nn.alloc(beams * dim * 4, "ggelu");
    let g_logits = nn.alloc(beams * g_head.npad, "glogits");
    let g_kc = nn.alloc((prefix + max_new * beams) * (dim / 2), "gkc");
    let g_vc = nn.alloc((prefix + max_new * beams) * (dim / 2), "gvc");
    let g_anc = nn.alloc(beams * max_new, "ganc");

    println!("\n=== GPT beam=3 Wave 4 breakdown (prefix={prefix}, gen={gen}) ===");
    let t_ga = time_op(&nn, "rm c_attn (1280->3840)", 20, |b| nn.linear_rm(b, &gx, beams, &g_cattn, &g_out3, false));
    let t_gp = time_op(&nn, "rm c_proj (1280->1280)", 20, |b| nn.linear_rm(b, &gx, beams, &g_cproj, &g_out, false));
    let t_gfc = time_op(&nn, "rm c_fc (1280->5120)", 20, |b| nn.linear_rm(b, &gx, beams, &g_cfc, &g_out4, false));
    let t_gml = time_op(&nn, "rm c_mlp (5120->1280)", 20, |b| nn.linear_rm(b, &gfc_in, beams, &g_cmlp, &g_out, false));
    let t_ghd = time_op(&nn, "rm mel_head (1280->8194)", 20, |b| nn.linear_rm(b, &gx, beams, &g_head, &g_logits, false));
    let t_gln = time_op(&nn, "layernorm (b=3, 1280)", 40, |b| nn.layernorm(b, &gx, beams, dim, &g_lnw, &g_lnb, &g_out, 1e-5));
    let t_gsq = time_op(&nn, "split_qkv (b=3, 1280)", 40, |b| nn.split_qkv(b, &g_out3, beams, dim, &g_q, &g_k, &g_v));
    let t_gpk = time_op(&nn, "kv_pack_append (b=3, 1280)", 40, |b| nn.kv_pack_append(b, &g_k, beams, dim, &g_kc, prefix));
    let t_gkv = time_op(&nn, "kv_attn_beam (len=170, b=3)", 40, |b| nn.kv_attn_beam(b, &g_q, &g_kc, &g_vc, &g_anc, prefix, gen, beams, max_new, heads_g, hd_g, 1, &g_out));
    let t_ggel = time_op(&nn, "gelu_new (b=3, 5120)", 40, |b| nn.gelu_new(b, &g_out4, beams * dim * 4, &g_gelu));
    let t_gax = time_op(&nn, "axpy (b=3, 1280)", 40, |b| nn.axpy(b, &gx, &g_out, 1.0, beams * dim, &g_q));
    let lin_ms = 24.0 * (t_ga + t_gp + t_gfc + t_gml) + t_ghd;
    let nonlin_ms = 24.0 * (2.0 * t_gln + t_gsq + 2.0 * t_gpk + t_gkv + t_ggel + 2.0 * t_gax) + 2.0 * t_gln;
    let tok_ms = lin_ms + nonlin_ms;
    println!("  GPT lin ms     : {lin_ms:7.2} ms/tok");
    println!("  GPT nonlin ms  : {nonlin_ms:7.2} ms/tok");
    println!("  GPT per-tok est: {tok_ms:7.2} ms ({:.1} tok/s)", 1000.0 / tok_ms);
    Ok(())
}
