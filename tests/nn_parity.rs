use index_tts_wgpu::nn::{self, Nn};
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

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[test]
fn shaders_validate() {
    nn::validate_all().unwrap();
}

fn open_backends() -> Vec<(&'static str, Nn)> {
    vec![
        ("cpu", Nn::open(Some("cpu")).unwrap()),
        ("gpu", Nn::open(None).unwrap()),
    ]
}

#[test]
fn auto_fallback_and_explicit_gpu_error() {
    assert!(Nn::open(Some("cpu")).unwrap().is_cpu());
    assert!(Nn::open(Some("vulkan:99")).is_err());

    std::env::set_var("INDEX_TTS_FORCE_NO_GPU", "1");
    let a = Nn::open(Some("auto"));
    let b = Nn::open(None);
    std::env::remove_var("INDEX_TTS_FORCE_NO_GPU");
    assert!(a.unwrap().is_cpu(), "auto should fall back to CPU when no GPU is available");
    assert!(b.unwrap().is_cpu(), "default None should fall back to CPU when no GPU is available");
}

#[test]
fn linear_gemm_and_gemv() {
    for (tag, nn) in open_backends() {
        let (k, n, m) = (32usize, 20usize, 5usize);
        let w = randn(n * k, 1);
        let b = randn(n, 2);
        let x = randn(m * k, 3);
        let lin = nn.lin16(&View { shape: vec![n, k], data: &w }, Some(&View { shape: vec![n], data: &b }), false).unwrap();
        // CPU reference
        let mut want = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = b[c];
                for kk in 0..k {
                    acc += x[r * k + kk] * w[c * k + kk];
                }
                want[r * n + c] = acc;
            }
        }
        // GEMM (m=5)
        let xb = nn.upload(&x, "x");
        let yb = nn.alloc(m * lin.npad, "y");
        {
            let mut batch = nn.batch("gemm");
            nn.linear(&mut batch, &xb, m, &lin, &yb, false);
            batch.finish();
        }
        let got = nn.download(&yb, m * lin.npad).unwrap();
        let mut got_unpad = vec![0.0f32; m * n];
        for r in 0..m {
            got_unpad[r * n..(r + 1) * n].copy_from_slice(&got[r * lin.npad..r * lin.npad + n]);
        }
        let d = max_diff(&got_unpad, &want);
        println!("[{tag}] gemm max diff {d}");
        assert!(d < 3e-3, "[{tag}] gemm diff {d}");
        // GEMV (m=1)
        let xb1 = nn.upload(&x[..k], "x1");
        let yb1 = nn.alloc(lin.npad, "y1");
        {
            let mut batch = nn.batch("gemv");
            nn.linear(&mut batch, &xb1, 1, &lin, &yb1, false);
            batch.finish();
        }
        let got1 = nn.download(&yb1, lin.npad).unwrap();
        let d1 = max_diff(&got1[..n], &want[..n]);
        println!("[{tag}] gemv max diff {d1}");
        assert!(d1 < 3e-3, "[{tag}] gemv diff {d1}");
        // GEMV-M4 (m=3)
        let xb3 = nn.upload(&x[..3 * k], "x3");
        let yb3 = nn.alloc(3 * lin.npad, "y3");
        {
            let mut batch = nn.batch("gemv3");
            nn.linear(&mut batch, &xb3, 3, &lin, &yb3, false);
            batch.finish();
        }
        let got3 = nn.download(&yb3, 3 * lin.npad).unwrap();
        let mut got3_unpad = vec![0.0f32; 3 * n];
        for r in 0..3 {
            got3_unpad[r * n..(r + 1) * n].copy_from_slice(&got3[r * lin.npad..r * lin.npad + n]);
        }
        let d3 = max_diff(&got3_unpad, &want[..3 * n]);
        println!("[{tag}] gemv_m4 (m=3) max diff {d3}");
        assert!(d3 < 3e-3, "[{tag}] gemv3 diff {d3}");
        // Residual GEMV (m=1, residual=true) must accumulate, not overwrite!
        let init = randn(lin.npad, 99);
        let ybr = nn.upload(&init, "yr");
        {
            let mut batch = nn.batch("gemv_res");
            nn.linear(&mut batch, &xb1, 1, &lin, &ybr, true);
            batch.finish();
        }
        let gotr = nn.download(&ybr, lin.npad).unwrap();
        let wantr: Vec<f32> = (0..n).map(|c| init[c] + want[c]).collect();
        let dr = max_diff(&gotr[..n], &wantr);
        println!("[{tag}] gemv residual (m=1) max diff {dr}");
        assert!(dr < 3e-3, "[{tag}] gemv residual diff {dr}");
    }
}

#[test]
fn cpu_large_gemm_and_silu_mul_match_reference() {
    let nn = Nn::open(Some("cpu")).unwrap();
    // Test m=40 (row-parallel), m=25 (col-parallel), and k=300 (> KC=256 multi-panel)
    // plus fused linear_silu_mul verifying silu applies to `gate`, NOT `x @ w + b`!
    for &(m, n, k) in &[(40usize, 130usize, 300usize), (25, 160, 280), (7, 36, 40)] {
        let w = randn(n * k, 17 + m as u32);
        let b = randn(n, 29 + n as u32);
        let x = randn(m * k, 37 + k as u32);
        let lin = nn
            .lin16(&View { shape: vec![n, k], data: &w }, Some(&View { shape: vec![n], data: &b }), false)
            .unwrap();
        let gate = randn(m * lin.npad, 53 + m as u32);
        let xb = nn.upload(&x, "x");
        let gb = nn.upload(&gate, "g");
        let y_lin = nn.alloc(m * lin.npad, "yl");
        let y_sm = nn.alloc(m * lin.npad, "ysm");
        let mut batch = nn.batch("cpu_lg");
        nn.linear(&mut batch, &xb, m, &lin, &y_lin, false);
        nn.linear_silu_mul(&mut batch, &xb, m, &lin, &gb, &y_sm);
        batch.finish();
        let gl = nn.download(&y_lin, m * lin.npad).unwrap();
        let gsm = nn.download(&y_sm, m * lin.npad).unwrap();
        let mut worst_l = 0.0f32;
        let mut worst_s = 0.0f32;
        for r in 0..m {
            for c in 0..n {
                let mut acc = b[c] as f64;
                for kk in 0..k {
                    acc += x[r * k + kk] as f64 * nn::f16_to_f32(nn::f32_to_f16(w[c * k + kk])) as f64;
                }
                let want = acc as f32;
                let idx = r * lin.npad + c;
                worst_l = worst_l.max((gl[idx] - want).abs());
                let g = gate[idx];
                let want_sm = (g / (1.0 + (-g).exp())) * want;
                worst_s = worst_s.max((gsm[idx] - want_sm).abs());
            }
            for c in n..lin.npad {
                assert_eq!(gl[r * lin.npad + c], 0.0);
                assert_eq!(gsm[r * lin.npad + c], 0.0);
            }
        }
        assert!(worst_l < 1e-4, "cpu linear m={m} n={n} k={k} worst={worst_l}");
        assert!(worst_s < 1e-4, "cpu silu_mul m={m} n={n} k={k} worst={worst_s}");
    }
}

#[test]
fn cpu_conv_and_attention_edge_cases() {
    let nn = Nn::open(Some("cpu")).unwrap();
    // Empty causal attention range (q_row=0, key_start=1) must produce 0.0, not NaN.
    let (tq, heads, hd) = (4usize, 2usize, 8usize);
    let q = randn(tq * heads * hd, 701);
    let k = randn(tq * heads * hd, 702);
    let v = randn(tq * heads * hd, 703);
    let qb = nn.upload(&q, "q");
    let kb = nn.upload(&k, "k");
    let vb = nn.upload(&v, "v");
    let ob = nn.alloc(tq * heads * hd, "o");
    let mut batch = nn.batch("empty_key");
    nn.attn_masked(&mut batch, &qb, &kb, &vb, tq, tq, heads, heads, hd, true, 1, &ob).unwrap();
    batch.finish();
    let got = nn.download(&ob, tq * heads * hd).unwrap();
    assert!(got[..heads * hd].iter().all(|&x| x == 0.0), "row 0 must be 0.0");
    assert!(got.iter().all(|x| x.is_finite()), "no NaN allowed");

    // In-place aliasing check: copy within same buffer & axpy(a, b, a)
    let a = nn.upload(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "alias_a");
    let b = nn.upload(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0], "alias_b");
    let mut batch = nn.batch("alias");
    nn.copy(&mut batch, &a, 0, &a, 2, 4);
    nn.axpy(&mut batch, &a, &b, 0.5, 6, &a);
    nn.axpy(&mut batch, &a, &a, 1.0, 6, &a);
    batch.finish();
    let out = nn.download(&a, 6).unwrap();
    assert_eq!(out, vec![12.0, 24.0, 32.0, 44.0, 56.0, 68.0]);

    // Compare CPU ops vs GPU on conv1d_k5_reflect, attn_qkv_dit_suffix, and kv_attn_beam.
    let gpu = Nn::open(None).unwrap();
    let (cin, cout, ks, t, bs) = (16usize, 12usize, 5usize, 9usize, 2usize);
    let w = randn(cout * cin * ks, 711);
    let bias = randn(cout, 712);
    let x = randn(bs * t * cin, 713);
    let cc = nn.conv16(&w, Some(&bias), cout, cin, ks).unwrap();
    let cg = gpu.conv16(&w, Some(&bias), cout, cin, ks).unwrap();
    let xc = nn.upload(&x, "xc");
    let xg = gpu.upload(&x, "xg");
    let yc = nn.alloc(bs * t * cc.cout_pad, "yc");
    let yg = gpu.alloc(bs * t * cg.cout_pad, "yg");
    let mut bc = nn.batch("cc");
    nn.conv1d_k5_reflect(&mut bc, &xc, t, bs, &cc, &yc, false);
    bc.finish();
    let mut bg = gpu.batch("cg");
    gpu.conv1d_k5_reflect(&mut bg, &xg, t, bs, &cg, &yg, false);
    bg.finish();
    let d_conv = max_diff(&nn.download(&yc, bs * t * cc.cout_pad).unwrap(), &gpu.download(&yg, bs * t * cg.cout_pad).unwrap());
    assert!(d_conv < 1e-4, "cpu vs gpu conv1d_k5_reflect diff {d_conv}");

    let (rows, q_start, bs_d) = (35usize, 11usize, 2usize);
    let qkv = randn(bs_d * rows * 1536, 721);
    let oc = nn.alloc(bs_d * (rows - q_start) * 512, "oc");
    let og = gpu.alloc(bs_d * (rows - q_start) * 512, "og");
    let qc = nn.upload(&qkv, "qc");
    let qg = gpu.upload(&qkv, "qg");
    let mut bc = nn.batch("dc");
    nn.attn_qkv_dit_suffix(&mut bc, &qc, rows, q_start, bs_d, &oc);
    bc.finish();
    let mut bg = gpu.batch("dg");
    gpu.attn_qkv_dit_suffix(&mut bg, &qg, rows, q_start, bs_d, &og);
    bg.finish();
    let d_dit = max_diff(
        &nn.download(&oc, bs_d * (rows - q_start) * 512).unwrap(),
        &gpu.download(&og, bs_d * (rows - q_start) * 512).unwrap(),
    );
    assert!(d_dit < 5e-4, "cpu vs gpu attn_qkv_dit_suffix diff {d_dit}");
}

#[test]
fn conv1d_matches_reference() {
    for (tag, nn) in open_backends() {
    let (cin, cout, ks, t) = (16usize, 8usize, 3usize, 5usize);
    let w = randn(cout * cin * ks, 4);
    let b = randn(cout, 5);
    let x = randn(t * cin, 6);
    let conv = nn.conv16(&w, Some(&b), cout, cin, ks).unwrap();
    let mut want = vec![0.0f32; t * cout];
    let pad = (ks - 1) / 2;
    for tt in 0..t {
        for o in 0..cout {
            let mut acc = b[o];
            for ci in 0..cin {
                for tap in 0..ks {
                    let src = tt as i32 + tap as i32 - pad as i32;
                    if src >= 0 && src < t as i32 {
                        acc += x[src as usize * cin + ci] * w[(o * cin + ci) * ks + tap];
                    }
                }
            }
            want[tt * cout + o] = acc;
        }
    }
    let xb = nn.upload(&x, "x");
    let yb = nn.alloc(t * conv.cout_pad, "y");
    {
        let mut batch = nn.batch("conv");
        nn.conv1d(&mut batch, &xb, t, &conv, &yb, false);
        batch.finish();
    }
    let got = nn.download(&yb, t * conv.cout_pad).unwrap();
    let mut got_unpad = vec![0.0f32; t * cout];
    for tt in 0..t {
        got_unpad[tt * cout..(tt + 1) * cout].copy_from_slice(&got[tt * conv.cout_pad..tt * conv.cout_pad + cout]);
    }
    let d = max_diff(&got_unpad, &want);
    println!("conv max diff {d}");
    for i in 0..8 { println!("  got {} want {}", got_unpad[i], want[i]); }
    for i in 0..8 { println!("  got[{}] {} want {}", 8+i, got_unpad[8+i], want[8+i]); }
    assert!(d < 3e-3, "[{tag}] conv diff {d}");
    }
}

#[test]
fn norms_attn_rope_match_reference() {
    for (tag, nn) in open_backends() {
    // layernorm
    let (rows, dim) = (3usize, 16usize);
    let x = randn(rows * dim, 7);
    let w = randn(dim, 8);
    let b = randn(dim, 9);
    let xb = nn.upload(&x, "x");
    let wb = nn.upload(&w, "w");
    let bb = nn.upload(&b, "b");
    let yb = nn.alloc(rows * dim, "y");
    {
        let mut batch = nn.batch("ln");
        nn.layernorm(&mut batch, &xb, rows, dim, &wb, &bb, &yb, 1e-5);
        batch.finish();
    }
    let got = nn.download(&yb, rows * dim).unwrap();
    let mut want = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let mean: f32 = row.iter().sum::<f32>() / dim as f32;
        let var: f32 = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / dim as f32;
        for c in 0..dim {
            want[r * dim + c] = (row[c] - mean) / (var + 1e-5).sqrt() * w[c] + b[c];
        }
    }
    let d = max_diff(&got, &want);
    println!("ln max diff {d}");
    assert!(d < 1e-4);

    // rmsnorm
    let yb2 = nn.alloc(rows * dim, "y2");
    {
        let mut batch = nn.batch("rms");
        nn.rmsnorm(&mut batch, &xb, rows, dim, &wb, &yb2, 1e-6);
        batch.finish();
    }
    let got2 = nn.download(&yb2, rows * dim).unwrap();
    let mut want2 = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let ss: f32 = row.iter().map(|v| v * v).sum::<f32>() / dim as f32;
        let inv = 1.0 / (ss + 1e-6).sqrt();
        for c in 0..dim {
            want2[r * dim + c] = row[c] * inv * w[c];
        }
    }
    let d2 = max_diff(&got2, &want2);
    println!("rms max diff {d2}");
    assert!(d2 < 1e-4);

    // causal GQA attention with RoPE
    let (tq, heads, kv_heads, hd) = (6usize, 4usize, 2usize, 8usize);
    let q = randn(tq * heads * hd, 10);
    let k = randn(tq * kv_heads * hd, 11);
    let v = randn(tq * kv_heads * hd, 12);
    let _qb = nn.upload(&q, "q");
    let _kb = nn.upload(&k, "k");
    let vb = nn.upload(&v, "v");
    let ob = nn.alloc(tq * heads * hd, "o");
    let q2 = nn.upload(&q, "q2");
    let k2 = nn.upload(&k, "k2");
    {
        let mut batch = nn.batch("attn");
        nn.rope(&mut batch, &q2, tq, heads, hd, 0, 10000.0, false);
        nn.rope(&mut batch, &k2, tq, kv_heads, hd, 0, 10000.0, false);
        nn.attn(&mut batch, &q2, &k2, &vb, tq, tq, heads, kv_heads, hd, true, &ob).unwrap();
        batch.finish();
    }
    let got3 = nn.download(&ob, tq * heads * hd).unwrap();
    // CPU reference with rope_half
    let rope = |x: &[f32], t: usize, h: usize, hd: usize| -> Vec<f32> {
        let mut y = x.to_vec();
        let half = hd / 2;
        for r in 0..t {
            for hh in 0..h {
                for j in 0..half {
                    let base = (r * h + hh) * hd + j;
                    let ang = r as f32 / (10000.0f32).powf(2.0 * j as f32 / hd as f32);
                    let (c, s) = (ang.cos(), ang.sin());
                    let x0 = y[base];
                    let x1 = y[base + half];
                    y[base] = x0 * c - x1 * s;
                    y[base + half] = x1 * c + x0 * s;
                }
            }
        }
        y
    };
    let qr = rope(&q, tq, heads, hd);
    let kr = rope(&k, tq, kv_heads, hd);
    let mut want3 = vec![0.0f32; tq * heads * hd];
    let scale = 1.0 / (hd as f32).sqrt();
    let group = heads / kv_heads;
    for row in 0..tq {
        for head in 0..heads {
            let kvh = head / group;
            let mut scores = vec![0.0f32; row + 1];
            for key in 0..=row {
                let mut s = 0.0;
                for dd in 0..hd {
                    s += qr[(row * heads + head) * hd + dd] * kr[(key * kv_heads + kvh) * hd + dd];
                }
                scores[key] = s * scale;
            }
            let mx = scores.iter().cloned().fold(f32::MIN, f32::max);
            let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for dd in 0..hd {
                let mut acc = 0.0;
                for key in 0..=row {
                    acc += exps[key] / sum * v[(key * kv_heads + kvh) * hd + dd];
                }
                want3[(row * heads + head) * hd + dd] = acc;
            }
        }
    }
    let d3 = max_diff(&got3, &want3);
    println!("attn max diff {d3}");
    assert!(d3 < 1e-4, "[{tag}] attn diff {d3}");
    }
}

#[test]
fn online_attn_tiles_and_cfg_euler_swiglu() {
    for (tag, nn) in open_backends() {
    // Test HD=64 tiled online-softmax across tile boundaries T=63,64,65,3073 (batched CFG z=2 on 65).
    for &(t, batch_size, causal, key_start, hd) in &[
        (63usize, 1usize, false, 0usize, 64usize),
        (64, 1, true, 1, 64),
        (65, 2, false, 0, 64),
        (17, 1, true, 0, 128),
    ] {
        let heads = 2usize;
        let kv_heads = if hd == 128 { 1 } else { 2 };
        let q = randn(batch_size * t * heads * hd, 31 + t as u32);
        let k = randn(batch_size * t * kv_heads * hd, 41 + t as u32);
        let v = randn(batch_size * t * kv_heads * hd, 51 + t as u32);
        let qb = nn.upload(&q, "q");
        let kb = nn.upload(&k, "k");
        let vb = nn.upload(&v, "v");
        let ob = nn.alloc(batch_size * t * heads * hd, "o");
        {
            let mut batch = nn.batch("attn_online");
            nn.attn_batched(&mut batch, &qb, &kb, &vb, t, t, batch_size, heads, kv_heads, hd, causal, key_start, &ob).unwrap();
            batch.finish();
        }
        let got = nn.download(&ob, batch_size * t * heads * hd).unwrap();
        let scale = 1.0 / (hd as f32).sqrt();
        let group = heads / kv_heads;
        let mut worst = 0.0f32;
        for b in 0..batch_size {
            for row in key_start..t {
                for head in 0..heads {
                    let kvh = head / group;
                    let end = if causal { row + 1 } else { t };
                    let mut sc = Vec::with_capacity(end - key_start);
                    for key in key_start..end {
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            dot += q[((b * t + row) * heads + head) * hd + d]
                                * k[((b * t + key) * kv_heads + kvh) * hd + d];
                        }
                        sc.push(dot * scale);
                    }
                    let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let ex: Vec<f32> = sc.iter().map(|s| (s - mx).exp()).collect();
                    let sm: f32 = ex.iter().sum();
                    for d in 0..hd {
                        let mut acc = 0.0f32;
                        for (idx, key) in (key_start..end).enumerate() {
                            acc += (ex[idx] / sm) * v[((b * t + key) * kv_heads + kvh) * hd + d];
                        }
                        let g = got[((b * t + row) * heads + head) * hd + d];
                        worst = worst.max((g - acc).abs());
                    }
                }
            }
        }
        println!("online_attn t={t} bs={batch_size} hd={hd} worst={worst:.3e}");
        assert!(worst < 1e-4, "online_attn t={t} hd={hd} worst={worst}");
    }

    // Verify 3073-key attention succeeds (past old 3072 cap) without NaN.
    {
        let (t, heads, hd) = (3073usize, 1usize, 64usize);
        let q = randn(t * hd, 71);
        let k = randn(t * hd, 72);
        let v = randn(t * hd, 73);
        let qb = nn.upload(&q, "q3073");
        let kb = nn.upload(&k, "k3073");
        let vb = nn.upload(&v, "v3073");
        let ob = nn.alloc(t * hd, "o3073");
        let mut batch = nn.batch("attn3073");
        nn.attn_batched(&mut batch, &qb, &kb, &vb, t, t, 1, heads, heads, hd, false, 0, &ob).unwrap();
        batch.finish();
        let got = nn.download(&ob, t * hd).unwrap();
        assert!(got.iter().all(|x| x.is_finite()), "attn 3073 produced non-finite value");
    }

    // Verify swiglu and cfg_euler.
    let a = randn(128, 81);
    let b = randn(128, 82);
    let ab = nn.upload(&a, "a");
    let bb = nn.upload(&b, "b");
    let mut batch = nn.batch("fused");
    nn.swiglu(&mut batch, &ab, &bb, 128);
    batch.finish();
    let got_sw = nn.download(&ab, 128).unwrap();
    for i in 0..128 {
        let want = (a[i] / (1.0 + (-a[i]).exp())) * b[i];
        assert!((got_sw[i] - want).abs() < 1e-5);
    }

    let x0 = randn(64, 91);
    let out_cat = randn(128, 92);
    let xb = nn.upload(&x0, "x");
    let ob = nn.upload(&out_cat, "oc");
    let mut batch = nn.batch("cfg");
    nn.cfg_euler(&mut batch, &ob, &xb, 64, 16, 0.04, 0.7);
    batch.finish();
    let got_cfg = nn.download(&xb, 64).unwrap();
    for i in 0..64 {
        let want = if i < 16 { 0.0 } else { x0[i] + 0.04 * (1.7 * out_cat[i] - 0.7 * out_cat[64 + i]) };
        assert!((got_cfg[i] - want).abs() < 1e-5);
    }

    // Verify kv_pack_append + kv_attn_beam with shared prefix, duplicated parents, and key_start=1.
    let (prefix_len, gen_len, beams, max_new, heads, hd) = (4usize, 3usize, 3usize, 4usize, 2usize, 8usize);
    let dim = heads * hd;
    let total_rows = prefix_len + max_new * beams;
    let k_pre = randn(prefix_len * dim, 101);
    let v_pre = randn(prefix_len * dim, 102);
    let k_gen = randn(gen_len * beams * dim, 103);
    let v_gen = randn(gen_len * beams * dim, 104);
    let q = randn(beams * dim, 105);
    // Beam 0: [0, 2, 0], Beam 1: [0, 2, 1], Beam 2: [1, 1, 2]
    let mut anc = vec![0u32; beams * max_new];
    anc[0..3].copy_from_slice(&[0, 2, 0]);
    anc[max_new..max_new + 3].copy_from_slice(&[0, 2, 1]);
    anc[2 * max_new..2 * max_new + 3].copy_from_slice(&[1, 1, 2]);
    let k_cache = nn.alloc(total_rows * (dim / 2), "kc");
    let v_cache = nn.alloc(total_rows * (dim / 2), "vc");
    let kp = nn.upload(&k_pre, "kp");
    let vp = nn.upload(&v_pre, "vp");
    let kg = nn.upload(&k_gen, "kg");
    let vg = nn.upload(&v_gen, "vg");
    let qb = nn.upload(&q, "qb");
    let ab = nn.upload_words(&anc, "anc");
    let ob = nn.alloc(beams * dim, "ob");
    let mut batch = nn.batch("kv_beam_test");
    nn.kv_pack_append(&mut batch, &kp, prefix_len, dim, &k_cache, 0);
    nn.kv_pack_append(&mut batch, &vp, prefix_len, dim, &v_cache, 0);
    nn.kv_pack_append(&mut batch, &kg, gen_len * beams, dim, &k_cache, prefix_len);
    nn.kv_pack_append(&mut batch, &vg, gen_len * beams, dim, &v_cache, prefix_len);
    nn.kv_attn_beam(&mut batch, &qb, &k_cache, &v_cache, &ab, prefix_len, gen_len, beams, max_new, heads, hd, 1, &ob);
    batch.finish();
    let got_beam = nn.download(&ob, beams * dim).unwrap();
    let scale = 1.0 / (hd as f32).sqrt();
    let mut worst_b = 0.0f32;
    for b in 0..beams {
        for h in 0..heads {
            let mut sc = Vec::new();
            let mut vs = Vec::new();
            for key in 1..(prefix_len + gen_len) {
                let (krow, vrow) = if key < prefix_len {
                    (&k_pre[key * dim..(key + 1) * dim], &v_pre[key * dim..(key + 1) * dim])
                } else {
                    let g = key - prefix_len;
                    let src_b = anc[b * max_new + g] as usize;
                    let idx = (g * beams + src_b) * dim;
                    (&k_gen[idx..idx + dim], &v_gen[idx..idx + dim])
                };
                let mut dot = 0.0f32;
                for d in 0..hd {
                    dot += q[(b * heads + h) * hd + d] * krow[h * hd + d];
                }
                sc.push(dot * scale);
                vs.push(&vrow[h * hd..(h + 1) * hd]);
            }
            let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let ex: Vec<f32> = sc.iter().map(|s| (s - mx).exp()).collect();
            let sm: f32 = ex.iter().sum();
            for d in 0..hd {
                let mut acc = 0.0f32;
                for (i, vr) in vs.iter().enumerate() {
                    acc += (ex[i] / sm) * vr[d];
                }
                worst_b = worst_b.max((got_beam[(b * heads + h) * hd + d] - acc).abs());
            }
        }
    }
    println!("[{tag}] kv_attn_beam worst={worst_b:.3e}");
    assert!(worst_b < 2e-3, "[{tag}] kv_attn_beam worst={worst_b}");
    }
}

#[test]
fn reflect_pad_conv_matches_reference() {
    for (tag, nn) in open_backends() {
    let (cin, cout, ks, t) = (8usize, 8usize, 5usize, 10usize);
    let w = randn(cout * cin * ks, 21);
    let b = randn(cout, 22);
    let x = randn(t * cin, 23);
    let conv = nn.conv16(&w, Some(&b), cout, cin, ks).unwrap();
    let pad = 2usize;
    let mut want = vec![0.0f32; t * cout];
    for tt in 0..t {
        for o in 0..cout {
            let mut acc = b[o];
            for ci in 0..cin {
                for tap in 0..ks {
                    let mut src = tt as i32 + tap as i32 - pad as i32;
                    if src < 0 { src = -src; }
                    if src >= t as i32 { src = 2 * t as i32 - 2 - src; }
                    acc += x[src as usize * cin + ci] * w[(o * cin + ci) * ks + tap];
                }
            }
            want[tt * cout + o] = acc;
        }
    }
    let xb = nn.upload(&x, "x");
    let padded = nn.alloc((t + 2 * pad) * cin, "padded");
    let outp = nn.alloc((t + 2 * pad) * conv.cout_pad, "outp");
    let out = nn.alloc(t * cout, "out");
    {
        let mut batch = nn.batch("reflect");
        nn.reflect_pad(&mut batch, &xb, t, pad, cin, &padded);
        batch.finish();
        let got_pad = nn.download(&padded, (t + 2 * pad) * cin).unwrap();
        // verify pad rows
        for r in 0..(t + 2 * pad) {
            let mut src = r as i32 - pad as i32;
            if src < 0 { src = -src; }
            if src >= t as i32 { src = 2 * t as i32 - 2 - src; }
            for c in 0..cin {
                let want_v = x[src as usize * cin + c];
                assert!((got_pad[r * cin + c] - want_v).abs() < 1e-6, "pad row {r} c {c}: got {} want {}", got_pad[r*cin+c], want_v);
            }
        }
        nn.conv1d_pad(&mut batch, &padded, t + 2 * pad, &conv, &outp, false, 0);
        nn.copy(&mut batch, &outp, 0, &out, 0, t * cout);
        batch.finish();
    }
    let got = nn.download(&out, t * cout).unwrap();
    let d = max_diff(&got, &want);
    println!("reflect conv max diff {d}");
    for i in 0..8 { println!("  got {} want {}", got[i], want[i]); }
    assert!(d < 3e-3, "[{tag}] reflect conv diff {d}");
    }
}

#[test]
fn lin16_rm_matches_reference() {
    for (tag, nn) in open_backends() {
    // Non-multiple-of-4 n (8194) and non-multiple-of-16 k (72, still % 8 == 0).
    for (k, n) in [(72usize, 8194usize), (128usize, 130usize)] {
        let w = randn(n * k, 101 + n as u32);
        let b = randn(n, 202 + k as u32);
        let lin_rm = nn
            .lin16_rm(&View { shape: vec![n, k], data: &w }, Some(&View { shape: vec![n], data: &b }), false)
            .unwrap();
        let lin_kn = nn
            .lin16(&View { shape: vec![n, k], data: &w }, Some(&View { shape: vec![n], data: &b }), false)
            .unwrap();
        for m in [1usize, 3, 65] {
            let x = randn(m * k, 303 + m as u32);
            let xb = nn.upload(&x, "x_rm");
            let yb_rm = nn.alloc(m * lin_rm.npad, "y_rm");
            let yb_kn = nn.alloc(m * lin_kn.npad, "y_kn");
            let mut batch = nn.batch("rm_cmp");
            nn.linear_rm(&mut batch, &xb, m, &lin_rm, &yb_rm, false);
            nn.linear(&mut batch, &xb, m, &lin_kn, &yb_kn, false);
            batch.finish();
            let got_rm = nn.download(&yb_rm, m * lin_rm.npad).unwrap();
            let got_kn = nn.download(&yb_kn, m * lin_kn.npad).unwrap();
            let mut worst = 0.0f32;
            for r in 0..m {
                for c in 0..n {
                    worst = worst.max((got_rm[r * lin_rm.npad + c] - got_kn[r * lin_kn.npad + c]).abs());
                }
            }
            println!("lin16_rm k={k} n={n} m={m} worst={worst:.3e}");
            assert!(worst < 1e-4, "lin16_rm k={k} n={n} m={m} worst={worst}");
        }
        // Residual path (gemm16_rm add_residual=true)
        let m = 3usize;
        let x = randn(m * k, 404);
        let init = randn(m * lin_rm.npad, 505);
        let xb = nn.upload(&x, "x_rm_r");
        let yb_rm = nn.upload(&init, "y_rm_r");
        let yb_kn = nn.upload(&init, "y_kn_r");
        let mut batch = nn.batch("rm_res");
        nn.linear_rm(&mut batch, &xb, m, &lin_rm, &yb_rm, true);
        nn.linear(&mut batch, &xb, m, &lin_kn, &yb_kn, true);
        batch.finish();
        let got_rm = nn.download(&yb_rm, m * lin_rm.npad).unwrap();
        let got_kn = nn.download(&yb_kn, m * lin_kn.npad).unwrap();
        let worst = max_diff(&got_rm, &got_kn);
        assert!(worst < 1e-4, "[{tag}] lin16_rm residual k={k} n={n} worst={worst}");
    }
    }
}

#[test]
fn kv_pack_qkv_matches_split_and_pack() {
    for (tag, nn) in open_backends() {
    let (rows, dim, row_base) = (5usize, 128usize, 7usize);
    let qkv = randn(rows * 3 * dim, 77);
    let qkv_b = nn.upload(&qkv, "qkv");
    let q_ref = nn.alloc(rows * dim, "q_ref");
    let k_ref = nn.alloc(rows * dim, "k_ref");
    let v_ref = nn.alloc(rows * dim, "v_ref");
    let kc_ref = nn.alloc((row_base + rows) * (dim / 2), "kc_ref");
    let vc_ref = nn.alloc((row_base + rows) * (dim / 2), "vc_ref");
    let q_got = nn.alloc(rows * dim, "q_got");
    let kc_got = nn.alloc((row_base + rows) * (dim / 2), "kc_got");
    let vc_got = nn.alloc((row_base + rows) * (dim / 2), "vc_got");
    let mut batch = nn.batch("kv_pack_qkv");
    nn.split_qkv(&mut batch, &qkv_b, rows, dim, &q_ref, &k_ref, &v_ref);
    nn.kv_pack_append(&mut batch, &k_ref, rows, dim, &kc_ref, row_base);
    nn.kv_pack_append(&mut batch, &v_ref, rows, dim, &vc_ref, row_base);
    nn.kv_pack_qkv(&mut batch, &qkv_b, rows, dim, &q_got, &kc_got, &vc_got, row_base);
    batch.finish();
    assert_eq!(nn.download(&q_got, rows * dim).unwrap(), nn.download(&q_ref, rows * dim).unwrap());
    let off = row_base * (dim / 2);
    let len = rows * (dim / 2);
    let kc_a = nn.download(&kc_got, off + len).unwrap();
    let kc_b = nn.download(&kc_ref, off + len).unwrap();
    let vc_a = nn.download(&vc_got, off + len).unwrap();
    let vc_b = nn.download(&vc_ref, off + len).unwrap();
    for i in off..off + len {
        assert_eq!(kc_a[i].to_bits(), kc_b[i].to_bits(), "[{tag}] k_cache mismatch at {i}");
        assert_eq!(vc_a[i].to_bits(), vc_b[i].to_bits(), "[{tag}] v_cache mismatch at {i}");
    }
    }
}

#[test]
fn elementwise_2d_large_dispatch_tail() {
    for (tag, nn) in open_backends() {
    // > 65535 * 256 (16,776,960) elements to exercise 2D grid dispatch (e.g. T=8192 FFN).
    let len = 17_000_000usize;
    let a = nn.alloc(len, "big_a");
    let b = nn.alloc(len, "big_b");
    let y = nn.alloc(len, "big_y");
    let tail_vals = [1.5f32, -2.25f32, 3.0f32, 0.5f32];
    let tail_off = ((len - 4) * 4) as u64;
    nn.write_buf(&a, tail_off, bytemuck::cast_slice(&tail_vals));
    nn.write_buf(&b, tail_off, bytemuck::cast_slice(&[2.0f32, 4.0, -1.0, 6.0]));
    let mut batch = nn.batch("big_2d");
    nn.scale(&mut batch, &a, len, 2.0, 1.0, &y);
    nn.axpy(&mut batch, &y, &b, 0.5, len, &a);
    nn.copy(&mut batch, &a, 0, &y, 0, len);
    batch.finish();
    let got = nn.download(&y, len).unwrap();
    for i in 0..4 {
        let want = (tail_vals[i] * 2.0 + 1.0) + 0.5 * [2.0f32, 4.0, -1.0, 6.0][i];
        assert!((got[len - 4 + i] - want).abs() < 1e-5, "[{tag}] tail[{i}] got={} want={want}", got[len - 4 + i]);
    }
    }
}

#[test]
fn lin16_rm_fused_epilogues_match_separate() {
    for (tag, nn) in open_backends() {
    let (k, n) = (128usize, 260usize);
    let w = randn(n * k, 811);
    let b = randn(n, 812);
    let lin = nn
        .lin16_rm(&View { shape: vec![n, k], data: &w }, Some(&View { shape: vec![n], data: &b }), false)
        .unwrap();
    for m in [1usize, 2, 3, 4, 5, 8] {
        let x = randn(m * k, 813 + m as u32);
        let init = randn(m * lin.npad, 815 + m as u32);
        let xb = nn.upload(&x, "ep_x");
        // gelu_new epilogue
        let y_fused = nn.alloc(m * lin.npad, "ep_gf");
        let y_lin = nn.alloc(m * lin.npad, "ep_gl");
        let y_ref = nn.alloc(m * lin.npad, "ep_gr");
        // add_residual epilogue (in-place)
        let y_af = nn.upload(&init, "ep_af");
        let y_al = nn.alloc(m * lin.npad, "ep_al");
        let y_ar = nn.alloc(m * lin.npad, "ep_ar");
        let y_init = nn.upload(&init, "ep_init");
        let mut batch = nn.batch("rm_epilogue");
        nn.linear_rm_gelu(&mut batch, &xb, m, &lin, &y_fused);
        nn.linear_rm(&mut batch, &xb, m, &lin, &y_lin, false);
        nn.gelu_new(&mut batch, &y_lin, m * lin.npad, &y_ref);
        nn.linear_rm(&mut batch, &xb, m, &lin, &y_af, true);
        nn.linear_rm(&mut batch, &xb, m, &lin, &y_al, false);
        nn.axpy(&mut batch, &y_init, &y_al, 1.0, m * lin.npad, &y_ar);
        batch.finish();
        let gf = nn.download(&y_fused, m * lin.npad).unwrap();
        let gr = nn.download(&y_ref, m * lin.npad).unwrap();
        let af = nn.download(&y_af, m * lin.npad).unwrap();
        let ar = nn.download(&y_ar, m * lin.npad).unwrap();
        let (mut wg, mut wa) = (0.0f32, 0.0f32);
        for r in 0..m {
            for c in 0..n {
                let idx = r * lin.npad + c;
                assert!(gf[idx].is_finite() && gr[idx].is_finite(), "non-finite gelu at m={m} idx={idx}");
                assert!(af[idx].is_finite() && ar[idx].is_finite(), "non-finite add at m={m} idx={idx}");
                wg = wg.max((gf[idx] - gr[idx]).abs());
                wa = wa.max((af[idx] - ar[idx]).abs());
            }
        }
        println!("lin16_rm epilogue m={m}: gelu={wg:.3e} add={wa:.3e}");
        assert!(wg < 1e-5 && wa < 1e-5, "m={m} gelu={wg} add={wa}");
    }
    // Verify odd/tail column counts for 2-col M=3 GEMV (`has0`/`has1` guards across epilogues).
    for n_odd in [1usize, 2, 3, 7, 8, 9, 13, 259] {
        let k = 128usize;
        let w = randn(n_odd * k, 830 + n_odd as u32);
        let b = randn(n_odd, 840 + n_odd as u32);
        let lin = nn
            .lin16_rm(&View { shape: vec![n_odd, k], data: &w }, Some(&View { shape: vec![n_odd], data: &b }), false)
            .unwrap();
        let x = randn(3 * k, 850 + n_odd as u32);
        let init = randn(3 * lin.npad, 860 + n_odd as u32);
        let xb = nn.upload(&x, "odd_x");
        let y_out = nn.alloc(3 * lin.npad, "odd_y");
        let y_g = nn.alloc(3 * lin.npad, "odd_g");
        let y_a = nn.upload(&init, "odd_a");
        let mut batch = nn.batch("rm_odd");
        nn.linear_rm(&mut batch, &xb, 3, &lin, &y_out, false);
        nn.linear_rm_gelu(&mut batch, &xb, 3, &lin, &y_g);
        nn.linear_rm(&mut batch, &xb, 3, &lin, &y_a, true);
        batch.finish();
        let vo = nn.download(&y_out, 3 * lin.npad).unwrap();
        let vg = nn.download(&y_g, 3 * lin.npad).unwrap();
        let va = nn.download(&y_a, 3 * lin.npad).unwrap();
        for r in 0..3 {
            for c in 0..n_odd {
                let mut acc = b[c] as f64;
                for kk in 0..k {
                    acc += x[r * k + kk] as f64
                        * index_tts_wgpu::nn::f16_to_f32(index_tts_wgpu::nn::f32_to_f16(w[c * k + kk])) as f64;
                }
                let ref_v = acc as f32;
                let inner = 0.7978845608028654 * (ref_v + 0.044715 * ref_v * ref_v * ref_v);
                let ref_g = 0.5 * ref_v * (1.0 + inner.tanh());
                let idx = r * lin.npad + c;
                assert!((vo[idx] - ref_v).abs() < 1e-4, "odd store n={n_odd} r={r} c={c}");
                assert!((vg[idx] - ref_g).abs() < 1e-4, "odd gelu n={n_odd} r={r} c={c}");
                assert!((va[idx] - (init[idx] + ref_v)).abs() < 1e-4, "[{tag}] odd add n={n_odd} r={r} c={c}");
            }
        }
    }
    }
}

#[test]
fn sharded_linears_match_unsharded_and_validate_limits() {
    for (tag, nn) in open_backends() {
    // Unaligned k_total=13 (tests single-shard padded copy path AND multi-shard K-accumulation).
    let (n_k, k_total, m) = (11usize, 13usize, 3usize);
    let wk = randn(n_k * k_total, 901);
    let bk = randn(n_k, 902);
    let xk = randn(m * k_total, 903);
    let wkv = View { shape: vec![n_k, k_total], data: &wk };
    let bkv = View { shape: vec![n_k], data: &bk };
    let mut want_k = vec![0.0f32; m * n_k];
    for r in 0..m {
        for c in 0..n_k {
            let mut acc = bk[c];
            for kk in 0..k_total {
                acc += xk[r * k_total + kk] * f32::from(nn::f16_to_f32(nn::f32_to_f16(wk[c * k_total + kk])));
            }
            want_k[r * n_k + c] = acc;
        }
    }
    let single_k = nn.sharded_lin16_k_with_limit(&wkv, Some(&bkv), 1024 * 1024).unwrap();
    assert_eq!(single_k.shards.len(), 1);
    // npad=12 -> row_bytes=24, limit=120 -> max_k=4 -> 4 shards (4,4,4,1) with final padding!
    let multi_k = nn.sharded_lin16_k_with_limit(&wkv, Some(&bkv), 120).unwrap();
    assert_eq!(multi_k.shards.len(), 4);
    assert!(nn.sharded_lin16_k_with_limit(&wkv, Some(&bkv), 64).is_err());
    assert!(nn.sharded_lin16_k_with_limit(&View { shape: vec![n_k, k_total], data: &wk[..5] }, None, 1024).is_err());
    let xkb = nn.upload(&xk, "sk_x");
    for (tag, sh) in [("single", &single_k), ("multi", &multi_k)] {
        let yb = nn.alloc(m * sh.npad, "sk_y");
        let mut batch = nn.batch("sharded_k");
        nn.linear_k_sharded(&mut batch, &xkb, m, sh, &yb, false);
        batch.finish();
        let got = nn.download(&yb, m * sh.npad).unwrap();
        let mut worst = 0.0f32;
        for r in 0..m {
            for c in 0..n_k {
                let v = got[r * sh.npad + c];
                assert!(v.is_finite(), "sharded_k {tag} non-finite");
                worst = worst.max((v - want_k[r * n_k + c]).abs());
            }
        }
        assert!(worst < 1e-4, "sharded_k {tag} worst={worst}");
    }

    // N-sharded Lin16Rm with non-multiple-of-4 n=14, k=16 (both f32 and bf16 constructors).
    let (n_r, k_r) = (14usize, 16usize);
    let wr = randn(n_r * k_r, 910);
    let xr = randn(k_r, 911);
    let wrv = View { shape: vec![n_r, k_r], data: &wr };
    let ref_r = nn.sharded_lin16_rm_with_limit(&wrv, 1024 * 1024).unwrap();
    // row_bytes=32, limit=160 -> max_n=4 -> 4 shards (4,4,4,2).
    let sh_r = nn.sharded_lin16_rm_with_limit(&wrv, 160).unwrap();
    assert_eq!(sh_r.shards.len(), 4);
    assert!(nn.sharded_lin16_rm_with_limit(&wrv, 96).is_err());
    assert!(nn.sharded_lin16_rm_with_limit(&View { shape: vec![n_r, k_r], data: &wr[..10] }, 1024).is_err());
    let bf16_bytes: Vec<u8> = wr.iter().flat_map(|&v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
    assert!(nn.sharded_lin16_rm_bf16_with_limit(&bf16_bytes[..10], n_r, k_r, 1024).is_err());
    assert!(nn.sharded_lin16_rm_bf16_with_limit(&bf16_bytes, n_r, k_r, 96).is_err());
    let sh_bf16 = nn.sharded_lin16_rm_bf16_with_limit(&bf16_bytes, n_r, k_r, 160).unwrap();
    assert_eq!(sh_bf16.shards.len(), 4);
    let xrb = nn.upload(&xr, "sr_x");
    let scratch = nn.alloc(sh_r.max_shard_npad().max(ref_r.max_shard_npad()), "sr_s");
    let got_ref = ref_r.forward_row(&nn, &xrb, &scratch).unwrap();
    let got_sh = sh_r.forward_row(&nn, &xrb, &scratch).unwrap();
    assert_eq!(got_sh.len(), n_r);
    for i in 0..n_r {
        assert!(got_ref[i].is_finite() && got_sh[i].is_finite());
        assert!((got_ref[i] - got_sh[i]).abs() < 1e-6, "sharded_rm[{i}]: {} vs {}", got_ref[i], got_sh[i]);
    }
    let got_bf16 = sh_bf16.forward_row(&nn, &xrb, &scratch).unwrap();
    assert_eq!(got_bf16.len(), n_r, "[{tag}]");
    assert!(got_bf16.iter().all(|v| v.is_finite()), "[{tag}]");
    }
}

#[test]
fn kv_attn_beam_boundary_lengths() {
    for (tag, nn) in open_backends() {
    let (heads, hd, beams, prefix_len) = (4usize, 64usize, 3usize, 23usize);
    let dim = heads * hd;
    let max_new = 260usize;
    let max_rows = prefix_len + max_new * beams;

    let q_data = randn(beams * dim, 1201);
    let k_f16: Vec<u16> = randn(max_rows * dim, 1202)
        .into_iter()
        .map(|v| nn::f32_to_f16(v * 0.5))
        .collect();
    let v_f16: Vec<u16> = randn(max_rows * dim, 1203)
        .into_iter()
        .map(|v| nn::f32_to_f16(v * 0.5))
        .collect();
    let pack = |src: &[u16]| -> Vec<u32> {
        src.chunks_exact(2)
            .map(|p| (p[0] as u32) | ((p[1] as u32) << 16))
            .collect()
    };
    let k_buf = nn.upload_words(&pack(&k_f16), "kvb.k");
    let v_buf = nn.upload_words(&pack(&v_f16), "kvb.v");
    let q_buf = nn.upload(&q_data, "kvb.q");

    // Non-trivial branching ancestry so every tile hits distinct physical rows.
    let mut anc = vec![0u32; beams * max_new];
    for b in 0..beams {
        for g in 0..max_new {
            anc[b * max_new + g] = ((b + g * 2) % beams) as u32;
        }
    }
    let anc_buf = nn.upload_words(&anc, "kvb.anc");
    let out_buf = nn.alloc(beams * dim, "kvb.out");
    let scale = 1.0f64 / (hd as f64).sqrt();

    for &total_len in &[127usize, 128, 129, 170, 255, 256, 257] {
        let gen_len = total_len - prefix_len;
        for &key_start in &[0usize, 1] {
            let mut batch = nn.batch("kvb_boundary");
            nn.kv_attn_beam(
                &mut batch,
                &q_buf,
                &k_buf,
                &v_buf,
                &anc_buf,
                prefix_len,
                gen_len,
                beams,
                max_new,
                heads,
                hd,
                key_start,
                &out_buf,
            );
            batch.finish();
            let got = nn.download(&out_buf, beams * dim).unwrap();
            let mut worst = 0.0f64;
            for b in 0..beams {
                for h in 0..heads {
                    let q_off = (b * heads + h) * hd;
                    let mut scores = Vec::with_capacity(total_len - key_start);
                    let mut max_s = f64::NEG_INFINITY;
                    let mut rows = Vec::with_capacity(total_len - key_start);
                    for key in key_start..total_len {
                        let krow = if key < prefix_len {
                            key
                        } else {
                            let g = key - prefix_len;
                            let src_b = anc[b * max_new + g] as usize;
                            prefix_len + g * beams + src_b
                        };
                        rows.push(krow);
                        let k_off = krow * dim + h * hd;
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            dot += q_data[q_off + d] as f64 * nn::f16_to_f32(k_f16[k_off + d]) as f64;
                        }
                        let s = dot * scale;
                        if s > max_s {
                            max_s = s;
                        }
                        scores.push(s);
                    }
                    let exps: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
                    let denom: f64 = exps.iter().sum();
                    for d in 0..hd {
                        let mut acc = 0.0f64;
                        for (j, &krow) in rows.iter().enumerate() {
                            let v_off = krow * dim + h * hd + d;
                            acc += exps[j] * nn::f16_to_f32(v_f16[v_off]) as f64;
                        }
                        let want = acc / denom;
                        let diff = (got[q_off + d] as f64 - want).abs();
                        assert!(got[q_off + d].is_finite(), "non-finite len={total_len} ks={key_start}");
                        if diff > worst {
                            worst = diff;
                        }
                    }
                }
            }
            assert!(
                worst < 1e-4,
                "[{tag}] kv_attn_beam len={total_len} key_start={key_start} worst={worst:.3e}"
            );
        }
    }
    }
}
