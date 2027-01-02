//! Pure safe Rust, cross-platform high-performance CPU kernels.
//!
//! Zero `unsafe`, zero `#[cfg(target_arch)]`, zero external BLAS crates.
//! Performance on any CPU architecture (x86-64, ARM64, WASM128, etc.) comes from:
//! - branchless O(1) `f16 -> f32` lookup-table widening,
//! - 4-column weight-reuse `rayon` GEMV (`m <= 4`) so decode reads weights once,
//! - spill-free by-value `4x8` outer-product micro-kernel (`8` 128-bit accumulator
//!   registers + `2` B + `4` A = 14 <= 16 registers on baseline SSE2/NEON/AVX2),
//! - load-time `NR=8` pre-packed `f16` strips eliminating runtime stride-`k` packing,
//! - exact bias/epilogue fusion without extra DRAM passes.

use rayon::prelude::*;
use std::sync::OnceLock;

/// Branchless 65536-entry `f16 -> f32` lookup table (256 KiB, fits in L2 cache).
#[inline]
pub fn f16_lut() -> &'static [f32; 65536] {
    static LUT: OnceLock<Box<[f32; 65536]>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = Vec::with_capacity(65536);
        for bits in 0..=u16::MAX {
            table.push(crate::nn::f16_to_f32(bits));
        }
        table
            .into_boxed_slice()
            .try_into()
            .expect("f16 LUT length is 65536")
    })
}

#[inline(always)]
pub fn silu_scalar(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

#[inline(always)]
pub fn sigmoid_scalar(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

#[inline(always)]
pub fn gelu_new_scalar(v: f32) -> f32 {
    const C: f32 = 0.797_884_56; // sqrt(2 / pi)
    let inner = C * (v + 0.044715 * v * v * v);
    0.5 * v * (1.0 + inner.tanh())
}

/// Abramowitz & Stegun 7.1.26, matching `gelu.wgsl` and `geglu.wgsl`.
#[inline(always)]
pub fn erf_approx(z: f32) -> f32 {
    let sign = if z >= 0.0 { 1.0 } else { -1.0 };
    let a = z.abs();
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let poly = t
        * (0.254829592
            + t * (-0.284496736
                + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    sign * (1.0 - poly * (-a * a).exp())
}

#[inline(always)]
pub fn gelu_exact_scalar(v: f32) -> f32 {
    0.5 * v * (1.0 + erf_approx(v * 0.707_106_77))
}

#[inline(always)]
pub fn mish_scalar(v: f32) -> f32 {
    let sp = if v > 20.0 { v } else { (1.0 + v.exp()).ln() };
    v * sp.tanh()
}

/// Output epilogue applied after adding bias in `linear_f16` / `linear_f16_packed8`.
#[derive(Clone, Copy)]
pub enum Epilogue<'a> {
    /// `y[r, c] = x[r] . w[c] + b[c]` (zeros `n..out_stride`).
    Store,
    /// `y[r, c] += x[r] . w[c] + b[c]` (leaves `n..out_stride` untouched).
    AddResidual,
    /// `y[r, c] = gelu_new(x[r] . w[c] + b[c])` (zeros `n..out_stride`).
    GeluNew,
    /// `y[r, c] = silu(gate[r, c]) * (x[r] . w[c] + b[c])` (zeros `n..out_stride`).
    /// Note: matches `gemm16_dense_silu_mul.wgsl`, where `silu` applies to `gate`!
    SiluMulGate(&'a [f32]),
}

#[inline(always)]
fn apply_epilogue(dst: &mut f32, val: f32, idx: usize, epilogue: Epilogue<'_>) {
    match epilogue {
        Epilogue::Store => *dst = val,
        Epilogue::AddResidual => *dst += val,
        Epilogue::GeluNew => *dst = gelu_new_scalar(val),
        Epilogue::SiluMulGate(gate) => *dst = silu_scalar(gate[idx]) * val,
    }
}

#[inline(always)]
fn zero_tail(row: &mut [f32], n: usize, out_stride: usize, epilogue: Epilogue<'_>) {
    if !matches!(epilogue, Epilogue::AddResidual) && out_stride > n {
        row[n..out_stride].fill(0.0);
    }
}

#[inline(always)]
fn widen_f16_seq(src: &[u16], dst: &mut [f32], lut: &[f32; 65536]) {
    for (&w, d) in src.iter().zip(dst.iter_mut()) {
        *d = lut[w as usize];
    }
}

/// Spill-free by-value `4x8` outer-product micro-kernel.
/// Accumulates `x[0..4, 0..kc] @ bp[0..kc, 0..8]` into `acc0..acc3`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn kernel_4x8(
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
    bp: &[f32],
    kc: usize,
    mut acc0: [f32; 8],
    mut acc1: [f32; 8],
    mut acc2: [f32; 8],
    mut acc3: [f32; 8],
) -> [[f32; 8]; 4] {
    let x0 = &x0[..kc];
    let x1 = &x1[..kc];
    let x2 = &x2[..kc];
    let x3 = &x3[..kc];
    let bp = &bp[..kc * 8];
    for (kk, b_chunk) in bp.chunks_exact(8).enumerate() {
        let b: &[f32; 8] = b_chunk.try_into().unwrap();
        let a0 = x0[kk];
        let a1 = x1[kk];
        let a2 = x2[kk];
        let a3 = x3[kk];
        for j in 0..8 {
            let bv = b[j];
            acc0[j] += a0 * bv;
            acc1[j] += a1 * bv;
            acc2[j] += a2 * bv;
            acc3[j] += a3 * bv;
        }
    }
    [acc0, acc1, acc2, acc3]
}

/// Tail micro-kernel for `mr in 1..=3` rows with register-resident accumulators.
#[inline(always)]
fn kernel_1to3x8(
    x: &[f32],
    k_stride: usize,
    mr: usize,
    bp: &[f32],
    kc: usize,
    acc: &mut [[f32; 8]; 3],
) {
    let bp = &bp[..kc * 8];
    match mr {
        1 => {
            let x0 = &x[..kc];
            let mut a0 = acc[0];
            for (kk, b_chunk) in bp.chunks_exact(8).enumerate() {
                let b: &[f32; 8] = b_chunk.try_into().unwrap();
                let v0 = x0[kk];
                for j in 0..8 {
                    a0[j] += v0 * b[j];
                }
            }
            acc[0] = a0;
        }
        2 => {
            let x0 = &x[..kc];
            let x1 = &x[k_stride..k_stride + kc];
            let mut a0 = acc[0];
            let mut a1 = acc[1];
            for (kk, b_chunk) in bp.chunks_exact(8).enumerate() {
                let b: &[f32; 8] = b_chunk.try_into().unwrap();
                let v0 = x0[kk];
                let v1 = x1[kk];
                for j in 0..8 {
                    let bv = b[j];
                    a0[j] += v0 * bv;
                    a1[j] += v1 * bv;
                }
            }
            acc[0] = a0;
            acc[1] = a1;
        }
        3 => {
            let x0 = &x[..kc];
            let x1 = &x[k_stride..k_stride + kc];
            let x2 = &x[2 * k_stride..2 * k_stride + kc];
            let mut a0 = acc[0];
            let mut a1 = acc[1];
            let mut a2 = acc[2];
            for (kk, b_chunk) in bp.chunks_exact(8).enumerate() {
                let b: &[f32; 8] = b_chunk.try_into().unwrap();
                let v0 = x0[kk];
                let v1 = x1[kk];
                let v2 = x2[kk];
                for j in 0..8 {
                    let bv = b[j];
                    a0[j] += v0 * bv;
                    a1[j] += v1 * bv;
                    a2[j] += v2 * bv;
                }
            }
            acc[0] = a0;
            acc[1] = a1;
            acc[2] = a2;
        }
        _ => unreachable!(),
    }
}

/// Pre-pack row-major `[n, k_in]` f32 weights into `[n.div_ceil(8), k_pad, 8]` f16 strips.
pub fn pack_f32_to_f16_nr8(src_nk: &[f32], n: usize, k_in: usize, k_pad: usize) -> Vec<u16> {
    let n_strips = n.div_ceil(8);
    let mut out = vec![0u16; n_strips * k_pad * 8];
    out.par_chunks_mut(k_pad * 8)
        .enumerate()
        .for_each(|(cs, strip)| {
            let c0 = cs * 8;
            let valid = (n - c0).min(8);
            for j in 0..valid {
                let row = &src_nk[(c0 + j) * k_in..(c0 + j) * k_in + k_in];
                for kk in 0..k_in {
                    strip[kk * 8 + j] = crate::nn::f32_to_f16(row[kk]);
                }
            }
        });
    out
}

/// Pre-pack `[n, k]` (or `[k, n]` when `transposed_w`) f32 weights into `[n.div_ceil(8), k, 8]`.
pub fn pack_f32_nr8(w: &[f32], n: usize, k: usize, transposed_w: bool) -> Vec<f32> {
    let n_strips = n.div_ceil(8);
    let mut out = vec![0.0f32; n_strips * k * 8];
    out.par_chunks_mut(k * 8)
        .enumerate()
        .for_each(|(cs, strip)| {
            let c0 = cs * 8;
            let valid = (n - c0).min(8);
            if transposed_w {
                for kk in 0..k {
                    let src = &w[kk * n + c0..kk * n + c0 + valid];
                    let dst = &mut strip[kk * 8..kk * 8 + 8];
                    dst[..valid].copy_from_slice(src);
                    if valid < 8 {
                        dst[valid..].fill(0.0);
                    }
                }
            } else {
                for j in 0..valid {
                    let src = &w[(c0 + j) * k..(c0 + j + 1) * k];
                    for kk in 0..k {
                        strip[kk * 8 + j] = src[kk];
                    }
                }
                if valid < 8 {
                    for kk in 0..k {
                        strip[kk * 8 + valid..kk * 8 + 8].fill(0.0);
                    }
                }
            }
        });
    out
}

/// Pack one `KC` panel of row-major `[n, k]` f16 weights into `[n.div_ceil(8), kc, 8]` f32 strips.
#[inline]
fn pack_strip_rm_f16(
    w_f16: &[u16],
    n: usize,
    k: usize,
    c0: usize,
    k0: usize,
    kc: usize,
    dst: &mut [f32],
    lut: &[f32; 65536],
) {
    let valid = (n - c0).min(8);
    if valid == 8 {
        for j in 0..8 {
            let row = &w_f16[(c0 + j) * k + k0..(c0 + j) * k + k0 + kc];
            for (kk, &wv) in row.iter().enumerate() {
                dst[kk * 8 + j] = lut[wv as usize];
            }
        }
    } else {
        for j in 0..valid {
            let row = &w_f16[(c0 + j) * k + k0..(c0 + j) * k + k0 + kc];
            for (kk, &wv) in row.iter().enumerate() {
                dst[kk * 8 + j] = lut[wv as usize];
            }
        }
        for kk in 0..kc {
            dst[kk * 8 + valid..kk * 8 + 8].fill(0.0);
        }
    }
}

/// High-performance `f16` linear using load-time pre-packed `[n.div_ceil(8), k, 8]` strips.
#[allow(clippy::too_many_arguments)]
pub fn linear_f16_packed8(
    x: &[f32],
    w_packed: &[u16],
    bias: &[f32],
    m: usize,
    n: usize,
    k: usize,
    out_stride: usize,
    y: &mut [f32],
    epilogue: Epilogue<'_>,
) {
    if m == 0 || n == 0 {
        return;
    }
    let n_strips = n.div_ceil(8);
    debug_assert!(out_stride >= n);
    debug_assert!(x.len() >= m * k);
    debug_assert!(w_packed.len() >= n_strips * k * 8);
    debug_assert!(bias.len() >= n);
    debug_assert!(y.len() >= m * out_stride);

    let lut = f16_lut();
    let y = &mut y[..m * out_stride];

    if m == 1 {
        let x0 = &x[..k];
        let run_strip = |cs: usize, dst: &mut [f32]| {
            let c0 = cs * 8;
            let valid = (n - c0).min(8);
            let strip = &w_packed[cs * k * 8..(cs + 1) * k * 8];
            let mut acc = [0.0f32; 8];
            for (kk, chunk) in strip.chunks_exact(8).enumerate() {
                let xv = x0[kk];
                for j in 0..8 {
                    acc[j] += xv * lut[chunk[j] as usize];
                }
            }
            for j in 0..valid {
                apply_epilogue(&mut dst[j], acc[j] + bias[c0 + j], c0 + j, epilogue);
            }
        };
        if n_strips * k * 8 < 16_384 {
            for cs in 0..n_strips {
                let c0 = cs * 8;
                let valid = (n - c0).min(8);
                run_strip(cs, &mut y[c0..c0 + valid]);
            }
        } else {
            let strips_per_chunk = (n_strips / (rayon::current_num_threads() * 4)).clamp(1, 32);
            let chunk_cols = strips_per_chunk * 8;
            y[..n]
                .par_chunks_mut(chunk_cols)
                .enumerate()
                .for_each(|(ci, out)| {
                    let s0 = ci * strips_per_chunk;
                    let cnt = out.len().div_ceil(8);
                    for s in 0..cnt {
                        let off = s * 8;
                        let len = (out.len() - off).min(8);
                        run_strip(s0 + s, &mut out[off..off + len]);
                    }
                });
        }
        zero_tail(y, n, out_stride, epilogue);
        return;
    }

    const KC: usize = 256;
    if m < 48 && n_strips >= 16 {
        let mut tmp = vec![0.0f32; n_strips * m * 8];
        tmp.par_chunks_mut(m * 8)
            .enumerate()
            .for_each(|(cs, out)| {
                let mut bp = [0.0f32; KC * 8];
                let strip_base = cs * k * 8;
                for (step, k0) in (0..k).step_by(KC).enumerate() {
                    let kc = (k - k0).min(KC);
                    let first = step == 0;
                    let bp_slice = &mut bp[..kc * 8];
                    widen_f16_seq(
                        &w_packed[strip_base + k0 * 8..strip_base + (k0 + kc) * 8],
                        bp_slice,
                        lut,
                    );
                    let mut r0 = 0usize;
                    while r0 + 4 <= m {
                        let (a0, a1, a2, a3) = if first {
                            ([0.0f32; 8], [0.0f32; 8], [0.0f32; 8], [0.0f32; 8])
                        } else {
                            (
                                out[r0 * 8..r0 * 8 + 8].try_into().unwrap(),
                                out[(r0 + 1) * 8..(r0 + 1) * 8 + 8].try_into().unwrap(),
                                out[(r0 + 2) * 8..(r0 + 2) * 8 + 8].try_into().unwrap(),
                                out[(r0 + 3) * 8..(r0 + 3) * 8 + 8].try_into().unwrap(),
                            )
                        };
                        let res = kernel_4x8(
                            &x[r0 * k + k0..],
                            &x[(r0 + 1) * k + k0..],
                            &x[(r0 + 2) * k + k0..],
                            &x[(r0 + 3) * k + k0..],
                            bp_slice,
                            kc,
                            a0,
                            a1,
                            a2,
                            a3,
                        );
                        for t in 0..4 {
                            out[(r0 + t) * 8..(r0 + t) * 8 + 8].copy_from_slice(&res[t]);
                        }
                        r0 += 4;
                    }
                    let rem = m - r0;
                    if rem > 0 {
                        let mut acc = [[0.0f32; 8]; 3];
                        if !first {
                            for t in 0..rem {
                                acc[t].copy_from_slice(&out[(r0 + t) * 8..(r0 + t) * 8 + 8]);
                            }
                        }
                        kernel_1to3x8(&x[r0 * k + k0..], k, rem, bp_slice, kc, &mut acc);
                        for t in 0..rem {
                            out[(r0 + t) * 8..(r0 + t) * 8 + 8].copy_from_slice(&acc[t]);
                        }
                    }
                }
            });
        scatter_strips_epilogue(&tmp, bias, m, n, n_strips, out_stride, y, epilogue);
        return;
    }

    // L2-panel row-parallel path (`m >= 48` or narrow `n`).
    let single_panel = k <= KC;
    let n_pad8 = n_strips * 8;
    let mut b_panel = vec![0.0f32; n_strips * KC.min(k) * 8];
    let use_acc_buf = !single_panel && !matches!(epilogue, Epilogue::Store | Epilogue::AddResidual);
    let mut acc_buf = if use_acc_buf {
        vec![0.0f32; m * n_pad8]
    } else {
        Vec::new()
    };

    for (step, k0) in (0..k).step_by(KC).enumerate() {
        let kc = (k - k0).min(KC);
        let first = step == 0;
        let last = k0 + kc == k;
        let bp_all = &mut b_panel[..n_strips * kc * 8];

        if n_strips * kc * 8 < 16_384 {
            for cs in 0..n_strips {
                let src = &w_packed[(cs * k + k0) * 8..(cs * k + k0 + kc) * 8];
                widen_f16_seq(src, &mut bp_all[cs * kc * 8..(cs + 1) * kc * 8], lut);
            }
        } else {
            bp_all
                .par_chunks_mut(kc * 8)
                .enumerate()
                .for_each(|(cs, dst)| {
                    let src = &w_packed[(cs * k + k0) * 8..(cs * k + k0 + kc) * 8];
                    widen_f16_seq(src, dst, lut);
                });
        }

        if use_acc_buf {
            acc_buf
                .par_chunks_mut(4 * n_pad8)
                .enumerate()
                .for_each(|(bi, block)| {
                    let r0 = bi * 4;
                    let mr = block.len() / n_pad8;
                    let x_sub = &x[r0 * k + k0..];
                    for cs in 0..n_strips {
                        let c0 = cs * 8;
                        let bp_strip = &bp_all[cs * kc * 8..(cs + 1) * kc * 8];
                        if mr == 4 {
                            let (a0, a1, a2, a3) = if first {
                                ([0.0f32; 8], [0.0f32; 8], [0.0f32; 8], [0.0f32; 8])
                            } else {
                                (
                                    block[c0..c0 + 8].try_into().unwrap(),
                                    block[n_pad8 + c0..n_pad8 + c0 + 8].try_into().unwrap(),
                                    block[2 * n_pad8 + c0..2 * n_pad8 + c0 + 8].try_into().unwrap(),
                                    block[3 * n_pad8 + c0..3 * n_pad8 + c0 + 8].try_into().unwrap(),
                                )
                            };
                            let res = kernel_4x8(
                                x_sub,
                                &x_sub[k..],
                                &x_sub[2 * k..],
                                &x_sub[3 * k..],
                                bp_strip,
                                kc,
                                a0,
                                a1,
                                a2,
                                a3,
                            );
                            for t in 0..4 {
                                block[t * n_pad8 + c0..t * n_pad8 + c0 + 8].copy_from_slice(&res[t]);
                            }
                        } else {
                            let mut acc = [[0.0f32; 8]; 3];
                            if !first {
                                for t in 0..mr {
                                    acc[t].copy_from_slice(&block[t * n_pad8 + c0..t * n_pad8 + c0 + 8]);
                                }
                            }
                            kernel_1to3x8(x_sub, k, mr, bp_strip, kc, &mut acc);
                            for t in 0..mr {
                                block[t * n_pad8 + c0..t * n_pad8 + c0 + 8].copy_from_slice(&acc[t]);
                            }
                        }
                    }
                });
            if last {
                y.par_chunks_mut(out_stride)
                    .enumerate()
                    .for_each(|(r, row_out)| {
                        let src = &acc_buf[r * n_pad8..r * n_pad8 + n];
                        let row_base = r * out_stride;
                        for c in 0..n {
                            apply_epilogue(&mut row_out[c], src[c] + bias[c], row_base + c, epilogue);
                        }
                        zero_tail(row_out, n, out_stride, epilogue);
                    });
            }
        } else {
            let seed_bias = first;
            let add_into = !first || matches!(epilogue, Epilogue::AddResidual);
            let fused_last = last && !matches!(epilogue, Epilogue::Store | Epilogue::AddResidual);
            y.par_chunks_mut(4 * out_stride)
                .enumerate()
                .for_each(|(bi, block)| {
                    let r0 = bi * 4;
                    let mr = block.len() / out_stride;
                    let x_sub = &x[r0 * k + k0..];
                    for cs in 0..n_strips {
                        let c0 = cs * 8;
                        let valid = (n - c0).min(8);
                        let bp_strip = &bp_all[cs * kc * 8..(cs + 1) * kc * 8];
                        if mr == 4 {
                            let mut acc = [[0.0f32; 8]; 4];
                            if add_into {
                                for t in 0..4 {
                                    acc[t][..valid].copy_from_slice(
                                        &block[t * out_stride + c0..t * out_stride + c0 + valid],
                                    );
                                }
                            }
                            if seed_bias {
                                let bslice = &bias[c0..c0 + valid];
                                for t in 0..4 {
                                    for j in 0..valid {
                                        acc[t][j] += bslice[j];
                                    }
                                }
                            }
                            let res = kernel_4x8(
                                x_sub,
                                &x_sub[k..],
                                &x_sub[2 * k..],
                                &x_sub[3 * k..],
                                bp_strip,
                                kc,
                                acc[0],
                                acc[1],
                                acc[2],
                                acc[3],
                            );
                            if fused_last {
                                for t in 0..4 {
                                    let row_base = (r0 + t) * out_stride;
                                    let dst = &mut block[t * out_stride + c0..t * out_stride + c0 + valid];
                                    for j in 0..valid {
                                        apply_epilogue(&mut dst[j], res[t][j], row_base + c0 + j, epilogue);
                                    }
                                }
                            } else {
                                for t in 0..4 {
                                    block[t * out_stride + c0..t * out_stride + c0 + valid]
                                        .copy_from_slice(&res[t][..valid]);
                                }
                            }
                        } else {
                            let mut acc = [[0.0f32; 8]; 3];
                            if add_into {
                                for t in 0..mr {
                                    acc[t][..valid].copy_from_slice(
                                        &block[t * out_stride + c0..t * out_stride + c0 + valid],
                                    );
                                }
                            }
                            if seed_bias {
                                let bslice = &bias[c0..c0 + valid];
                                for t in 0..mr {
                                    for j in 0..valid {
                                        acc[t][j] += bslice[j];
                                    }
                                }
                            }
                            kernel_1to3x8(x_sub, k, mr, bp_strip, kc, &mut acc);
                            if fused_last {
                                for t in 0..mr {
                                    let row_base = (r0 + t) * out_stride;
                                    let dst = &mut block[t * out_stride + c0..t * out_stride + c0 + valid];
                                    for j in 0..valid {
                                        apply_epilogue(&mut dst[j], acc[t][j], row_base + c0 + j, epilogue);
                                    }
                                }
                            } else {
                                for t in 0..mr {
                                    block[t * out_stride + c0..t * out_stride + c0 + valid]
                                        .copy_from_slice(&acc[t][..valid]);
                                }
                            }
                        }
                    }
                    if last && !matches!(epilogue, Epilogue::AddResidual) && out_stride > n {
                        for t in 0..mr {
                            block[t * out_stride + n..(t + 1) * out_stride].fill(0.0);
                        }
                    }
                });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn scatter_strips_epilogue(
    tmp: &[f32],
    bias: &[f32],
    m: usize,
    n: usize,
    n_strips: usize,
    out_stride: usize,
    y: &mut [f32],
    epilogue: Epilogue<'_>,
) {
    for r in 0..m {
        let row_out = &mut y[r * out_stride..(r + 1) * out_stride];
        let row_base = r * out_stride;
        for cs in 0..n_strips {
            let c0 = cs * 8;
            let valid = (n - c0).min(8);
            let src = &tmp[cs * m * 8 + r * 8..cs * m * 8 + r * 8 + valid];
            for j in 0..valid {
                let col = c0 + j;
                apply_epilogue(&mut row_out[col], src[j] + bias[col], row_base + col, epilogue);
            }
        }
        zero_tail(row_out, n, out_stride, epilogue);
    }
}

/// High-performance row-major `f16` linear (`[n, k]` weights) with f32 activations/accumulation:
/// `y[m, out_stride] = epilogue(x[m, k] @ w_f16[n, k]^T + bias[n])`.
pub fn linear_f16(
    x: &[f32],
    w_f16: &[u16],
    bias: &[f32],
    m: usize,
    n: usize,
    k: usize,
    out_stride: usize,
    y: &mut [f32],
    epilogue: Epilogue<'_>,
) {
    if m == 0 || n == 0 {
        return;
    }
    debug_assert!(out_stride >= n);
    debug_assert!(x.len() >= m * k);
    debug_assert!(w_f16.len() >= n * k);
    debug_assert!(bias.len() >= n);
    debug_assert!(y.len() >= m * out_stride);

    let lut = f16_lut();
    let y = &mut y[..m * out_stride];

    if m == 1 {
        gemv_f16_m1(&x[..k], w_f16, bias, n, k, out_stride, y, epilogue, lut);
        return;
    }
    if m <= 4 {
        gemv_f16_small_m(x, w_f16, bias, m, n, k, out_stride, y, epilogue, lut);
        return;
    }
    if m < 48 && n >= 128 {
        gemm_f16_rm_col_parallel(x, w_f16, bias, m, n, k, out_stride, y, epilogue, lut);
        return;
    }
    gemm_f16_rm_row_parallel(x, w_f16, bias, m, n, k, out_stride, y, epilogue, lut);
}

#[inline]
fn dot_f16_row(w: &[u16], x: &[f32], lut: &[f32; 65536]) -> f32 {
    let k = x.len();
    let chunks = k / 4;
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    for i in 0..chunks {
        let j = i * 4;
        a0 += lut[w[j] as usize] * x[j];
        a1 += lut[w[j + 1] as usize] * x[j + 1];
        a2 += lut[w[j + 2] as usize] * x[j + 2];
        a3 += lut[w[j + 3] as usize] * x[j + 3];
    }
    let mut s = (a0 + a1) + (a2 + a3);
    for j in chunks * 4..k {
        s += lut[w[j] as usize] * x[j];
    }
    s
}

#[inline]
fn dot_f16_4rows(
    w0: &[u16],
    w1: &[u16],
    w2: &[u16],
    w3: &[u16],
    x: &[f32],
    lut: &[f32; 65536],
) -> [f32; 4] {
    let k = x.len();
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let mut b0 = 0.0f32;
    let mut b1 = 0.0f32;
    let mut b2 = 0.0f32;
    let mut b3 = 0.0f32;
    let chunks = k / 2;
    for i in 0..chunks {
        let j = i * 2;
        let x0 = x[j];
        let x1 = x[j + 1];
        a0 += lut[w0[j] as usize] * x0;
        b0 += lut[w0[j + 1] as usize] * x1;
        a1 += lut[w1[j] as usize] * x0;
        b1 += lut[w1[j + 1] as usize] * x1;
        a2 += lut[w2[j] as usize] * x0;
        b2 += lut[w2[j + 1] as usize] * x1;
        a3 += lut[w3[j] as usize] * x0;
        b3 += lut[w3[j + 1] as usize] * x1;
    }
    if chunks * 2 < k {
        let j = chunks * 2;
        let xv = x[j];
        a0 += lut[w0[j] as usize] * xv;
        a1 += lut[w1[j] as usize] * xv;
        a2 += lut[w2[j] as usize] * xv;
        a3 += lut[w3[j] as usize] * xv;
    }
    [a0 + b0, a1 + b1, a2 + b2, a3 + b3]
}

#[allow(clippy::too_many_arguments)]
fn gemv_f16_m1(
    x: &[f32],
    w_f16: &[u16],
    bias: &[f32],
    n: usize,
    k: usize,
    out_stride: usize,
    y: &mut [f32],
    epilogue: Epilogue<'_>,
    lut: &[f32; 65536],
) {
    let run_chunk = |c0: usize, out: &mut [f32]| {
        let len = out.len().min(n.saturating_sub(c0));
        let mut j = 0usize;
        while j + 4 <= len {
            let col = c0 + j;
            let s = dot_f16_4rows(
                &w_f16[col * k..(col + 1) * k],
                &w_f16[(col + 1) * k..(col + 2) * k],
                &w_f16[(col + 2) * k..(col + 3) * k],
                &w_f16[(col + 3) * k..(col + 4) * k],
                x,
                lut,
            );
            for t in 0..4 {
                apply_epilogue(&mut out[j + t], s[t] + bias[col + t], col + t, epilogue);
            }
            j += 4;
        }
        while j < len {
            let col = c0 + j;
            let s = dot_f16_row(&w_f16[col * k..(col + 1) * k], x, lut) + bias[col];
            apply_epilogue(&mut out[j], s, col, epilogue);
            j += 1;
        }
    };

    if n * k < 16_384 {
        run_chunk(0, &mut y[..n]);
    } else {
        let chunk = (n / (rayon::current_num_threads() * 4))
            .clamp(32, 256)
            .div_ceil(4)
            * 4;
        y[..n].par_chunks_mut(chunk).enumerate().for_each(|(ci, out)| {
            run_chunk(ci * chunk, out);
        });
    }
    zero_tail(y, n, out_stride, epilogue);
}

#[allow(clippy::too_many_arguments)]
fn gemv_f16_small_m(
    x: &[f32],
    w_f16: &[u16],
    bias: &[f32],
    m: usize,
    n: usize,
    k: usize,
    out_stride: usize,
    y: &mut [f32],
    epilogue: Epilogue<'_>,
    lut: &[f32; 65536],
) {
    let cols = (n / (rayon::current_num_threads() * 4))
        .clamp(16, 128)
        .div_ceil(4)
        * 4;
    let chunks = n.div_ceil(cols);
    let mut tmp = vec![0.0f32; chunks * m * cols];
    let compute_chunk = |ci: usize, buf: &mut [f32]| {
        let c0 = ci * cols;
        let len = (n - c0).min(cols);
        let mut off = 0usize;
        // Process 4 output columns at once so `x` rows stay in registers across all 4 weights.
        while off + 4 <= len {
            let col = c0 + off;
            let w0 = &w_f16[col * k..(col + 1) * k];
            let w1 = &w_f16[(col + 1) * k..(col + 2) * k];
            let w2 = &w_f16[(col + 2) * k..(col + 3) * k];
            let w3 = &w_f16[(col + 3) * k..(col + 4) * k];
            match m {
                2 => {
                    let x0 = &x[..k];
                    let x1 = &x[k..2 * k];
                    let mut a0 = [0.0f32; 4];
                    let mut a1 = [0.0f32; 4];
                    for kk in 0..k {
                        let r0 = x0[kk];
                        let r1 = x1[kk];
                        let v0 = lut[w0[kk] as usize];
                        let v1 = lut[w1[kk] as usize];
                        let v2 = lut[w2[kk] as usize];
                        let v3 = lut[w3[kk] as usize];
                        a0[0] += r0 * v0;
                        a0[1] += r0 * v1;
                        a0[2] += r0 * v2;
                        a0[3] += r0 * v3;
                        a1[0] += r1 * v0;
                        a1[1] += r1 * v1;
                        a1[2] += r1 * v2;
                        a1[3] += r1 * v3;
                    }
                    for t in 0..4 {
                        let b = bias[col + t];
                        buf[off + t] = a0[t] + b;
                        buf[cols + off + t] = a1[t] + b;
                    }
                }
                3 => {
                    let x0 = &x[..k];
                    let x1 = &x[k..2 * k];
                    let x2 = &x[2 * k..3 * k];
                    let mut a0 = [0.0f32; 4];
                    let mut a1 = [0.0f32; 4];
                    let mut a2 = [0.0f32; 4];
                    for kk in 0..k {
                        let r0 = x0[kk];
                        let r1 = x1[kk];
                        let r2 = x2[kk];
                        let v0 = lut[w0[kk] as usize];
                        let v1 = lut[w1[kk] as usize];
                        let v2 = lut[w2[kk] as usize];
                        let v3 = lut[w3[kk] as usize];
                        a0[0] += r0 * v0;
                        a0[1] += r0 * v1;
                        a0[2] += r0 * v2;
                        a0[3] += r0 * v3;
                        a1[0] += r1 * v0;
                        a1[1] += r1 * v1;
                        a1[2] += r1 * v2;
                        a1[3] += r1 * v3;
                        a2[0] += r2 * v0;
                        a2[1] += r2 * v1;
                        a2[2] += r2 * v2;
                        a2[3] += r2 * v3;
                    }
                    for t in 0..4 {
                        let b = bias[col + t];
                        buf[off + t] = a0[t] + b;
                        buf[cols + off + t] = a1[t] + b;
                        buf[2 * cols + off + t] = a2[t] + b;
                    }
                }
                _ => {
                    let x0 = &x[..k];
                    let x1 = &x[k..2 * k];
                    let x2 = &x[2 * k..3 * k];
                    let x3 = &x[3 * k..4 * k];
                    let mut a0 = [0.0f32; 4];
                    let mut a1 = [0.0f32; 4];
                    let mut a2 = [0.0f32; 4];
                    let mut a3 = [0.0f32; 4];
                    for kk in 0..k {
                        let r0 = x0[kk];
                        let r1 = x1[kk];
                        let r2 = x2[kk];
                        let r3 = x3[kk];
                        let v0 = lut[w0[kk] as usize];
                        let v1 = lut[w1[kk] as usize];
                        let v2 = lut[w2[kk] as usize];
                        let v3 = lut[w3[kk] as usize];
                        a0[0] += r0 * v0;
                        a0[1] += r0 * v1;
                        a0[2] += r0 * v2;
                        a0[3] += r0 * v3;
                        a1[0] += r1 * v0;
                        a1[1] += r1 * v1;
                        a1[2] += r1 * v2;
                        a1[3] += r1 * v3;
                        a2[0] += r2 * v0;
                        a2[1] += r2 * v1;
                        a2[2] += r2 * v2;
                        a2[3] += r2 * v3;
                        a3[0] += r3 * v0;
                        a3[1] += r3 * v1;
                        a3[2] += r3 * v2;
                        a3[3] += r3 * v3;
                    }
                    for t in 0..4 {
                        let b = bias[col + t];
                        buf[off + t] = a0[t] + b;
                        buf[cols + off + t] = a1[t] + b;
                        buf[2 * cols + off + t] = a2[t] + b;
                        buf[3 * cols + off + t] = a3[t] + b;
                    }
                }
            }
            off += 4;
        }
        while off < len {
            let col = c0 + off;
            let wrow = &w_f16[col * k..(col + 1) * k];
            let b = bias[col];
            for r in 0..m {
                buf[r * cols + off] = dot_f16_row(wrow, &x[r * k..(r + 1) * k], lut) + b;
            }
            off += 1;
        }
    };

    if n * k < 32_768 {
        for (ci, buf) in tmp.chunks_mut(m * cols).enumerate() {
            compute_chunk(ci, buf);
        }
    } else {
        tmp.par_chunks_mut(m * cols)
            .enumerate()
            .for_each(|(ci, buf)| compute_chunk(ci, buf));
    }

    for r in 0..m {
        let row_out = &mut y[r * out_stride..(r + 1) * out_stride];
        let row_base = r * out_stride;
        for ci in 0..chunks {
            let c0 = ci * cols;
            let len = (n - c0).min(cols);
            let src = &tmp[ci * m * cols + r * cols..ci * m * cols + r * cols + len];
            for off in 0..len {
                let col = c0 + off;
                apply_epilogue(&mut row_out[col], src[off], row_base + col, epilogue);
            }
        }
        zero_tail(row_out, n, out_stride, epilogue);
    }
}

/// Column-strip-parallel row-major `f16` GEMM for `5 <= m < 48` and wide `n`.
#[allow(clippy::too_many_arguments)]
fn gemm_f16_rm_col_parallel(
    x: &[f32],
    w_f16: &[u16],
    bias: &[f32],
    m: usize,
    n: usize,
    k: usize,
    out_stride: usize,
    y: &mut [f32],
    epilogue: Epilogue<'_>,
    lut: &[f32; 65536],
) {
    const KC: usize = 256;
    let n_strips = n.div_ceil(8);
    let mut tmp = vec![0.0f32; n_strips * m * 8];
    tmp.par_chunks_mut(m * 8)
        .enumerate()
        .for_each(|(cs, out)| {
            let c0 = cs * 8;
            let mut bp = [0.0f32; KC * 8];
            for (step, k0) in (0..k).step_by(KC).enumerate() {
                let kc = (k - k0).min(KC);
                let first = step == 0;
                let bp_slice = &mut bp[..kc * 8];
                pack_strip_rm_f16(w_f16, n, k, c0, k0, kc, bp_slice, lut);
                let mut r0 = 0usize;
                while r0 + 4 <= m {
                    let (a0, a1, a2, a3) = if first {
                        ([0.0f32; 8], [0.0f32; 8], [0.0f32; 8], [0.0f32; 8])
                    } else {
                        (
                            out[r0 * 8..r0 * 8 + 8].try_into().unwrap(),
                            out[(r0 + 1) * 8..(r0 + 1) * 8 + 8].try_into().unwrap(),
                            out[(r0 + 2) * 8..(r0 + 2) * 8 + 8].try_into().unwrap(),
                            out[(r0 + 3) * 8..(r0 + 3) * 8 + 8].try_into().unwrap(),
                        )
                    };
                    let res = kernel_4x8(
                        &x[r0 * k + k0..],
                        &x[(r0 + 1) * k + k0..],
                        &x[(r0 + 2) * k + k0..],
                        &x[(r0 + 3) * k + k0..],
                        bp_slice,
                        kc,
                        a0,
                        a1,
                        a2,
                        a3,
                    );
                    for t in 0..4 {
                        out[(r0 + t) * 8..(r0 + t) * 8 + 8].copy_from_slice(&res[t]);
                    }
                    r0 += 4;
                }
                let rem = m - r0;
                if rem > 0 {
                    let mut acc = [[0.0f32; 8]; 3];
                    if !first {
                        for t in 0..rem {
                            acc[t].copy_from_slice(&out[(r0 + t) * 8..(r0 + t) * 8 + 8]);
                        }
                    }
                    kernel_1to3x8(&x[r0 * k + k0..], k, rem, bp_slice, kc, &mut acc);
                    for t in 0..rem {
                        out[(r0 + t) * 8..(r0 + t) * 8 + 8].copy_from_slice(&acc[t]);
                    }
                }
            }
        });
    scatter_strips_epilogue(&tmp, bias, m, n, n_strips, out_stride, y, epilogue);
}

/// Row-parallel row-major `f16` GEMM packing each `KC` strip sequentially.
#[allow(clippy::too_many_arguments)]
fn gemm_f16_rm_row_parallel(
    x: &[f32],
    w_f16: &[u16],
    bias: &[f32],
    m: usize,
    n: usize,
    k: usize,
    out_stride: usize,
    y: &mut [f32],
    epilogue: Epilogue<'_>,
    lut: &[f32; 65536],
) {
    const KC: usize = 256;
    let n_strips = n.div_ceil(8);
    let n_pad8 = n_strips * 8;
    let single_panel = k <= KC;
    let mut b_panel = vec![0.0f32; n_strips * KC.min(k) * 8];
    let use_acc_buf = !single_panel && !matches!(epilogue, Epilogue::Store | Epilogue::AddResidual);
    let mut acc_buf = if use_acc_buf {
        vec![0.0f32; m * n_pad8]
    } else {
        Vec::new()
    };

    for (step, k0) in (0..k).step_by(KC).enumerate() {
        let kc = (k - k0).min(KC);
        let first = step == 0;
        let last = k0 + kc == k;
        let bp_all = &mut b_panel[..n_strips * kc * 8];

        if n_strips * kc * 8 < 16_384 {
            for cs in 0..n_strips {
                pack_strip_rm_f16(
                    w_f16,
                    n,
                    k,
                    cs * 8,
                    k0,
                    kc,
                    &mut bp_all[cs * kc * 8..(cs + 1) * kc * 8],
                    lut,
                );
            }
        } else {
            bp_all
                .par_chunks_mut(kc * 8)
                .enumerate()
                .for_each(|(cs, dst)| {
                    pack_strip_rm_f16(w_f16, n, k, cs * 8, k0, kc, dst, lut);
                });
        }

        if use_acc_buf {
            acc_buf
                .par_chunks_mut(4 * n_pad8)
                .enumerate()
                .for_each(|(bi, block)| {
                    let r0 = bi * 4;
                    let mr = block.len() / n_pad8;
                    let x_sub = &x[r0 * k + k0..];
                    for cs in 0..n_strips {
                        let c0 = cs * 8;
                        let bp_strip = &bp_all[cs * kc * 8..(cs + 1) * kc * 8];
                        if mr == 4 {
                            let (a0, a1, a2, a3) = if first {
                                ([0.0f32; 8], [0.0f32; 8], [0.0f32; 8], [0.0f32; 8])
                            } else {
                                (
                                    block[c0..c0 + 8].try_into().unwrap(),
                                    block[n_pad8 + c0..n_pad8 + c0 + 8].try_into().unwrap(),
                                    block[2 * n_pad8 + c0..2 * n_pad8 + c0 + 8].try_into().unwrap(),
                                    block[3 * n_pad8 + c0..3 * n_pad8 + c0 + 8].try_into().unwrap(),
                                )
                            };
                            let res = kernel_4x8(
                                x_sub,
                                &x_sub[k..],
                                &x_sub[2 * k..],
                                &x_sub[3 * k..],
                                bp_strip,
                                kc,
                                a0,
                                a1,
                                a2,
                                a3,
                            );
                            for t in 0..4 {
                                block[t * n_pad8 + c0..t * n_pad8 + c0 + 8].copy_from_slice(&res[t]);
                            }
                        } else {
                            let mut acc = [[0.0f32; 8]; 3];
                            if !first {
                                for t in 0..mr {
                                    acc[t].copy_from_slice(&block[t * n_pad8 + c0..t * n_pad8 + c0 + 8]);
                                }
                            }
                            kernel_1to3x8(x_sub, k, mr, bp_strip, kc, &mut acc);
                            for t in 0..mr {
                                block[t * n_pad8 + c0..t * n_pad8 + c0 + 8].copy_from_slice(&acc[t]);
                            }
                        }
                    }
                });
            if last {
                y.par_chunks_mut(out_stride)
                    .enumerate()
                    .for_each(|(r, row_out)| {
                        let src = &acc_buf[r * n_pad8..r * n_pad8 + n];
                        let row_base = r * out_stride;
                        for c in 0..n {
                            apply_epilogue(&mut row_out[c], src[c] + bias[c], row_base + c, epilogue);
                        }
                        zero_tail(row_out, n, out_stride, epilogue);
                    });
            }
        } else {
            let seed_bias = first;
            let add_into = !first || matches!(epilogue, Epilogue::AddResidual);
            let fused_last = last && !matches!(epilogue, Epilogue::Store | Epilogue::AddResidual);
            y.par_chunks_mut(4 * out_stride)
                .enumerate()
                .for_each(|(bi, block)| {
                    let r0 = bi * 4;
                    let mr = block.len() / out_stride;
                    let x_sub = &x[r0 * k + k0..];
                    for cs in 0..n_strips {
                        let c0 = cs * 8;
                        let valid = (n - c0).min(8);
                        let bp_strip = &bp_all[cs * kc * 8..(cs + 1) * kc * 8];
                        if mr == 4 {
                            let mut acc = [[0.0f32; 8]; 4];
                            if add_into {
                                for t in 0..4 {
                                    acc[t][..valid].copy_from_slice(
                                        &block[t * out_stride + c0..t * out_stride + c0 + valid],
                                    );
                                }
                            }
                            if seed_bias {
                                let bslice = &bias[c0..c0 + valid];
                                for t in 0..4 {
                                    for j in 0..valid {
                                        acc[t][j] += bslice[j];
                                    }
                                }
                            }
                            let res = kernel_4x8(
                                x_sub,
                                &x_sub[k..],
                                &x_sub[2 * k..],
                                &x_sub[3 * k..],
                                bp_strip,
                                kc,
                                acc[0],
                                acc[1],
                                acc[2],
                                acc[3],
                            );
                            if fused_last {
                                for t in 0..4 {
                                    let row_base = (r0 + t) * out_stride;
                                    let dst = &mut block[t * out_stride + c0..t * out_stride + c0 + valid];
                                    for j in 0..valid {
                                        apply_epilogue(&mut dst[j], res[t][j], row_base + c0 + j, epilogue);
                                    }
                                }
                            } else {
                                for t in 0..4 {
                                    block[t * out_stride + c0..t * out_stride + c0 + valid]
                                        .copy_from_slice(&res[t][..valid]);
                                }
                            }
                        } else {
                            let mut acc = [[0.0f32; 8]; 3];
                            if add_into {
                                for t in 0..mr {
                                    acc[t][..valid].copy_from_slice(
                                        &block[t * out_stride + c0..t * out_stride + c0 + valid],
                                    );
                                }
                            }
                            if seed_bias {
                                let bslice = &bias[c0..c0 + valid];
                                for t in 0..mr {
                                    for j in 0..valid {
                                        acc[t][j] += bslice[j];
                                    }
                                }
                            }
                            kernel_1to3x8(x_sub, k, mr, bp_strip, kc, &mut acc);
                            if fused_last {
                                for t in 0..mr {
                                    let row_base = (r0 + t) * out_stride;
                                    let dst = &mut block[t * out_stride + c0..t * out_stride + c0 + valid];
                                    for j in 0..valid {
                                        apply_epilogue(&mut dst[j], acc[t][j], row_base + c0 + j, epilogue);
                                    }
                                }
                            } else {
                                for t in 0..mr {
                                    block[t * out_stride + c0..t * out_stride + c0 + valid]
                                        .copy_from_slice(&acc[t][..valid]);
                                }
                            }
                        }
                    }
                    if last && !matches!(epilogue, Epilogue::AddResidual) && out_stride > n {
                        for t in 0..mr {
                            block[t * out_stride + n..(t + 1) * out_stride].fill(0.0);
                        }
                    }
                });
        }
    }
}

/// Single-threaded `4x8` GEMM over pre-packed `[n.div_ceil(8), k, 8]` f32 weights.
/// Used inside parallel BigVGAN `im2col` workers so zero inner rayon barriers occur.
pub fn gemm_f32_prepacked_serial(
    x: &[f32],
    packed_w: &[f32],
    bias: Option<&[f32]>,
    y: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    const KC: usize = 256;
    let n_strips = n.div_ceil(8);
    let mut r0 = 0usize;
    while r0 < m {
        let mr = (m - r0).min(4);
        let block = &mut y[r0 * n..(r0 + mr) * n];
        for (step, k0) in (0..k).step_by(KC).enumerate() {
            let kc = (k - k0).min(KC);
            let first = step == 0;
            let x_sub = &x[r0 * k + k0..];
            for cs in 0..n_strips {
                let c0 = cs * 8;
                let valid = (n - c0).min(8);
                let bp = &packed_w[(cs * k + k0) * 8..(cs * k + k0 + kc) * 8];
                if mr == 4 {
                    let mut acc = [[0.0f32; 8]; 4];
                    if !first {
                        for t in 0..4 {
                            acc[t][..valid].copy_from_slice(&block[t * n + c0..t * n + c0 + valid]);
                        }
                    } else if let Some(b) = bias {
                        let bslice = &b[c0..c0 + valid];
                        for t in 0..4 {
                            acc[t][..valid].copy_from_slice(bslice);
                        }
                    }
                    let res = kernel_4x8(
                        x_sub,
                        &x_sub[k..],
                        &x_sub[2 * k..],
                        &x_sub[3 * k..],
                        bp,
                        kc,
                        acc[0],
                        acc[1],
                        acc[2],
                        acc[3],
                    );
                    for t in 0..4 {
                        block[t * n + c0..t * n + c0 + valid].copy_from_slice(&res[t][..valid]);
                    }
                } else {
                    let mut acc = [[0.0f32; 8]; 3];
                    if !first {
                        for t in 0..mr {
                            acc[t][..valid].copy_from_slice(&block[t * n + c0..t * n + c0 + valid]);
                        }
                    } else if let Some(b) = bias {
                        let bslice = &b[c0..c0 + valid];
                        for t in 0..mr {
                            acc[t][..valid].copy_from_slice(bslice);
                        }
                    }
                    kernel_1to3x8(x_sub, k, mr, bp, kc, &mut acc);
                    for t in 0..mr {
                        block[t * n + c0..t * n + c0 + valid].copy_from_slice(&acc[t][..valid]);
                    }
                }
            }
        }
        r0 += mr;
    }
}

/// Parallel `4x8` GEMM over pre-packed `[n.div_ceil(8), k, 8]` f32 weights.
pub fn gemm_f32_prepacked_par(
    x: &[f32],
    packed_w: &[f32],
    bias: Option<&[f32]>,
    y: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    const KC: usize = 256;
    let n_strips = n.div_ceil(8);
    y.par_chunks_mut(4 * n).enumerate().for_each(|(bi, block)| {
        let r0 = bi * 4;
        let mr = block.len() / n;
        for (step, k0) in (0..k).step_by(KC).enumerate() {
            let kc = (k - k0).min(KC);
            let first = step == 0;
            let x_sub = &x[r0 * k + k0..];
            for cs in 0..n_strips {
                let c0 = cs * 8;
                let valid = (n - c0).min(8);
                let bp = &packed_w[(cs * k + k0) * 8..(cs * k + k0 + kc) * 8];
                if mr == 4 {
                    let mut acc = [[0.0f32; 8]; 4];
                    if !first {
                        for t in 0..4 {
                            acc[t][..valid].copy_from_slice(&block[t * n + c0..t * n + c0 + valid]);
                        }
                    } else if let Some(b) = bias {
                        let bslice = &b[c0..c0 + valid];
                        for t in 0..4 {
                            acc[t][..valid].copy_from_slice(bslice);
                        }
                    }
                    let res = kernel_4x8(
                        x_sub,
                        &x_sub[k..],
                        &x_sub[2 * k..],
                        &x_sub[3 * k..],
                        bp,
                        kc,
                        acc[0],
                        acc[1],
                        acc[2],
                        acc[3],
                    );
                    for t in 0..4 {
                        block[t * n + c0..t * n + c0 + valid].copy_from_slice(&res[t][..valid]);
                    }
                } else {
                    let mut acc = [[0.0f32; 8]; 3];
                    if !first {
                        for t in 0..mr {
                            acc[t][..valid].copy_from_slice(&block[t * n + c0..t * n + c0 + valid]);
                        }
                    } else if let Some(b) = bias {
                        let bslice = &b[c0..c0 + valid];
                        for t in 0..mr {
                            acc[t][..valid].copy_from_slice(bslice);
                        }
                    }
                    kernel_1to3x8(x_sub, k, mr, bp, kc, &mut acc);
                    for t in 0..mr {
                        block[t * n + c0..t * n + c0 + valid].copy_from_slice(&acc[t][..valid]);
                    }
                }
            }
        }
    });
}

/// High-performance f32-weight tiled GEMM used by `cpu_ops::linear` (for `W2vBert`,
/// `CAMPPlus`, and general CPU f32 matmuls).
#[allow(clippy::too_many_arguments)]
pub fn linear_f32(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    y: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    transposed_w: bool,
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    const KC: usize = 256;
    let n_strips = n.div_ceil(8);
    let mut b_panel = vec![0.0f32; n_strips * KC.min(k) * 8];

    for (step, k0) in (0..k).step_by(KC).enumerate() {
        let kc = (k - k0).min(KC);
        let first = step == 0;
        let bp_all = &mut b_panel[..n_strips * kc * 8];

        bp_all
            .par_chunks_mut(kc * 8)
            .enumerate()
            .for_each(|(cs, dst)| {
                let c0 = cs * 8;
                let valid = (n - c0).min(8);
                if transposed_w {
                    for kk in 0..kc {
                        let gk = k0 + kk;
                        let src = &w[gk * n + c0..gk * n + c0 + valid];
                        let row = &mut dst[kk * 8..kk * 8 + 8];
                        row[..valid].copy_from_slice(src);
                        if valid < 8 {
                            row[valid..].fill(0.0);
                        }
                    }
                } else {
                    for j in 0..valid {
                        let src = &w[(c0 + j) * k + k0..(c0 + j) * k + k0 + kc];
                        for (kk, &wv) in src.iter().enumerate() {
                            dst[kk * 8 + j] = wv;
                        }
                    }
                    if valid < 8 {
                        for kk in 0..kc {
                            dst[kk * 8 + valid..kk * 8 + 8].fill(0.0);
                        }
                    }
                }
            });

        y.par_chunks_mut(4 * n).enumerate().for_each(|(bi, block)| {
            let r0 = bi * 4;
            let mr = block.len() / n;
            let x_sub = &x[r0 * k + k0..];
            for cs in 0..n_strips {
                let c0 = cs * 8;
                let valid = (n - c0).min(8);
                let bp = &bp_all[cs * kc * 8..(cs + 1) * kc * 8];
                if mr == 4 {
                    let mut acc = [[0.0f32; 8]; 4];
                    if !first {
                        for t in 0..4 {
                            acc[t][..valid].copy_from_slice(&block[t * n + c0..t * n + c0 + valid]);
                        }
                    } else if let Some(b) = bias {
                        let bslice = &b[c0..c0 + valid];
                        for t in 0..4 {
                            acc[t][..valid].copy_from_slice(bslice);
                        }
                    }
                    let res = kernel_4x8(
                        x_sub,
                        &x_sub[k..],
                        &x_sub[2 * k..],
                        &x_sub[3 * k..],
                        bp,
                        kc,
                        acc[0],
                        acc[1],
                        acc[2],
                        acc[3],
                    );
                    for t in 0..4 {
                        block[t * n + c0..t * n + c0 + valid].copy_from_slice(&res[t][..valid]);
                    }
                } else {
                    let mut acc = [[0.0f32; 8]; 3];
                    if !first {
                        for t in 0..mr {
                            acc[t][..valid].copy_from_slice(&block[t * n + c0..t * n + c0 + valid]);
                        }
                    } else if let Some(b) = bias {
                        let bslice = &b[c0..c0 + valid];
                        for t in 0..mr {
                            acc[t][..valid].copy_from_slice(bslice);
                        }
                    }
                    kernel_1to3x8(x_sub, k, mr, bp, kc, &mut acc);
                    for t in 0..mr {
                        block[t * n + c0..t * n + c0 + valid].copy_from_slice(&acc[t][..valid]);
                    }
                }
            }
        });
    }
}
