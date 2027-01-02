//! Pure safe Rust CPU implementations of every `Nn` operator.
//!
//! All buffer borrows guard against aliasing via `Rc::ptr_eq`, matching
//! wgpu shader semantics exactly (including tail zeroing, padding strides,
//! and empty-key attention guards).

use anyhow::{bail, Result};
use rayon::prelude::*;
use std::cell::RefCell;
use std::rc::Rc;

use crate::cpu_kernels::{
    f16_lut, gelu_exact_scalar, gelu_new_scalar, linear_f16, linear_f16_packed8, mish_scalar,
    sigmoid_scalar, silu_scalar, Epilogue,
};
use crate::nn::pack_pair;

/// Host-side buffer mirroring a `wgpu::Buffer` (stores raw 32-bit words so both
/// `f32` activations and packed `u32` f16-pair/index buffers share one type).
#[derive(Clone)]
pub struct CpuBuf(pub(crate) Rc<RefCell<Vec<u32>>>);

#[inline]
fn same_buf(a: &CpuBuf, b: &CpuBuf) -> bool {
    Rc::ptr_eq(&a.0, &b.0)
}

impl CpuBuf {
    pub fn zeros(words: usize) -> Self {
        Self(Rc::new(RefCell::new(vec![0u32; words])))
    }

    pub fn from_f32(data: &[f32]) -> Self {
        Self(Rc::new(RefCell::new(bytemuck::cast_slice::<f32, u32>(data).to_vec())))
    }

    pub fn from_u32(words: &[u32]) -> Self {
        Self(Rc::new(RefCell::new(words.to_vec())))
    }

    pub fn write_bytes(&self, byte_offset: u64, data: &[u8]) {
        let mut guard = self.0.borrow_mut();
        let dst = bytemuck::cast_slice_mut::<u32, u8>(&mut guard);
        let off = byte_offset as usize;
        dst[off..off + data.len()].copy_from_slice(data);
    }

    pub fn download_f32(&self, len: usize) -> Vec<f32> {
        let guard = self.0.borrow();
        bytemuck::cast_slice::<u32, f32>(&guard[..len]).to_vec()
    }
}

#[inline]
fn as_f32(words: &[u32]) -> &[f32] {
    bytemuck::cast_slice(words)
}

#[inline]
fn as_f32_mut(words: &mut [u32]) -> &mut [f32] {
    bytemuck::cast_slice_mut(words)
}

#[inline]
fn reflect_idx(mut idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let max = len as isize - 1;
    while idx < 0 || idx > max {
        if idx < 0 {
            idx = -idx;
        }
        if idx > max {
            idx = 2 * max - idx;
        }
    }
    idx as usize
}

pub fn with_unary_f32(
    x: &CpuBuf,
    y: &CpuBuf,
    len: usize,
    mut f_inplace: impl FnMut(&mut [f32]),
    mut f_distinct: impl FnMut(&[f32], &mut [f32]),
) {
    if same_buf(x, y) {
        let mut yg = y.0.borrow_mut();
        f_inplace(&mut as_f32_mut(&mut yg)[..len]);
    } else {
        let xg = x.0.borrow();
        let mut yg = y.0.borrow_mut();
        f_distinct(&as_f32(&xg)[..len], &mut as_f32_mut(&mut yg)[..len]);
    }
}

pub fn elem_unary(x: &CpuBuf, y: &CpuBuf, len: usize, f: fn(f32) -> f32) {
    const PAR_MIN: usize = 16_384;
    with_unary_f32(
        x,
        y,
        len,
        |ys| {
            if len < PAR_MIN {
                for v in ys {
                    *v = f(*v);
                }
            } else {
                ys.par_chunks_mut(4096)
                    .for_each(|c| c.iter_mut().for_each(|v| *v = f(*v)));
            }
        },
        |xs, ys| {
            if len < PAR_MIN {
                for (o, &v) in ys.iter_mut().zip(xs) {
                    *o = f(v);
                }
            } else {
                ys.par_chunks_mut(4096)
                    .zip(xs.par_chunks(4096))
                    .for_each(|(oc, xc)| {
                        for (o, &v) in oc.iter_mut().zip(xc) {
                            *o = f(v);
                        }
                    });
            }
        },
    );
}

pub fn gelu(x: &CpuBuf, y: &CpuBuf, len: usize) {
    elem_unary(x, y, len, gelu_exact_scalar);
}

pub fn silu(x: &CpuBuf, y: &CpuBuf, len: usize) {
    elem_unary(x, y, len, silu_scalar);
}

pub fn gelu_new(x: &CpuBuf, y: &CpuBuf, len: usize) {
    elem_unary(x, y, len, gelu_new_scalar);
}

pub fn relu(x: &CpuBuf, y: &CpuBuf, len: usize) {
    elem_unary(x, y, len, |v| v.max(0.0));
}

pub fn mish(x: &CpuBuf, y: &CpuBuf, len: usize) {
    elem_unary(x, y, len, mish_scalar);
}

pub fn scale(x: &CpuBuf, len: usize, s: f32, bias: f32, y: &CpuBuf) {
    const PAR_MIN: usize = 32_768;
    with_unary_f32(
        x,
        y,
        len,
        |ys| {
            if len < PAR_MIN {
                for v in ys {
                    *v = *v * s + bias;
                }
            } else {
                ys.par_chunks_mut(8192)
                    .for_each(|c| c.iter_mut().for_each(|v| *v = *v * s + bias));
            }
        },
        |xs, ys| {
            if len < PAR_MIN {
                for (o, &v) in ys.iter_mut().zip(xs) {
                    *o = v * s + bias;
                }
            } else {
                ys.par_chunks_mut(8192)
                    .zip(xs.par_chunks(8192))
                    .for_each(|(oc, xc)| {
                        for (o, &v) in oc.iter_mut().zip(xc) {
                            *o = v * s + bias;
                        }
                    });
            }
        },
    );
}

pub fn axpy(a: &CpuBuf, b: &CpuBuf, s: f32, len: usize, y: &CpuBuf) {
    const PAR_MIN: usize = 32_768;
    if same_buf(a, b) && same_buf(a, y) {
        let mut yg = y.0.borrow_mut();
        let ys = &mut as_f32_mut(&mut yg)[..len];
        let k = 1.0 + s;
        if len < PAR_MIN {
            for v in ys {
                *v *= k;
            }
        } else {
            ys.par_chunks_mut(8192)
                .for_each(|c| c.iter_mut().for_each(|v| *v *= k));
        }
    } else if same_buf(a, y) {
        let bg = b.0.borrow();
        let mut yg = y.0.borrow_mut();
        let bs = &as_f32(&bg)[..len];
        let ys = &mut as_f32_mut(&mut yg)[..len];
        if len < PAR_MIN {
            for (yv, &bv) in ys.iter_mut().zip(bs) {
                *yv += bv * s;
            }
        } else {
            ys.par_chunks_mut(8192)
                .zip(bs.par_chunks(8192))
                .for_each(|(yc, bc)| {
                    for (yv, &bv) in yc.iter_mut().zip(bc) {
                        *yv += bv * s;
                    }
                });
        }
    } else if same_buf(b, y) {
        let ag = a.0.borrow();
        let mut yg = y.0.borrow_mut();
        let a_s = &as_f32(&ag)[..len];
        let ys = &mut as_f32_mut(&mut yg)[..len];
        if len < PAR_MIN {
            for (yv, &av) in ys.iter_mut().zip(a_s) {
                *yv = av + *yv * s;
            }
        } else {
            ys.par_chunks_mut(8192)
                .zip(a_s.par_chunks(8192))
                .for_each(|(yc, ac)| {
                    for (yv, &av) in yc.iter_mut().zip(ac) {
                        *yv = av + *yv * s;
                    }
                });
        }
    } else if same_buf(a, b) {
        let ag = a.0.borrow();
        let mut yg = y.0.borrow_mut();
        let a_s = &as_f32(&ag)[..len];
        let ys = &mut as_f32_mut(&mut yg)[..len];
        let k = 1.0 + s;
        if len < PAR_MIN {
            for (yv, &av) in ys.iter_mut().zip(a_s) {
                *yv = av * k;
            }
        } else {
            ys.par_chunks_mut(8192)
                .zip(a_s.par_chunks(8192))
                .for_each(|(yc, ac)| {
                    for (yv, &av) in yc.iter_mut().zip(ac) {
                        *yv = av * k;
                    }
                });
        }
    } else {
        let ag = a.0.borrow();
        let bg = b.0.borrow();
        let mut yg = y.0.borrow_mut();
        let a_s = &as_f32(&ag)[..len];
        let b_s = &as_f32(&bg)[..len];
        let ys = &mut as_f32_mut(&mut yg)[..len];
        if len < PAR_MIN {
            for ((yv, &av), &bv) in ys.iter_mut().zip(a_s).zip(b_s) {
                *yv = av + bv * s;
            }
        } else {
            ys.par_chunks_mut(8192)
                .zip(a_s.par_chunks(8192).zip(b_s.par_chunks(8192)))
                .for_each(|(yc, (ac, bc))| {
                    for ((yv, &av), &bv) in yc.iter_mut().zip(ac).zip(bc) {
                        *yv = av + bv * s;
                    }
                });
        }
    }
}

pub fn mul(a: &CpuBuf, b: &CpuBuf, len: usize, y: &CpuBuf) {
    const PAR_MIN: usize = 32_768;
    if same_buf(a, b) && same_buf(a, y) {
        let mut yg = y.0.borrow_mut();
        let ys = &mut as_f32_mut(&mut yg)[..len];
        for v in ys {
            *v *= *v;
        }
    } else if same_buf(a, y) {
        let bg = b.0.borrow();
        let mut yg = y.0.borrow_mut();
        for (yv, &bv) in as_f32_mut(&mut yg)[..len].iter_mut().zip(&as_f32(&bg)[..len]) {
            *yv *= bv;
        }
    } else if same_buf(b, y) {
        let ag = a.0.borrow();
        let mut yg = y.0.borrow_mut();
        for (yv, &av) in as_f32_mut(&mut yg)[..len].iter_mut().zip(&as_f32(&ag)[..len]) {
            *yv *= av;
        }
    } else if same_buf(a, b) {
        let ag = a.0.borrow();
        let mut yg = y.0.borrow_mut();
        for (yv, &av) in as_f32_mut(&mut yg)[..len].iter_mut().zip(&as_f32(&ag)[..len]) {
            *yv = av * av;
        }
    } else {
        let ag = a.0.borrow();
        let bg = b.0.borrow();
        let mut yg = y.0.borrow_mut();
        let a_s = &as_f32(&ag)[..len];
        let b_s = &as_f32(&bg)[..len];
        let ys = &mut as_f32_mut(&mut yg)[..len];
        if len < PAR_MIN {
            for ((yv, &av), &bv) in ys.iter_mut().zip(a_s).zip(b_s) {
                *yv = av * bv;
            }
        } else {
            ys.par_chunks_mut(8192)
                .zip(a_s.par_chunks(8192).zip(b_s.par_chunks(8192)))
                .for_each(|(yc, (ac, bc))| {
                    for ((yv, &av), &bv) in yc.iter_mut().zip(ac).zip(bc) {
                        *yv = av * bv;
                    }
                });
        }
    }
}

pub fn swiglu(y: &CpuBuf, b: &CpuBuf, len: usize) {
    if same_buf(y, b) {
        let mut yg = y.0.borrow_mut();
        for v in &mut as_f32_mut(&mut yg)[..len] {
            *v = silu_scalar(*v) * *v;
        }
    } else {
        let bg = b.0.borrow();
        let mut yg = y.0.borrow_mut();
        let bs = &as_f32(&bg)[..len];
        let ys = &mut as_f32_mut(&mut yg)[..len];
        if len < 16_384 {
            for (yv, &bv) in ys.iter_mut().zip(bs) {
                *yv = silu_scalar(*yv) * bv;
            }
        } else {
            ys.par_chunks_mut(4096)
                .zip(bs.par_chunks(4096))
                .for_each(|(yc, bc)| {
                    for (yv, &bv) in yc.iter_mut().zip(bc) {
                        *yv = silu_scalar(*yv) * bv;
                    }
                });
        }
    }
}

pub fn copy(x: &CpuBuf, src_off: usize, dst: &CpuBuf, dst_off: usize, len: usize) {
    if len == 0 {
        return;
    }
    if same_buf(x, dst) {
        let mut dg = dst.0.borrow_mut();
        dg.copy_within(src_off..src_off + len, dst_off);
    } else {
        let xg = x.0.borrow();
        let mut dg = dst.0.borrow_mut();
        dg[dst_off..dst_off + len].copy_from_slice(&xg[src_off..src_off + len]);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn linear_f16_rm_buf(
    x: &CpuBuf,
    m: usize,
    w_f16: &[u16],
    b_f32: &[f32],
    n: usize,
    k: usize,
    npad: usize,
    y: &CpuBuf,
    residual: bool,
    gelu_new: bool,
    gate: Option<&CpuBuf>,
) {
    if m == 0 || n == 0 {
        return;
    }
    let xg = x.0.borrow();
    let xs = &as_f32(&xg)[..m * k];
    if let Some(gb) = gate {
        if same_buf(gb, y) {
            let gcopy = gb.0.borrow();
            let g_vec = as_f32(&gcopy)[..m * npad].to_vec();
            drop(gcopy);
            let mut yg = y.0.borrow_mut();
            let ys = &mut as_f32_mut(&mut yg)[..m * npad];
            linear_f16(xs, w_f16, b_f32, m, n, k, npad, ys, Epilogue::SiluMulGate(&g_vec));
        } else {
            let gg = gb.0.borrow();
            let gs = &as_f32(&gg)[..m * npad];
            let mut yg = y.0.borrow_mut();
            let ys = &mut as_f32_mut(&mut yg)[..m * npad];
            linear_f16(xs, w_f16, b_f32, m, n, k, npad, ys, Epilogue::SiluMulGate(gs));
        }
        return;
    }
    let epilogue = if gelu_new {
        Epilogue::GeluNew
    } else if residual {
        Epilogue::AddResidual
    } else {
        Epilogue::Store
    };
    let mut yg = y.0.borrow_mut();
    let ys = &mut as_f32_mut(&mut yg)[..m * npad];
    linear_f16(xs, w_f16, b_f32, m, n, k, npad, ys, epilogue);
}

#[allow(clippy::too_many_arguments)]
pub fn linear_f16_packed8_buf(
    x: &CpuBuf,
    m: usize,
    w_packed: &[u16],
    b_f32: &[f32],
    n: usize,
    k: usize,
    npad: usize,
    y: &CpuBuf,
    residual: bool,
    gelu_new: bool,
    gate: Option<&CpuBuf>,
) {
    if m == 0 || n == 0 {
        return;
    }
    let xg = x.0.borrow();
    let xs = &as_f32(&xg)[..m * k];
    if let Some(gb) = gate {
        if same_buf(gb, y) {
            let gcopy = gb.0.borrow();
            let g_vec = as_f32(&gcopy)[..m * npad].to_vec();
            drop(gcopy);
            let mut yg = y.0.borrow_mut();
            let ys = &mut as_f32_mut(&mut yg)[..m * npad];
            linear_f16_packed8(xs, w_packed, b_f32, m, n, k, npad, ys, Epilogue::SiluMulGate(&g_vec));
        } else {
            let gg = gb.0.borrow();
            let gs = &as_f32(&gg)[..m * npad];
            let mut yg = y.0.borrow_mut();
            let ys = &mut as_f32_mut(&mut yg)[..m * npad];
            linear_f16_packed8(xs, w_packed, b_f32, m, n, k, npad, ys, Epilogue::SiluMulGate(gs));
        }
        return;
    }
    let epilogue = if gelu_new {
        Epilogue::GeluNew
    } else if residual {
        Epilogue::AddResidual
    } else {
        Epilogue::Store
    };
    let mut yg = y.0.borrow_mut();
    let ys = &mut as_f32_mut(&mut yg)[..m * npad];
    linear_f16_packed8(xs, w_packed, b_f32, m, n, k, npad, ys, epilogue);
}

#[allow(clippy::too_many_arguments)]
pub fn linear_k_sharded_buf(
    x: &CpuBuf,
    m: usize,
    k_total: usize,
    shards: &[(usize, usize, &[u16], &[f32], usize, usize, usize)],
    y: &CpuBuf,
    residual: bool,
) {
    if shards.len() == 1 && shards[0].5 == k_total {
        let (_, _, w, b, _, n, npad) = shards[0];
        linear_f16_packed8_buf(x, m, w, b, n, k_total, npad, y, residual, false, None);
        return;
    }
    let xg = x.0.borrow();
    let xs = &as_f32(&xg)[..m * k_total];
    let mut yg = y.0.borrow_mut();
    for (si, &(k0, ck, w, b, lk, n, npad)) in shards.iter().enumerate() {
        let mut tmp_x = vec![0.0f32; m * lk];
        for r in 0..m {
            tmp_x[r * lk..r * lk + ck].copy_from_slice(&xs[r * k_total + k0..r * k_total + k0 + ck]);
        }
        let ep = if residual || si > 0 {
            Epilogue::AddResidual
        } else {
            Epilogue::Store
        };
        let ys = &mut as_f32_mut(&mut yg)[..m * npad];
        linear_f16_packed8(&tmp_x, w, b, m, n, lk, npad, ys, ep);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn conv1d_buf(
    x: &CpuBuf,
    t: usize,
    batch_size: usize,
    cin: usize,
    cout: usize,
    cout_pad: usize,
    ks: usize,
    w_packed: &[u16],
    b_f32: &[f32],
    y: &CpuBuf,
    residual: bool,
    pad: u32,
    reflect: bool,
) {
    if batch_size == 0 || t == 0 || cout == 0 {
        return;
    }
    let ep = if residual {
        Epilogue::AddResidual
    } else {
        Epilogue::Store
    };
    if ks == 1 {
        linear_f16_packed8_buf(x, batch_size * t, w_packed, b_f32, cout, cin, cout_pad, y, residual, false, None);
        return;
    }
    let pad_eff = if pad == 0xffff_ffff {
        (ks - 1) / 2
    } else {
        pad as usize
    };
    let k_col = ks * cin;
    let total_rows = batch_size * t;
    let xg = x.0.borrow();
    let xs = &as_f32(&xg)[..total_rows * cin];
    let mut yg = y.0.borrow_mut();
    let ys = &mut as_f32_mut(&mut yg)[..total_rows * cout_pad];

    let tb_max = (4 * 1024 * 1024 / k_col.max(1)).clamp(64, 1024);
    let mut col = vec![0.0f32; tb_max.min(total_rows) * k_col];
    let mut row0 = 0usize;
    while row0 < total_rows {
        let rows = (total_rows - row0).min(tb_max);
        let cbuf = &mut col[..rows * k_col];
        cbuf.par_chunks_mut(k_col)
            .enumerate()
            .for_each(|(ri, dst_row)| {
                let global = row0 + ri;
                let b = global / t;
                let gr = global % t;
                let xb = &xs[b * t * cin..(b + 1) * t * cin];
                for tap in 0..ks {
                    let src_i = gr as isize + tap as isize - pad_eff as isize;
                    let dst = &mut dst_row[tap * cin..(tap + 1) * cin];
                    if reflect {
                        let sr = reflect_idx(src_i, t);
                        dst.copy_from_slice(&xb[sr * cin..(sr + 1) * cin]);
                    } else if src_i >= 0 && src_i < t as isize {
                        let sr = src_i as usize;
                        dst.copy_from_slice(&xb[sr * cin..(sr + 1) * cin]);
                    } else {
                        dst.fill(0.0);
                    }
                }
            });
        linear_f16_packed8(
            cbuf,
            w_packed,
            b_f32,
            rows,
            cout,
            k_col,
            cout_pad,
            &mut ys[row0 * cout_pad..(row0 + rows) * cout_pad],
            ep,
        );
        row0 += rows;
    }
}

pub fn dwconv1d(x: &CpuBuf, t: usize, c: usize, ks: usize, w: &[f32], b: &[f32], y: &CpuBuf) {
    let pad = (ks - 1) / 2;
    let xg = x.0.borrow();
    let xs = &as_f32(&xg)[..t * c];
    let mut yg = y.0.borrow_mut();
    let ys = &mut as_f32_mut(&mut yg)[..t * c];
    ys.par_chunks_mut(c).enumerate().for_each(|(tt, out)| {
        out.copy_from_slice(b);
        for k in 0..ks {
            let src_i = tt as isize + k as isize - pad as isize;
            if src_i >= 0 && src_i < t as isize {
                let srow = &xs[src_i as usize * c..(src_i as usize + 1) * c];
                for ch in 0..c {
                    out[ch] += srow[ch] * w[ch * ks + k];
                }
            }
        }
    });
}

pub fn reflect_pad(x: &CpuBuf, rows: usize, pad: usize, dim: usize, y: &CpuBuf) {
    let out_rows = rows + 2 * pad;
    let xg = x.0.borrow();
    let xs = &as_f32(&xg)[..rows * dim];
    let mut yg = y.0.borrow_mut();
    let ys = &mut as_f32_mut(&mut yg)[..out_rows * dim];
    for r in 0..out_rows {
        let src = reflect_idx(r as isize - pad as isize, rows);
        ys[r * dim..(r + 1) * dim].copy_from_slice(&xs[src * dim..(src + 1) * dim]);
    }
}

pub fn layernorm(
    x: &CpuBuf,
    rows: usize,
    dim: usize,
    w: &CpuBuf,
    b: &CpuBuf,
    y: &CpuBuf,
    eps: f32,
) {
    let wg = w.0.borrow();
    let bg = b.0.borrow();
    let ws = &as_f32(&wg)[..dim];
    let bs = &as_f32(&bg)[..dim];
    let ln_row = |src: &[f32], dst: &mut [f32]| {
        let mut sum = 0.0f32;
        for &v in src {
            sum += v;
        }
        let mean = sum / dim as f32;
        let mut var = 0.0f32;
        for &v in src {
            let d = v - mean;
            var += d * d;
        }
        let inv = 1.0 / (var / dim as f32 + eps).sqrt();
        for c in 0..dim {
            dst[c] = (src[c] - mean) * inv * ws[c] + bs[c];
        }
    };
    if same_buf(x, y) {
        let mut yg = y.0.borrow_mut();
        let ys = &mut as_f32_mut(&mut yg)[..rows * dim];
        if rows < 16 {
            for row in ys.chunks_exact_mut(dim) {
                let mut sum = 0.0f32;
                for &v in row.iter() {
                    sum += v;
                }
                let mean = sum / dim as f32;
                let mut var = 0.0f32;
                for &v in row.iter() {
                    let d = v - mean;
                    var += d * d;
                }
                let inv = 1.0 / (var / dim as f32 + eps).sqrt();
                for c in 0..dim {
                    row[c] = (row[c] - mean) * inv * ws[c] + bs[c];
                }
            }
        } else {
            ys.par_chunks_mut(dim).for_each(|row| {
                let mut sum = 0.0f32;
                for &v in row.iter() {
                    sum += v;
                }
                let mean = sum / dim as f32;
                let mut var = 0.0f32;
                for &v in row.iter() {
                    let d = v - mean;
                    var += d * d;
                }
                let inv = 1.0 / (var / dim as f32 + eps).sqrt();
                for c in 0..dim {
                    row[c] = (row[c] - mean) * inv * ws[c] + bs[c];
                }
            });
        }
    } else {
        let xg = x.0.borrow();
        let mut yg = y.0.borrow_mut();
        let xs = &as_f32(&xg)[..rows * dim];
        let ys = &mut as_f32_mut(&mut yg)[..rows * dim];
        if rows < 16 {
            for r in 0..rows {
                ln_row(&xs[r * dim..(r + 1) * dim], &mut ys[r * dim..(r + 1) * dim]);
            }
        } else {
            ys.par_chunks_mut(dim)
                .enumerate()
                .for_each(|(r, dst)| ln_row(&xs[r * dim..(r + 1) * dim], dst));
        }
    }
}

pub fn rmsnorm(x: &CpuBuf, rows: usize, dim: usize, w: &CpuBuf, y: &CpuBuf, eps: f32) {
    let wg = w.0.borrow();
    let ws = &as_f32(&wg)[..dim];
    if same_buf(x, y) {
        let mut yg = y.0.borrow_mut();
        let ys = &mut as_f32_mut(&mut yg)[..rows * dim];
        let proc_row = |row: &mut [f32]| {
            let mut ss = 0.0f32;
            for &v in row.iter() {
                ss += v * v;
            }
            let inv = 1.0 / (ss / dim as f32 + eps).sqrt();
            for c in 0..dim {
                row[c] = row[c] * inv * ws[c];
            }
        };
        if rows < 16 {
            ys.chunks_exact_mut(dim).for_each(proc_row);
        } else {
            ys.par_chunks_mut(dim).for_each(proc_row);
        }
    } else {
        let xg = x.0.borrow();
        let mut yg = y.0.borrow_mut();
        let xs = &as_f32(&xg)[..rows * dim];
        let ys = &mut as_f32_mut(&mut yg)[..rows * dim];
        let proc_row = |src: &[f32], dst: &mut [f32]| {
            let mut ss = 0.0f32;
            for &v in src {
                ss += v * v;
            }
            let inv = 1.0 / (ss / dim as f32 + eps).sqrt();
            for c in 0..dim {
                dst[c] = src[c] * inv * ws[c];
            }
        };
        if rows < 16 {
            for r in 0..rows {
                proc_row(&xs[r * dim..(r + 1) * dim], &mut ys[r * dim..(r + 1) * dim]);
            }
        } else {
            ys.par_chunks_mut(dim)
                .enumerate()
                .for_each(|(r, dst)| proc_row(&xs[r * dim..(r + 1) * dim], dst));
        }
    }
}

pub fn ada_wb_batch(ada: &CpuBuf, rows: usize, dim: usize, wb: &CpuBuf) {
    let rows = rows.max(1);
    let ag = ada.0.borrow();
    let mut wg = wb.0.borrow_mut();
    let a = &as_f32(&ag)[..rows * 2 * dim];
    let w = &mut as_f32_mut(&mut wg)[..rows * 2 * dim];
    for r in 0..rows {
        let base = r * 2 * dim;
        for c in 0..dim {
            w[base + c] = 1.0 + a[base + dim + c];
            w[base + dim + c] = a[base + c];
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn adaln(
    x: &CpuBuf,
    rows: usize,
    dim: usize,
    norm_w: &CpuBuf,
    mod_buf: &CpuBuf,
    mod_row: usize,
    eps: f32,
    y: &CpuBuf,
) {
    let ng = norm_w.0.borrow();
    let mg = mod_buf.0.borrow();
    let nw = &as_f32(&ng)[..dim];
    let mbase = mod_row * 2 * dim;
    let ms = &as_f32(&mg)[mbase..mbase + 2 * dim];
    let mw = &ms[..dim];
    let mb = &ms[dim..];
    if same_buf(x, y) {
        let mut yg = y.0.borrow_mut();
        let ys = &mut as_f32_mut(&mut yg)[..rows * dim];
        ys.par_chunks_mut(dim).for_each(|row| {
            let mut ss = 0.0f32;
            for &v in row.iter() {
                ss += v * v;
            }
            let inv = 1.0 / (ss / dim as f32 + eps).sqrt();
            for c in 0..dim {
                row[c] = mw[c] * (row[c] * inv * nw[c]) + mb[c];
            }
        });
    } else {
        let xg = x.0.borrow();
        let mut yg = y.0.borrow_mut();
        let xs = &as_f32(&xg)[..rows * dim];
        let ys = &mut as_f32_mut(&mut yg)[..rows * dim];
        ys.par_chunks_mut(dim).enumerate().for_each(|(r, dst)| {
            let src = &xs[r * dim..(r + 1) * dim];
            let mut ss = 0.0f32;
            for &v in src {
                ss += v * v;
            }
            let inv = 1.0 / (ss / dim as f32 + eps).sqrt();
            for c in 0..dim {
                dst[c] = mw[c] * (src[c] * inv * nw[c]) + mb[c];
            }
        });
    }
}

pub fn affine_col(x: &CpuBuf, rows: usize, dim: usize, wb: &CpuBuf, row: usize, y: &CpuBuf) {
    let wg = wb.0.borrow();
    let base = row * 2 * dim;
    let wbs = &as_f32(&wg)[base..base + 2 * dim];
    let w = &wbs[..dim];
    let b = &wbs[dim..];
    if same_buf(x, y) {
        let mut yg = y.0.borrow_mut();
        for r in as_f32_mut(&mut yg)[..rows * dim].chunks_exact_mut(dim) {
            for c in 0..dim {
                r[c] = r[c] * w[c] + b[c];
            }
        }
    } else {
        let xg = x.0.borrow();
        let mut yg = y.0.borrow_mut();
        let xs = &as_f32(&xg)[..rows * dim];
        let ys = &mut as_f32_mut(&mut yg)[..rows * dim];
        for r in 0..rows {
            let s = &xs[r * dim..(r + 1) * dim];
            let d = &mut ys[r * dim..(r + 1) * dim];
            for c in 0..dim {
                d[c] = s[c] * w[c] + b[c];
            }
        }
    }
}

pub fn groupnorm1(
    x: &CpuBuf,
    rows: usize,
    dim: usize,
    w: &CpuBuf,
    b: &CpuBuf,
    y: &CpuBuf,
    eps: f32,
) {
    let len = rows * dim;
    let wg = w.0.borrow();
    let bg = b.0.borrow();
    let ws = &as_f32(&wg)[..dim];
    let bs = &as_f32(&bg)[..dim];
    let compute_stats = |xs: &[f32]| -> (f32, f32) {
        let mut s = 0.0f32;
        let mut sq = 0.0f32;
        for &v in xs {
            s += v;
            sq += v * v;
        }
        let mean = s / len as f32;
        let var = (sq / len as f32 - mean * mean).max(0.0);
        (mean, 1.0 / (var + eps).sqrt())
    };
    if same_buf(x, y) {
        let mut yg = y.0.borrow_mut();
        let ys = &mut as_f32_mut(&mut yg)[..len];
        let (mean, inv) = compute_stats(ys);
        for row in ys.chunks_exact_mut(dim) {
            for c in 0..dim {
                row[c] = (row[c] - mean) * inv * ws[c] + bs[c];
            }
        }
    } else {
        let xg = x.0.borrow();
        let mut yg = y.0.borrow_mut();
        let xs = &as_f32(&xg)[..len];
        let ys = &mut as_f32_mut(&mut yg)[..len];
        let (mean, inv) = compute_stats(xs);
        for r in 0..rows {
            let s = &xs[r * dim..(r + 1) * dim];
            let d = &mut ys[r * dim..(r + 1) * dim];
            for c in 0..dim {
                d[c] = (s[c] - mean) * inv * ws[c] + bs[c];
            }
        }
    }
}

pub fn split_qkv(x: &CpuBuf, rows: usize, dim: usize, q: &CpuBuf, k: &CpuBuf, v: &CpuBuf) {
    let xg = x.0.borrow();
    let xs = &as_f32(&xg)[..rows * 3 * dim];
    let mut qg = q.0.borrow_mut();
    let mut kg = k.0.borrow_mut();
    let mut vg = v.0.borrow_mut();
    let qs = &mut as_f32_mut(&mut qg)[..rows * dim];
    let ks = &mut as_f32_mut(&mut kg)[..rows * dim];
    let vs = &mut as_f32_mut(&mut vg)[..rows * dim];
    for r in 0..rows {
        let base = r * 3 * dim;
        qs[r * dim..(r + 1) * dim].copy_from_slice(&xs[base..base + dim]);
        ks[r * dim..(r + 1) * dim].copy_from_slice(&xs[base + dim..base + 2 * dim]);
        vs[r * dim..(r + 1) * dim].copy_from_slice(&xs[base + 2 * dim..base + 3 * dim]);
    }
}

pub fn split_qkv_interleaved(
    x: &CpuBuf,
    rows: usize,
    heads: usize,
    hd: usize,
    q: &CpuBuf,
    k: &CpuBuf,
    v: &CpuBuf,
) {
    let dim = heads * hd;
    let xg = x.0.borrow();
    let xs = &as_f32(&xg)[..rows * 3 * dim];
    let mut qg = q.0.borrow_mut();
    let mut kg = k.0.borrow_mut();
    let mut vg = v.0.borrow_mut();
    let qs = &mut as_f32_mut(&mut qg)[..rows * dim];
    let ks = &mut as_f32_mut(&mut kg)[..rows * dim];
    let vs = &mut as_f32_mut(&mut vg)[..rows * dim];
    for r in 0..rows {
        for h in 0..heads {
            let src = r * 3 * dim + h * 3 * hd;
            let dst = r * dim + h * hd;
            qs[dst..dst + hd].copy_from_slice(&xs[src..src + hd]);
            ks[dst..dst + hd].copy_from_slice(&xs[src + hd..src + 2 * hd]);
            vs[dst..dst + hd].copy_from_slice(&xs[src + 2 * hd..src + 3 * hd]);
        }
    }
}

pub fn gated(a: &CpuBuf, rows: usize, dim: usize, y: &CpuBuf) {
    let ag = a.0.borrow();
    let mut yg = y.0.borrow_mut();
    let a_s = &as_f32(&ag)[..rows * 2 * dim];
    let ys = &mut as_f32_mut(&mut yg)[..rows * dim];
    for r in 0..rows {
        let base = r * 2 * dim;
        let out = &mut ys[r * dim..(r + 1) * dim];
        for c in 0..dim {
            out[c] = a_s[base + c].tanh() * sigmoid_scalar(a_s[base + dim + c]);
        }
    }
}

pub fn glu(a: &CpuBuf, rows: usize, dim: usize, y: &CpuBuf) {
    let ag = a.0.borrow();
    let mut yg = y.0.borrow_mut();
    let a_s = &as_f32(&ag)[..rows * 2 * dim];
    let ys = &mut as_f32_mut(&mut yg)[..rows * dim];
    for r in 0..rows {
        let base = r * 2 * dim;
        let out = &mut ys[r * dim..(r + 1) * dim];
        for c in 0..dim {
            out[c] = a_s[base + c] * sigmoid_scalar(a_s[base + dim + c]);
        }
    }
}

pub fn geglu(a: &CpuBuf, rows: usize, dim: usize, in_stride: usize, out_stride: usize, y: &CpuBuf) {
    let ag = a.0.borrow();
    let mut yg = y.0.borrow_mut();
    let a_s = &as_f32(&ag)[..rows * in_stride];
    let ys = &mut as_f32_mut(&mut yg)[..rows * out_stride];
    for r in 0..rows {
        let base = r * in_stride;
        let out = &mut ys[r * out_stride..(r + 1) * out_stride];
        for c in 0..dim {
            out[c] = a_s[base + c] * gelu_exact_scalar(a_s[base + dim + c]);
        }
        if out_stride > dim {
            out[dim..out_stride].fill(0.0);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn add_strided(
    x: &CpuBuf,
    rows: usize,
    dim: usize,
    src_stride: usize,
    src_off: usize,
    y: &CpuBuf,
    dst_stride: usize,
    dst_off: usize,
    scale: f32,
) {
    if same_buf(x, y) {
        let mut yg = y.0.borrow_mut();
        let ys = as_f32_mut(&mut yg);
        for r in 0..rows {
            let si = r * src_stride + src_off;
            let di = r * dst_stride + dst_off;
            for c in 0..dim {
                ys[di + c] += scale * ys[si + c];
            }
        }
    } else {
        let xg = x.0.borrow();
        let mut yg = y.0.borrow_mut();
        let xs = as_f32(&xg);
        let ys = as_f32_mut(&mut yg);
        for r in 0..rows {
            let si = r * src_stride + src_off;
            let di = r * dst_stride + dst_off;
            for c in 0..dim {
                ys[di + c] += scale * xs[si + c];
            }
        }
    }
}

pub fn upsample2(x: &CpuBuf, rows: usize, dim: usize, y: &CpuBuf) {
    let out_rows = 2 * rows;
    let xg = x.0.borrow();
    let mut yg = y.0.borrow_mut();
    let xs = &as_f32(&xg)[..rows * dim];
    let ys = &mut as_f32_mut(&mut yg)[..out_rows * dim];
    for r in 0..out_rows {
        let src = r / 2;
        ys[r * dim..(r + 1) * dim].copy_from_slice(&xs[src * dim..(src + 1) * dim]);
    }
}

pub fn upsample_to(x: &CpuBuf, rows_in: usize, rows_out: usize, dim: usize, y: &CpuBuf) {
    let xg = x.0.borrow();
    let mut yg = y.0.borrow_mut();
    let xs = &as_f32(&xg)[..rows_in * dim];
    let ys = &mut as_f32_mut(&mut yg)[..rows_out * dim];
    let scale = rows_in as f32 / rows_out as f32;
    for r in 0..rows_out {
        let src = ((r as f32 * scale).floor() as usize).min(rows_in - 1);
        ys[r * dim..(r + 1) * dim].copy_from_slice(&xs[src * dim..(src + 1) * dim]);
    }
}

pub fn wn_gate(inp: &CpuBuf, g: &CpuBuf, rows: usize, dim: usize, g_off: usize, y: &CpuBuf) {
    let ig = inp.0.borrow();
    let gg = g.0.borrow();
    let mut yg = y.0.borrow_mut();
    let ins = &as_f32(&ig)[..rows * 2 * dim];
    let gs = &as_f32(&gg)[g_off..g_off + 2 * dim];
    let ys = &mut as_f32_mut(&mut yg)[..rows * dim];
    ys.par_chunks_mut(dim).enumerate().for_each(|(r, out)| {
        let base = r * 2 * dim;
        for c in 0..dim {
            let t = (ins[base + c] + gs[c]).tanh();
            let s = sigmoid_scalar(ins[base + dim + c] + gs[dim + c]);
            out[c] = t * s;
        }
    });
}

pub fn wn_update(rs: &CpuBuf, cur: &CpuBuf, out: &CpuBuf, rows: usize) {
    const DIM: usize = 512;
    let rsg = rs.0.borrow();
    let r_s = &as_f32(&rsg)[..rows * 2 * DIM];
    let mut cg = cur.0.borrow_mut();
    let mut og = out.0.borrow_mut();
    let cs = &mut as_f32_mut(&mut cg)[..rows * DIM];
    let os = &mut as_f32_mut(&mut og)[..rows * DIM];
    cs.par_chunks_mut(DIM)
        .zip(os.par_chunks_mut(DIM))
        .enumerate()
        .for_each(|(r, (c_row, o_row))| {
            let base = r * 2 * DIM;
            for c in 0..DIM {
                c_row[c] += r_s[base + c];
                o_row[c] += r_s[base + DIM + c];
            }
        });
}

pub fn wn_pack(src: &CpuBuf, dst: &CpuBuf, rows: usize, start: usize, batch_size: usize, dim: usize) {
    let suffix = rows - start;
    let sg = src.0.borrow();
    let mut dg = dst.0.borrow_mut();
    let ss = as_f32(&sg);
    let ds = as_f32_mut(&mut dg);
    for b in 0..batch_size {
        for r in 0..suffix {
            let sbase = (b * rows + start + r) * dim;
            let dbase = (b * suffix + r) * dim;
            ds[dbase..dbase + dim].copy_from_slice(&ss[sbase..sbase + dim]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn cfg_euler_suffix(
    out_cat: &CpuBuf,
    x: &CpuBuf,
    total: usize,
    prompt_elems: usize,
    dt: f32,
    cfg_rate: f32,
    out_off: usize,
    out_stride: usize,
) {
    let og = out_cat.0.borrow();
    let mut xg = x.0.borrow_mut();
    let oc = as_f32(&og);
    let xs = &mut as_f32_mut(&mut xg)[..total];
    let pe = prompt_elems.min(total);
    xs[..pe].fill(0.0);
    if cfg_rate > 0.0 {
        let a = 1.0 + cfg_rate;
        for i in pe..total {
            let oi = i - out_off;
            let v = a * oc[oi] - cfg_rate * oc[out_stride + oi];
            xs[i] += dt * v;
        }
    } else {
        for i in pe..total {
            xs[i] += dt * oc[i - out_off];
        }
    }
}

pub fn permute_relu(y: &CpuBuf, h: usize, w: usize, c: usize, bias: &CpuBuf, out: &CpuBuf) {
    let yg = y.0.borrow();
    let bg = bias.0.borrow();
    let mut og = out.0.borrow_mut();
    let ys = &as_f32(&yg)[..h * w * c];
    let bs = &as_f32(&bg)[..c];
    let os = &mut as_f32_mut(&mut og)[..h * w * c];
    for t in 0..h {
        let drow = &mut os[t * w * c..(t + 1) * w * c];
        for ch in 0..c {
            let bval = bs[ch];
            for f in 0..w {
                let src = (t * w + f) * c + ch;
                drow[ch * w + f] = (ys[src] + bval).max(0.0);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn rope_batched(
    x: &CpuBuf,
    rows: usize,
    heads: usize,
    hd: usize,
    pos_offset: usize,
    theta: f32,
    seq_len: usize,
    interleaved: bool,
) {
    let half = hd / 2;
    let freqs: Vec<f32> = (0..half)
        .map(|j| 1.0 / theta.powf((2 * j) as f32 / hd as f32))
        .collect();
    let mut xg = x.0.borrow_mut();
    let xs = &mut as_f32_mut(&mut xg)[..rows * heads * hd];
    let row_stride = heads * hd;
    xs.par_chunks_mut(row_stride).enumerate().for_each(|(row, rslice)| {
        let pos_row = if seq_len == 0 { row } else { row % seq_len };
        let pos = (pos_row + pos_offset) as f32;
        let cs: Vec<(f32, f32)> = freqs.iter().map(|&f| (pos * f).sin_cos()).collect();
        for h in 0..heads {
            let hs = &mut rslice[h * hd..(h + 1) * hd];
            if interleaved {
                for j in 0..half {
                    let (s, c) = cs[j];
                    let x0 = hs[2 * j];
                    let x1 = hs[2 * j + 1];
                    hs[2 * j] = x0 * c - x1 * s;
                    hs[2 * j + 1] = x0 * s + x1 * c;
                }
            } else {
                for j in 0..half {
                    let (s, c) = cs[j];
                    let x0 = hs[j];
                    let x1 = hs[j + half];
                    hs[j] = x0 * c - x1 * s;
                    hs[j + half] = x1 * c + x0 * s;
                }
            }
        }
    });
}

pub fn rope_qkv_dit(freqs: &CpuBuf, qkv: &CpuBuf, rows: usize, batch_size: usize) {
    let fg = freqs.0.borrow();
    let fs = &as_f32(&fg)[..rows * 64];
    let mut qg = qkv.0.borrow_mut();
    let qs = &mut as_f32_mut(&mut qg)[..batch_size * rows * 1536];
    qs.par_chunks_mut(rows * 1536).for_each(|batch_slice| {
        for r in 0..rows {
            let frow = &fs[r * 64..(r + 1) * 64];
            let rslice = &mut batch_slice[r * 1536..(r + 1) * 1536];
            for head in 0..8 {
                let qb = head * 64;
                let kb = 512 + qb;
                for pair in 0..32 {
                    let cs = frow[pair * 2];
                    let sn = frow[pair * 2 + 1];
                    let p2 = pair * 2;
                    let q0 = rslice[qb + p2];
                    let q1 = rslice[qb + p2 + 1];
                    rslice[qb + p2] = q0 * cs - q1 * sn;
                    rslice[qb + p2 + 1] = q1 * cs + q0 * sn;
                    let k0 = rslice[kb + p2];
                    let k1 = rslice[kb + p2 + 1];
                    rslice[kb + p2] = k0 * cs - k1 * sn;
                    rslice[kb + p2 + 1] = k1 * cs + k0 * sn;
                }
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
pub fn attn_batched(
    q: &CpuBuf,
    k: &CpuBuf,
    v: &CpuBuf,
    tq: usize,
    tk: usize,
    batch_size: usize,
    heads: usize,
    kv_heads: usize,
    hd: usize,
    causal: bool,
    key_start: usize,
    out: &CpuBuf,
) -> Result<()> {
    if hd == 0 || hd > 128 {
        bail!("attn: unsupported head_dim {hd} (must be 1..=128)");
    }
    let scale = 1.0f32 / (hd as f32).sqrt();
    let group = heads / kv_heads;
    let q_dim = heads * hd;
    let kv_dim = kv_heads * hd;

    let qg = q.0.borrow();
    let kg = k.0.borrow();
    let vg = v.0.borrow();
    let qs = &as_f32(&qg)[..batch_size * tq * q_dim];
    let ks = &as_f32(&kg)[..batch_size * tk * kv_dim];
    let vs = &as_f32(&vg)[..batch_size * tk * kv_dim];
    let mut og = out.0.borrow_mut();
    let os = &mut as_f32_mut(&mut og)[..batch_size * tq * q_dim];

    os.par_chunks_mut(hd).enumerate().for_each(|(idx, dst)| {
        let head = idx % heads;
        let br = idx / heads;
        let row = br % tq;
        let b = br / tq;
        let kvh = head / group;
        let end = if causal { (row + 1).min(tk) } else { tk };
        if end <= key_start {
            dst.fill(0.0);
            return;
        }
        let n_keys = end - key_start;
        let qrow = &qs[(b * tq + row) * q_dim + head * hd..(b * tq + row) * q_dim + (head + 1) * hd];
        let kv_batch = b * tk * kv_dim;
        let mut scores = vec![0.0f32; n_keys];
        let mut mx = f32::NEG_INFINITY;
        for (i, key) in (key_start..end).enumerate() {
            let kbase = kv_batch + key * kv_dim + kvh * hd;
            let krow = &ks[kbase..kbase + hd];
            let mut dot = 0.0f32;
            for d in 0..hd {
                dot += qrow[d] * krow[d];
            }
            let s = dot * scale;
            scores[i] = s;
            if s > mx {
                mx = s;
            }
        }
        let mut sum = 0.0f32;
        for s in &mut scores {
            let e = (*s - mx).exp();
            *s = e;
            sum += e;
        }
        let inv = if sum == 0.0 { 0.0 } else { 1.0 / sum };
        dst.fill(0.0);
        for (i, key) in (key_start..end).enumerate() {
            let w = scores[i] * inv;
            let vbase = kv_batch + key * kv_dim + kvh * hd;
            let vrow = &vs[vbase..vbase + hd];
            for d in 0..hd {
                dst[d] += w * vrow[d];
            }
        }
    });
    Ok(())
}

/// Fast CPU multi-head self-attention for s2mel DiT (`DIM=512, HEADS=8, HD=64, QKV=1536`).
pub fn attn_qkv_dit_suffix(
    qkv: &CpuBuf,
    rows: usize,
    q_start: usize,
    batch_size: usize,
    out: &CpuBuf,
) {
    const DIM: usize = 512;
    const HEADS: usize = 8;
    const HD: usize = 64;
    const QKV: usize = 1536;
    const SCALE: f32 = 0.125;
    const QT: usize = 16;

    let out_rows = rows - q_start;
    if out_rows == 0 || rows == 0 || batch_size == 0 {
        return;
    }
    let qg = qkv.0.borrow();
    let qs = &as_f32(&qg)[..batch_size * rows * QKV];
    let mut og = out.0.borrow_mut();
    let os = &mut as_f32_mut(&mut og)[..batch_size * out_rows * DIM];

    // Gather head-contiguous K/V per batch once so attention reads sequential memory.
    let kv_all: Vec<f32> = {
        let mut buf = vec![0.0f32; batch_size * HEADS * 2 * rows * HD];
        buf.par_chunks_mut(2 * rows * HD)
            .enumerate()
            .for_each(|(bh, dst)| {
                let b = bh / HEADS;
                let h = bh % HEADS;
                let (kd, vd) = dst.split_at_mut(rows * HD);
                let batch_base = b * rows * QKV;
                let koff = DIM + h * HD;
                let voff = 2 * DIM + h * HD;
                for r in 0..rows {
                    let sbase = batch_base + r * QKV;
                    kd[r * HD..(r + 1) * HD].copy_from_slice(&qs[sbase + koff..sbase + koff + HD]);
                    vd[r * HD..(r + 1) * HD].copy_from_slice(&qs[sbase + voff..sbase + voff + HD]);
                }
            });
        buf
    };

    // Single parallel pass directly over output `(b, q_tile)` blocks (zero head_outputs buffer).
    let mut tiles: Vec<(usize, usize, usize, &mut [f32])> = Vec::with_capacity(batch_size * out_rows.div_ceil(QT));
    let mut rem_os = os;
    for b in 0..batch_size {
        let (batch_slice, rest) = rem_os.split_at_mut(out_rows * DIM);
        rem_os = rest;
        let mut rem_b = batch_slice;
        let mut out_r = 0usize;
        while out_r < out_rows {
            let q_len = (out_rows - out_r).min(QT);
            let (tile_slice, rest_b) = rem_b.split_at_mut(q_len * DIM);
            rem_b = rest_b;
            tiles.push((b, q_start + out_r, q_len, tile_slice));
            out_r += q_len;
        }
    }

    tiles.into_par_iter().for_each(|(b, q0, q_len, tile_out)| {
        let batch_base = b * rows * QKV;
        let mut s0 = vec![0.0f32; rows];
        let mut s1 = vec![0.0f32; rows];
        let mut s2 = vec![0.0f32; rows];
        let mut s3 = vec![0.0f32; rows];
        for h in 0..HEADS {
            let kv_base = (b * HEADS + h) * 2 * rows * HD;
            let k_mat = &kv_all[kv_base..kv_base + rows * HD];
            let v_mat = &kv_all[kv_base + rows * HD..kv_base + 2 * rows * HD];
            let qoff = h * HD;
            let mut ql = 0usize;
            while ql + 4 <= q_len {
                let q0r: &[f32; HD] = qs[batch_base + (q0 + ql) * QKV + qoff..batch_base + (q0 + ql) * QKV + qoff + HD].try_into().unwrap();
                let q1r: &[f32; HD] = qs[batch_base + (q0 + ql + 1) * QKV + qoff..batch_base + (q0 + ql + 1) * QKV + qoff + HD].try_into().unwrap();
                let q2r: &[f32; HD] = qs[batch_base + (q0 + ql + 2) * QKV + qoff..batch_base + (q0 + ql + 2) * QKV + qoff + HD].try_into().unwrap();
                let q3r: &[f32; HD] = qs[batch_base + (q0 + ql + 3) * QKV + qoff..batch_base + (q0 + ql + 3) * QKV + qoff + HD].try_into().unwrap();
                let (mut mx0, mut mx1, mut mx2, mut mx3) = (
                    f32::NEG_INFINITY,
                    f32::NEG_INFINITY,
                    f32::NEG_INFINITY,
                    f32::NEG_INFINITY,
                );
                for (j, k_chunk) in k_mat.chunks_exact(HD).enumerate() {
                    let kr: &[f32; HD] = k_chunk.try_into().unwrap();
                    let (mut d0, mut d1, mut d2, mut d3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                    for d in 0..HD {
                        let kv = kr[d];
                        d0 += q0r[d] * kv;
                        d1 += q1r[d] * kv;
                        d2 += q2r[d] * kv;
                        d3 += q3r[d] * kv;
                    }
                    let v0 = d0 * SCALE;
                    let v1 = d1 * SCALE;
                    let v2 = d2 * SCALE;
                    let v3 = d3 * SCALE;
                    s0[j] = v0;
                    s1[j] = v1;
                    s2[j] = v2;
                    s3[j] = v3;
                    if v0 > mx0 { mx0 = v0; }
                    if v1 > mx1 { mx1 = v1; }
                    if v2 > mx2 { mx2 = v2; }
                    if v3 > mx3 { mx3 = v3; }
                }
                let (mut sm0, mut sm1, mut sm2, mut sm3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for j in 0..rows {
                    let e0 = (s0[j] - mx0).exp(); s0[j] = e0; sm0 += e0;
                    let e1 = (s1[j] - mx1).exp(); s1[j] = e1; sm1 += e1;
                    let e2 = (s2[j] - mx2).exp(); s2[j] = e2; sm2 += e2;
                    let e3 = (s3[j] - mx3).exp(); s3[j] = e3; sm3 += e3;
                }
                let inv0 = if sm0 == 0.0 { 0.0 } else { 1.0 / sm0 };
                let inv1 = if sm1 == 0.0 { 0.0 } else { 1.0 / sm1 };
                let inv2 = if sm2 == 0.0 { 0.0 } else { 1.0 / sm2 };
                let inv3 = if sm3 == 0.0 { 0.0 } else { 1.0 / sm3 };
                let mut o0 = [0.0f32; HD];
                let mut o1 = [0.0f32; HD];
                let mut o2 = [0.0f32; HD];
                let mut o3 = [0.0f32; HD];
                for (j, v_chunk) in v_mat.chunks_exact(HD).enumerate() {
                    let vr: &[f32; HD] = v_chunk.try_into().unwrap();
                    let w0 = s0[j] * inv0;
                    let w1 = s1[j] * inv1;
                    let w2 = s2[j] * inv2;
                    let w3 = s3[j] * inv3;
                    for d in 0..HD {
                        let vv = vr[d];
                        o0[d] += w0 * vv;
                        o1[d] += w1 * vv;
                        o2[d] += w2 * vv;
                        o3[d] += w3 * vv;
                    }
                }
                tile_out[ql * DIM + qoff..ql * DIM + qoff + HD].copy_from_slice(&o0);
                tile_out[(ql + 1) * DIM + qoff..(ql + 1) * DIM + qoff + HD].copy_from_slice(&o1);
                tile_out[(ql + 2) * DIM + qoff..(ql + 2) * DIM + qoff + HD].copy_from_slice(&o2);
                tile_out[(ql + 3) * DIM + qoff..(ql + 3) * DIM + qoff + HD].copy_from_slice(&o3);
                ql += 4;
            }
            while ql < q_len {
                let qr: &[f32; HD] = qs[batch_base + (q0 + ql) * QKV + qoff..batch_base + (q0 + ql) * QKV + qoff + HD].try_into().unwrap();
                let mut mx = f32::NEG_INFINITY;
                for (j, k_chunk) in k_mat.chunks_exact(HD).enumerate() {
                    let kr: &[f32; HD] = k_chunk.try_into().unwrap();
                    let mut dot = 0.0f32;
                    for d in 0..HD {
                        dot += qr[d] * kr[d];
                    }
                    let v = dot * SCALE;
                    s0[j] = v;
                    if v > mx { mx = v; }
                }
                let mut sum = 0.0f32;
                for j in 0..rows {
                    let e = (s0[j] - mx).exp();
                    s0[j] = e;
                    sum += e;
                }
                let inv = if sum == 0.0 { 0.0 } else { 1.0 / sum };
                let mut o = [0.0f32; HD];
                for (j, v_chunk) in v_mat.chunks_exact(HD).enumerate() {
                    let vr: &[f32; HD] = v_chunk.try_into().unwrap();
                    let w = s0[j] * inv;
                    for d in 0..HD {
                        o[d] += w * vr[d];
                    }
                }
                tile_out[ql * DIM + qoff..ql * DIM + qoff + HD].copy_from_slice(&o);
                ql += 1;
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
pub fn rel_attn(
    qu: &CpuBuf,
    qv: &CpuBuf,
    k: &CpuBuf,
    pos: &CpuBuf,
    v: &CpuBuf,
    t: usize,
    heads: usize,
    hd: usize,
    out: &CpuBuf,
) {
    let scale = 1.0f32 / (hd as f32).sqrt();
    let dim = heads * hd;
    let qug = qu.0.borrow();
    let qvg = qv.0.borrow();
    let kg = k.0.borrow();
    let pg = pos.0.borrow();
    let vg = v.0.borrow();
    let qus = &as_f32(&qug)[..t * dim];
    let qvs = &as_f32(&qvg)[..t * dim];
    let ks = &as_f32(&kg)[..t * dim];
    let ps = &as_f32(&pg)[..t * dim];
    let vs = &as_f32(&vg)[..t * dim];
    let mut og = out.0.borrow_mut();
    let os = &mut as_f32_mut(&mut og)[..t * dim];

    os.par_chunks_mut(hd).enumerate().for_each(|(idx, dst)| {
        let h = idx % heads;
        let r = idx / heads;
        let qb = r * dim + h * hd;
        let qur = &qus[qb..qb + hd];
        let qvr = &qvs[qb..qb + hd];
        let mut scores = vec![0.0f32; t];
        let mut mx = f32::NEG_INFINITY;
        for key in 0..t {
            let kb = key * dim + h * hd;
            let kr = &ks[kb..kb + hd];
            let pr = &ps[kb..kb + hd];
            let mut s = 0.0f32;
            for d in 0..hd {
                s += qur[d] * kr[d] + qvr[d] * pr[d];
            }
            s *= scale;
            scores[key] = s;
            if s > mx {
                mx = s;
            }
        }
        let mut sum = 0.0f32;
        for s in &mut scores {
            let e = (*s - mx).exp();
            *s = e;
            sum += e;
        }
        let inv = if sum == 0.0 { 0.0 } else { 1.0 / sum };
        dst.fill(0.0);
        for key in 0..t {
            let w = scores[key] * inv;
            let vr = &vs[key * dim + h * hd..key * dim + (h + 1) * hd];
            for d in 0..hd {
                dst[d] += w * vr[d];
            }
        }
    });
}

pub fn kv_pack_append(src: &CpuBuf, rows: usize, dim: usize, dst: &CpuBuf, row_base: usize) {
    let dim2 = dim / 2;
    let sg = src.0.borrow();
    let ss = &as_f32(&sg)[..rows * dim];
    let mut dg = dst.0.borrow_mut();
    for r in 0..rows {
        let sb = r * dim;
        let db = (row_base + r) * dim2;
        for c2 in 0..dim2 {
            dg[db + c2] = pack_pair(ss[sb + c2 * 2], ss[sb + c2 * 2 + 1]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn kv_pack_qkv(
    qkv: &CpuBuf,
    rows: usize,
    dim: usize,
    q_out: &CpuBuf,
    k_cache: &CpuBuf,
    v_cache: &CpuBuf,
    row_base: usize,
) {
    let dim2 = dim / 2;
    let xg = qkv.0.borrow();
    let xs = &as_f32(&xg)[..rows * 3 * dim];
    let mut qg = q_out.0.borrow_mut();
    let qs = &mut as_f32_mut(&mut qg)[..rows * dim];
    let mut kg = k_cache.0.borrow_mut();
    let mut vg = v_cache.0.borrow_mut();
    for r in 0..rows {
        let sr = r * 3 * dim;
        qs[r * dim..(r + 1) * dim].copy_from_slice(&xs[sr..sr + dim]);
        let dst = (row_base + r) * dim2;
        let kb = sr + dim;
        let vb = sr + 2 * dim;
        for c2 in 0..dim2 {
            let c = c2 * 2;
            kg[dst + c2] = pack_pair(xs[kb + c], xs[kb + c + 1]);
            vg[dst + c2] = pack_pair(xs[vb + c], xs[vb + c + 1]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn kv_attn_gqa_masked(
    q: &CpuBuf,
    k: &CpuBuf,
    v: &CpuBuf,
    len: usize,
    heads: usize,
    kv_heads: usize,
    hd: usize,
    key_start: usize,
    out: &CpuBuf,
) {
    let kv_heads = if kv_heads == 0 { heads } else { kv_heads };
    let group = heads / kv_heads;
    let kv_stride = kv_heads * hd;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let qg = q.0.borrow();
    let kg = k.0.borrow();
    let vg = v.0.borrow();
    let qs = &as_f32(&qg)[..heads * hd];
    let ks = &as_f32(&kg)[..len * kv_stride];
    let vs = &as_f32(&vg)[..len * kv_stride];
    let mut og = out.0.borrow_mut();
    let os = &mut as_f32_mut(&mut og)[..heads * hd];

    os.par_chunks_mut(hd).enumerate().for_each(|(head, dst)| {
        if len <= key_start {
            dst.fill(0.0);
            return;
        }
        let kvh = head / group;
        let kv_off = kvh * hd;
        let qrow = &qs[head * hd..(head + 1) * hd];
        let mut scores = vec![0.0f32; len - key_start];
        let mut mx = f32::NEG_INFINITY;
        for (i, key) in (key_start..len).enumerate() {
            let kbase = key * kv_stride + kv_off;
            let krow = &ks[kbase..kbase + hd];
            let mut dot = 0.0f32;
            for d in 0..hd {
                dot += qrow[d] * krow[d];
            }
            let s = dot * scale;
            scores[i] = s;
            if s > mx {
                mx = s;
            }
        }
        let mut sum = 0.0f32;
        for s in &mut scores {
            let e = (*s - mx).exp();
            *s = e;
            sum += e;
        }
        let inv = if sum == 0.0 { 0.0 } else { 1.0 / sum };
        dst.fill(0.0);
        for (i, key) in (key_start..len).enumerate() {
            let w = scores[i] * inv;
            let vbase = key * kv_stride + kv_off;
            let vrow = &vs[vbase..vbase + hd];
            for d in 0..hd {
                dst[d] += w * vrow[d];
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
pub fn kv_attn_beam(
    q: &CpuBuf,
    k_cache: &CpuBuf,
    v_cache: &CpuBuf,
    ancestry: &CpuBuf,
    prefix_len: usize,
    gen_len: usize,
    beams: usize,
    max_new: usize,
    heads: usize,
    hd: usize,
    key_start: usize,
    out: &CpuBuf,
) {
    let total_len = prefix_len + gen_len;
    let hd2 = hd / 2;
    let dim2 = heads * hd2;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let lut = f16_lut();

    let qg = q.0.borrow();
    let qs = &as_f32(&qg)[..beams * heads * hd];
    let kg = k_cache.0.borrow();
    let ks = &kg[..];
    let vg = v_cache.0.borrow();
    let vs = &vg[..];
    let ag = ancestry.0.borrow();
    let anc = &ag[..];
    let mut og = out.0.borrow_mut();
    let os = &mut as_f32_mut(&mut og)[..beams * heads * hd];

    os.par_chunks_mut(hd).enumerate().for_each(|(idx, dst)| {
        if total_len <= key_start {
            dst.fill(0.0);
            return;
        }
        let head = idx % heads;
        let beam = idx / heads;
        let qrow = &qs[idx * hd..(idx + 1) * hd];
        let h_off2 = head * hd2;
        let n_keys = total_len - key_start;
        let mut phys = Vec::with_capacity(n_keys);
        let mut scores = Vec::with_capacity(n_keys);
        let mut mx = f32::NEG_INFINITY;
        for key in key_start..total_len {
            let krow_idx = if key < prefix_len {
                key
            } else {
                let g = key - prefix_len;
                prefix_len + g * beams + anc[beam * max_new + g] as usize
            };
            phys.push(krow_idx);
            let kbase2 = krow_idx * dim2 + h_off2;
            let mut dot = 0.0f32;
            for d2 in 0..hd2 {
                let word = ks[kbase2 + d2];
                let lo = lut[(word & 0xffff) as usize];
                let hi = lut[(word >> 16) as usize];
                let di = d2 * 2;
                dot += qrow[di] * lo + qrow[di + 1] * hi;
            }
            let s = dot * scale;
            scores.push(s);
            if s > mx {
                mx = s;
            }
        }
        let mut sum = 0.0f32;
        for s in &mut scores {
            let e = (*s - mx).exp();
            *s = e;
            sum += e;
        }
        let inv = if sum == 0.0 { 0.0 } else { 1.0 / sum };
        dst.fill(0.0);
        for (i, &krow_idx) in phys.iter().enumerate() {
            let w = scores[i] * inv;
            let vbase2 = krow_idx * dim2 + h_off2;
            for d2 in 0..hd2 {
                let word = vs[vbase2 + d2];
                let lo = lut[(word & 0xffff) as usize];
                let hi = lut[(word >> 16) as usize];
                let di = d2 * 2;
                dst[di] += w * lo;
                dst[di + 1] += w * hi;
            }
        }
    });
}
