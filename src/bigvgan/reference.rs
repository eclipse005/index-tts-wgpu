//! CPU reference execution for parity checks. Model loading stays in the parent module.
use super::*;

use crate::cpu_ops::{self, Conv1d};

impl Conv {
    fn forward(&self, x: &[f32], t_in: usize) -> Vec<f32> {
        let p = Conv1d::new(
            self.cin,
            self.cout,
            self.ks,
            self.dilation,
            1,
            (self.ks * self.dilation - self.dilation) / 2,
            t_in,
        );
        assert_eq!(p.t_out, t_in, "BigVGAN conv must preserve the time axis");
        let mut y = vec![0.0f32; self.cout * t_in];
        cpu_ops::conv1d(x, &self.w, Some(&self.b), &mut y, &p);
        y
    }
}

impl TransposedConv {
    fn forward(&self, x: &[f32], t_in: usize) -> Vec<f32> {
        let pad = (self.ks - self.stride) / 2;
        let t_out = (t_in - 1) * self.stride + self.ks - 2 * pad;
        let mut y = vec![0.0f32; self.cout * t_out];
        cpu_ops::conv_transpose1d(
            x,
            &self.w,
            Some(&self.b),
            &mut y,
            self.cin,
            self.cout,
            self.ks,
            self.stride,
            pad,
            t_in,
        );
        y
    }
}

impl Activation1d {
    /// Fused per-channel `upsample2 -> snake_beta -> downsample2` in one
    /// L2-resident buffer per channel (avoids 3 DRAM passes over `[C, 2T]`).
    fn forward(&self, x: &[f32], channels: usize, t_in: usize, logscale: bool) -> Vec<f32> {
        use rayon::prelude::*;
        const UP_KS: usize = 12;
        const STRIDE: usize = 2;
        const UP_PAD: usize = 5;
        const CROP: usize = 15;
        const DN_PAD_LEFT: usize = 5;
        const DN_PAD_RIGHT: usize = 6;
        let t_up_pad = t_in + 2 * UP_PAD;
        let t_up_raw = (t_up_pad - 1) * STRIDE + UP_KS;
        let t_up = 2 * t_in;
        let t_dn_pad = t_up + DN_PAD_LEFT + DN_PAD_RIGHT;

        let mut up_f = [0.0f32; UP_KS];
        for k in 0..UP_KS {
            up_f[k] = self.up_filter[k] * STRIDE as f32;
        }
        let mut dn_f = [0.0f32; UP_KS];
        dn_f.copy_from_slice(&self.down_filter[..UP_KS]);

        let mut down = vec![0.0f32; channels * t_in];
        down.par_chunks_mut(t_in)
            .enumerate()
            .for_each(|(c, out)| {
                let src = &x[c * t_in..(c + 1) * t_in];
                let a = if logscale { self.alpha[c].exp() } else { self.alpha[c] };
                let b = match self.beta.as_deref() {
                    Some(beta) => {
                        let v = if logscale { beta[c].exp() } else { beta[c] };
                        v + 1e-9
                    }
                    None => a + 1e-9,
                };
                let inv_b = 1.0 / b;

                let mut up = vec![0.0f32; t_up];
                if t_in >= 32 {
                    let up_mid_end = t_up_pad - CROP;
                    for ti in 0..CROP {
                        let value = if ti < UP_PAD { src[0] } else { src[ti - UP_PAD] };
                        let base = ti * STRIDE;
                        for kk in 0..UP_KS {
                            let dst = base + kk;
                            if dst >= CROP && dst < t_up_raw - CROP {
                                up[dst - CROP] += value * up_f[kk];
                            }
                        }
                    }
                    for ti in CROP..up_mid_end {
                        let value = src[ti - UP_PAD];
                        let out_base = ti * STRIDE - CROP;
                        let dst = &mut up[out_base..out_base + UP_KS];
                        for kk in 0..UP_KS {
                            dst[kk] += value * up_f[kk];
                        }
                    }
                    for ti in up_mid_end..t_up_pad {
                        let value = if ti < UP_PAD + t_in { src[ti - UP_PAD] } else { src[t_in - 1] };
                        let base = ti * STRIDE;
                        for kk in 0..UP_KS {
                            let dst = base + kk;
                            if dst >= CROP && dst < t_up_raw - CROP {
                                up[dst - CROP] += value * up_f[kk];
                            }
                        }
                    }
                } else {
                    for ti in 0..t_up_pad {
                        let value = if ti < UP_PAD {
                            src[0]
                        } else if ti < UP_PAD + t_in {
                            src[ti - UP_PAD]
                        } else {
                            src[t_in - 1]
                        };
                        if value == 0.0 {
                            continue;
                        }
                        let base = ti * STRIDE;
                        for kk in 0..UP_KS {
                            let dst = base + kk;
                            if dst >= CROP && dst < t_up_raw - CROP {
                                up[dst - CROP] += value * up_f[kk];
                            }
                        }
                    }
                }
                for v in &mut up {
                    let s = (*v * a).sin();
                    *v += s * s * inv_b;
                }
                let first = up[0];
                let last = up[t_up - 1];
                if t_in >= 32 {
                    for t in 0..3 {
                        let base = t * STRIDE;
                        let mut acc = 0.0f32;
                        for kk in 0..UP_KS {
                            let p = base + kk;
                            let sample = if p < DN_PAD_LEFT { first } else { up[p - DN_PAD_LEFT] };
                            acc += sample * dn_f[kk];
                        }
                        out[t] = acc;
                    }
                    for t in 3..(t_in - 4) {
                        let s_base = t * STRIDE - DN_PAD_LEFT;
                        let seg = &up[s_base..s_base + UP_KS];
                        let mut acc = 0.0f32;
                        for kk in 0..UP_KS {
                            acc += seg[kk] * dn_f[kk];
                        }
                        out[t] = acc;
                    }
                    for t in (t_in - 4)..t_in {
                        let base = t * STRIDE;
                        let mut acc = 0.0f32;
                        for kk in 0..UP_KS {
                            let p = base + kk;
                            let sample = if p < DN_PAD_LEFT + t_up {
                                up[p - DN_PAD_LEFT]
                            } else {
                                let _ = t_dn_pad;
                                last
                            };
                            acc += sample * dn_f[kk];
                        }
                        out[t] = acc;
                    }
                } else {
                    for (t, slot) in out.iter_mut().enumerate() {
                        let base = t * STRIDE;
                        let mut acc = 0.0f32;
                        for kk in 0..UP_KS {
                            let p = base + kk;
                            let sample = if p < DN_PAD_LEFT {
                                first
                            } else if p < DN_PAD_LEFT + t_up {
                                up[p - DN_PAD_LEFT]
                            } else {
                                let _ = t_dn_pad;
                                last
                            };
                            acc += sample * dn_f[kk];
                        }
                        *slot = acc;
                    }
                }
            });
        down
    }
}

impl AmpBlock {
    fn forward(&self, x: &[f32], channels: usize, t: usize, logscale: bool) -> Vec<f32> {
        let mut cur = x.to_vec();
        for (i, (c1, c2)) in self.convs1.iter().zip(&self.convs2).enumerate() {
            let xt = self.acts[2 * i].forward(&cur, channels, t, logscale);
            let xt = c1.forward(&xt, t);
            let xt = self.acts[2 * i + 1].forward(&xt, channels, t, logscale);
            let mut xt = c2.forward(&xt, t);
            cpu_ops::add_into(&mut xt, &cur);
            cur = xt;
        }
        cur
    }
}

impl BigVgan {
    /// `forward`: `(n_mels, frames)` mel -> waveform samples.
    pub fn forward(&self, mel: &[f32], frames: usize) -> Result<Vec<f32>> {
        self.forward_traced(mel, frames, |_, _, _, _| {})
    }

    /// Same graph, calling `trace(name, data, channels, frames)` after each
    /// stage so the parity tests can bisect a mismatch.
    pub fn forward_traced<F>(&self, mel: &[f32], frames: usize, mut trace: F) -> Result<Vec<f32>>
    where
        F: FnMut(&str, &[f32], usize, usize),
    {
        let bands = self.cfg.num_mels;
        if mel.len() != bands * frames {
            bail!("BigVGAN: {} mel values for {bands} x {frames}", mel.len());
        }
        let logscale = self.logscale();
        let mut x = self.conv_pre.forward(mel, frames);
        trace("bg_conv_pre", &x, self.conv_pre.cout, frames);

        let kernels = self.cfg.resblock_kernel_sizes.len();
        let mut t = frames;
        for i in 0..self.ups.len() {
            x = self.ups[i].forward(&x, t);
            t *= self.ups[i].stride;
            trace(&format!("bg_up{i}"), &x, self.ups[i].cout, t);

            let channels = self.ups[i].cout;
            let mut acc: Option<Vec<f32>> = None;
            for j in 0..kernels {
                let block = &self.resblocks[i * kernels + j];
                let y = block.forward(&x, channels, t, logscale);
                match &mut acc {
                    None => acc = Some(y),
                    Some(sum) => cpu_ops::add_into(sum, &y),
                }
            }
            let mut sum = acc.context("BigVGAN: no resblocks")?;
            let inv = 1.0 / kernels as f32;
            for value in sum.iter_mut() {
                *value *= inv;
            }
            trace(&format!("bg_res{i}"), &sum, channels, t);
            x = sum;
        }

        let channels = self.ups.last().map_or(0, |u| u.cout);
        x = self.activation_post.forward(&x, channels, t, logscale);
        trace("bg_post_act", &x, channels, t);
        x = self.conv_post.forward(&x, t);
        trace("bg_conv_post", &x, 1, t);
        if self.cfg.use_tanh_at_final {
            for value in x.iter_mut() {
                *value = value.tanh();
            }
        } else {
            cpu_ops::clamp(&mut x, -1.0, 1.0);
        }
        trace("bg_wav", &x, 1, t);
        Ok(x)
    }
}
