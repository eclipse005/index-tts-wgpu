//! MaskGCT `RepCodec` semantic codec for IndexTTS-2.0 (`semantic_codec_model.safetensors`).
//!
//! `quantize(w2v_emb)` = Vocos ConvNeXt encoder (`embed conv7 + LN + 12 blocks + final LN`) ->
//! `Linear(384, 1024)` -> weight-normed `in_project` (`1024 -> 8`) -> L2-normalized nearest
//! codebook lookup (`[8192, 8]`) -> weight-normed `out_project` (`8 -> 1024`).
//! `vq2emb(codes)` = codebook lookup + `out_project` (`[T, 1024]`).

use anyhow::{bail, Result};
use rayon::prelude::*;
use std::path::Path;

use crate::nn::Nn;
use crate::weights::{self, Weights};

const HIDDEN: usize = 1024;
const DIM: usize = 384;
const INTER: usize = 2048;
const CODEBOOK_SIZE: usize = 8192;
const CODE_DIM: usize = 8;
const LAYERS: usize = 12;
const LN_EPS: f32 = 1e-6;

struct Block {
    dw_w: Vec<f32>,
    dw_b: Vec<f32>,
    ln_w: wgpu::Buffer,
    ln_b: wgpu::Buffer,
    pw1: crate::nn::Lin16,
    pw2: crate::nn::Lin16,
}

pub struct CodecV2 {
    embed: crate::nn::Conv16,
    norm_w: wgpu::Buffer,
    norm_b: wgpu::Buffer,
    blocks: Vec<Block>,
    final_w: wgpu::Buffer,
    final_b: wgpu::Buffer,
    enc_lin: crate::nn::Lin16,
    in_proj: crate::nn::Lin16,
    out_proj: crate::nn::Lin16,
    codebook: Vec<f32>,      // [8192, 8]
    codebook_norm: Vec<f32>, // L2-normalized [8192, 8]
}

fn l2_normalize_rows(src: &[f32], dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; src.len()];
    for (i, row) in src.chunks_exact(dim).enumerate() {
        let norm = row.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-12);
        let inv = 1.0 / norm;
        let dst = &mut out[i * dim..(i + 1) * dim];
        for d in 0..dim {
            dst[d] = row[d] * inv;
        }
    }
    out
}

impl CodecV2 {
    pub fn load(nn: &Nn, path: &Path) -> Result<Self> {
        let w = Weights::open(path)?;
        let codebook = w
            .require("quantizer.quantizers.0.codebook.weight")?
            .data
            .to_vec();
        if codebook.len() != CODEBOOK_SIZE * CODE_DIM {
            bail!("codec_v2 codebook len {} != {}", codebook.len(), CODEBOOK_SIZE * CODE_DIM);
        }
        let codebook_norm = l2_normalize_rows(&codebook, CODE_DIM);

        let ig = w.require("quantizer.quantizers.0.in_project.weight_g")?.data.to_vec();
        let iv = w.require("quantizer.quantizers.0.in_project.weight_v")?;
        let in_folded = weights::fold_weight_norm(&ig, iv, "in_project")?;
        let ib = w.require("quantizer.quantizers.0.in_project.bias")?;
        let in_proj = nn.lin16(
            &weights::View {
                shape: vec![CODE_DIM, HIDDEN],
                data: &in_folded,
            },
            Some(&ib),
            false,
        )?;

        let og = w.require("quantizer.quantizers.0.out_project.weight_g")?.data.to_vec();
        let ov = w.require("quantizer.quantizers.0.out_project.weight_v")?;
        let out_folded = weights::fold_weight_norm(&og, ov, "out_project")?;
        let ob = w.require("quantizer.quantizers.0.out_project.bias")?;
        let out_proj = nn.lin16(
            &weights::View {
                shape: vec![HIDDEN, CODE_DIM],
                data: &out_folded,
            },
            Some(&ob),
            false,
        )?;

        let embed_w = w.require("encoder.0.embed.weight")?;
        let embed_b = w.require("encoder.0.embed.bias")?;
        let embed = nn.conv16(embed_w.data, Some(embed_b.data), DIM, HIDDEN, 7)?;
        let norm_w = nn.upload(w.require("encoder.0.norm.weight")?.data, "codecv2.norm_w");
        let norm_b = nn.upload(w.require("encoder.0.norm.bias")?.data, "codecv2.norm_b");

        let mut blocks = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            let p = format!("encoder.0.convnext.{i}");
            let dw = w.require(&format!("{p}.dwconv.weight"))?;
            let dw_b = w.require(&format!("{p}.dwconv.bias"))?.data.to_vec();
            let gamma = w.require(&format!("{p}.gamma"))?.data.to_vec();
            let ln_w = nn.upload(w.require(&format!("{p}.norm.weight"))?.data, "codecv2.ln_w");
            let ln_b = nn.upload(w.require(&format!("{p}.norm.bias"))?.data, "codecv2.ln_b");
            let pw1_w = w.require(&format!("{p}.pwconv1.weight"))?;
            let pw1_b = w.require(&format!("{p}.pwconv1.bias"))?;
            let pw1 = nn.lin16(&pw1_w, Some(&pw1_b), false)?;
            let pw2_w = w.require(&format!("{p}.pwconv2.weight"))?;
            let pw2_b = w.require(&format!("{p}.pwconv2.bias"))?;
            let mut scaled = pw2_w.data.to_vec();
            for o in 0..DIM {
                for c in 0..INTER {
                    scaled[o * INTER + c] *= gamma[o];
                }
            }
            let mut bias = pw2_b.data.to_vec();
            for o in 0..DIM {
                bias[o] *= gamma[o];
            }
            let pw2 = nn.lin16(
                &weights::View {
                    shape: vec![DIM, INTER],
                    data: &scaled,
                },
                Some(&weights::View {
                    shape: vec![DIM],
                    data: &bias,
                }),
                false,
            )?;
            blocks.push(Block {
                dw_w: dw.data.to_vec(),
                dw_b,
                ln_w,
                ln_b,
                pw1,
                pw2,
            });
        }

        let final_w = nn.upload(
            w.require("encoder.0.final_layer_norm.weight")?.data,
            "codecv2.final_w",
        );
        let final_b = nn.upload(
            w.require("encoder.0.final_layer_norm.bias")?.data,
            "codecv2.final_b",
        );
        let lin_w = w.require("encoder.1.weight")?;
        let lin_b = w.require("encoder.1.bias")?;
        let enc_lin = nn.lin16(&lin_w, Some(&lin_b), false)?;

        Ok(Self {
            embed,
            norm_w,
            norm_b,
            blocks,
            final_w,
            final_b,
            enc_lin,
            in_proj,
            out_proj,
            codebook,
            codebook_norm,
        })
    }

    /// `quantizer.vq2emb(codes)` -> `[T, 1024]` row-major.
    pub fn vq2emb(&self, nn: &Nn, codes: &[u32]) -> Result<Vec<f32>> {
        let t = codes.len();
        if t == 0 {
            bail!("codec_v2.vq2emb: empty codes");
        }
        let mut emb8 = vec![0.0f32; t * CODE_DIM];
        for (i, &c) in codes.iter().enumerate() {
            let idx = c as usize;
            if idx >= CODEBOOK_SIZE {
                bail!("codec_v2.vq2emb: code {idx} out of range");
            }
            emb8[i * CODE_DIM..(i + 1) * CODE_DIM]
                .copy_from_slice(&self.codebook[idx * CODE_DIM..(idx + 1) * CODE_DIM]);
        }
        let x = nn.upload(&emb8, "codecv2.vq_in");
        let y = nn.alloc(t * self.out_proj.npad, "codecv2.vq_out");
        let mut batch = nn.batch("codecv2.vq2emb");
        nn.linear(&mut batch, &x, t, &self.out_proj, &y, false);
        batch.finish();
        let raw = nn.download(&y, t * self.out_proj.npad)?;
        if self.out_proj.npad == HIDDEN {
            return Ok(raw);
        }
        let mut out = vec![0.0f32; t * HIDDEN];
        for r in 0..t {
            out[r * HIDDEN..(r + 1) * HIDDEN]
                .copy_from_slice(&raw[r * self.out_proj.npad..r * self.out_proj.npad + HIDDEN]);
        }
        Ok(out)
    }

    /// `RepCodec.quantize(w2v_emb)` for `[T, 1024]` -> `(codes [T], s_ref [T, 1024])`.
    pub fn quantize(&self, nn: &Nn, w2v_emb: &[f32], t: usize) -> Result<(Vec<u32>, Vec<f32>)> {
        if w2v_emb.len() != t * HIDDEN {
            bail!(
                "codec_v2.quantize: expected len {} for t={t}, got {}",
                t * HIDDEN,
                w2v_emb.len()
            );
        }
        let x = nn.upload(w2v_emb, "codecv2.enc_in");
        let b = nn.alloc(t * DIM, "codecv2.b");
        let c = nn.alloc(t * DIM, "codecv2.c");
        let d = nn.alloc(t * INTER, "codecv2.d");
        let e = nn.alloc(t * INTER, "codecv2.e");
        let mut f = nn.alloc(t * DIM, "codecv2.f");
        let enc_out = nn.alloc(t * self.enc_lin.npad, "codecv2.enc_out");
        let ze_buf = nn.alloc(t * self.in_proj.npad, "codecv2.ze");

        let mut batch = nn.batch("codecv2.quantize_enc");
        nn.conv1d(&mut batch, &x, t, &self.embed, &b, false);
        nn.layernorm(&mut batch, &b, t, DIM, &self.norm_w, &self.norm_b, &c, LN_EPS);
        let (mut cur, other) = (c, b);
        for blk in &self.blocks {
            nn.dwconv1d(&mut batch, &cur, t, DIM, 7, &blk.dw_w, &blk.dw_b, &other);
            nn.layernorm(&mut batch, &other, t, DIM, &blk.ln_w, &blk.ln_b, &f, LN_EPS);
            nn.linear(&mut batch, &f, t, &blk.pw1, &d, false);
            nn.gelu(&mut batch, &d, t * INTER, &e);
            nn.linear(&mut batch, &e, t, &blk.pw2, &other, false);
            nn.axpy(&mut batch, &cur, &other, 1.0, t * DIM, &f);
            std::mem::swap(&mut cur, &mut f);
        }
        nn.layernorm(&mut batch, &cur, t, DIM, &self.final_w, &self.final_b, &other, LN_EPS);
        nn.linear(&mut batch, &other, t, &self.enc_lin, &enc_out, false);
        nn.linear(&mut batch, &enc_out, t, &self.in_proj, &ze_buf, false);
        batch.finish();

        let ze_raw = nn.download(&ze_buf, t * self.in_proj.npad)?;
        let mut ze = vec![0.0f32; t * CODE_DIM];
        for r in 0..t {
            ze[r * CODE_DIM..(r + 1) * CODE_DIM]
                .copy_from_slice(&ze_raw[r * self.in_proj.npad..r * self.in_proj.npad + CODE_DIM]);
        }
        let ze_norm = l2_normalize_rows(&ze, CODE_DIM);
        let cb_norm = &self.codebook_norm;
        let codes: Vec<u32> = ze_norm
            .par_chunks_exact(CODE_DIM)
            .map(|e_row| {
                let e2: f32 = e_row.iter().map(|&v| v * v).sum();
                let mut best_idx = 0u32;
                let mut best_neg_dist = f32::NEG_INFINITY;
                for (idx, c_row) in cb_norm.chunks_exact(CODE_DIM).enumerate() {
                    let mut dot = 0.0f32;
                    let mut c2 = 0.0f32;
                    for d in 0..CODE_DIM {
                        dot += e_row[d] * c_row[d];
                        c2 += c_row[d] * c_row[d];
                    }
                    let neg_dist = -(e2 - 2.0 * dot + c2);
                    if neg_dist > best_neg_dist {
                        best_neg_dist = neg_dist;
                        best_idx = idx as u32;
                    }
                }
                best_idx
            })
            .collect();
        let s_ref = self.vq2emb(nn, &codes)?;
        Ok((codes, s_ref))
    }
}
