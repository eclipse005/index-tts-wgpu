//! Semantic codec decoder (EnhancedCodec / MaskGCT `codec.pth`).
//!
//! `decode(codes)` = quantizer vq2emb (codebook + weight-normed 1x1 conv) ->
//! Vocos ConvNeXt backbone (embed conv7 + LN + 12 blocks + final LN) ->
//! Linear(384,1024) -> nearest x2 upsample -> Conv1d(1024,1024,3,pad1).
//! All activations are time-major `[T, C]`.

use anyhow::{bail, Result};
use std::path::Path;

use crate::nn::Nn;
use crate::weights::{self, Weights};

pub struct Codec {
    codebook: Vec<f32>, // [8192, 8]
    out_proj: crate::nn::Lin16,
    embed: crate::nn::Conv16,
    norm_w: wgpu::Buffer,
    norm_b: wgpu::Buffer,
    blocks: Vec<Block>,
    final_w: wgpu::Buffer,
    final_b: wgpu::Buffer,
    lin: crate::nn::Lin16,
    up: crate::nn::Conv16,
}

struct Block {
    dw_w: Vec<f32>,
    dw_b: Vec<f32>,
    ln_w: wgpu::Buffer,
    ln_b: wgpu::Buffer,
    pw1: crate::nn::Lin16,
    pw2: crate::nn::Lin16,
}

const HIDDEN: usize = 1024;
const DIM: usize = 384;
const INTER: usize = 2048;
const LAYERS: usize = 12;
const LN_EPS: f32 = 1e-6;

impl Codec {
    pub fn load(nn: &Nn, path: &Path) -> Result<Self> {
        let w = Weights::open(path)?;
        let codebook = w.require("quantizer.quantizers.0.codebook.weight")?.data.to_vec();
        if codebook.len() != 8192 * 8 {
            bail!("codebook is {} values", codebook.len());
        }
        // out_project: weight-normed Conv1d(8 -> 1024, k=1)
        let g = w.require("quantizer.quantizers.0.out_project.weight_g")?.data.to_vec();
        let v = w.require("quantizer.quantizers.0.out_project.weight_v")?;
        let folded = weights::fold_weight_norm(&g, v, "out_project")?;
        let b = w.require("quantizer.quantizers.0.out_project.bias")?;
        let out_proj = nn.lin16(
            &weights::View { shape: vec![HIDDEN, 8], data: &folded },
            Some(&b),
            false,
        )?;

        let embed_w = w.require("decoder.0.embed.weight")?;
        let embed_b = w.require("decoder.0.embed.bias")?;
        let embed = nn.conv16(embed_w.data, Some(embed_b.data), DIM, HIDDEN, 7)?;
        let norm_w = nn.upload(w.require("decoder.0.norm.weight")?.data, "codec.norm_w");
        let norm_b = nn.upload(w.require("decoder.0.norm.bias")?.data, "codec.norm_b");

        let mut blocks = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            let p = format!("decoder.0.convnext.{i}");
            let dw = w.require(&format!("{p}.dwconv.weight"))?;
            let dw_b = w.require(&format!("{p}.dwconv.bias"))?.data.to_vec();
            let gamma = w.require(&format!("{p}.gamma"))?.data.to_vec();
            let ln_w = nn.upload(w.require(&format!("{p}.norm.weight"))?.data, "codec.ln_w");
            let ln_b = nn.upload(w.require(&format!("{p}.norm.bias"))?.data, "codec.ln_b");
            let pw1_w = w.require(&format!("{p}.pwconv1.weight"))?;
            let pw1_b = w.require(&format!("{p}.pwconv1.bias"))?;
            let pw1 = nn.lin16(&pw1_w, Some(&pw1_b), false)?;
            // fold gamma into pwconv2 (output rows)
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
                &weights::View { shape: vec![DIM, INTER], data: &scaled },
                Some(&weights::View { shape: vec![DIM], data: &bias }),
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
        let final_w = nn.upload(w.require("decoder.0.final_layer_norm.weight")?.data, "codec.final_w");
        let final_b = nn.upload(w.require("decoder.0.final_layer_norm.bias")?.data, "codec.final_b");
        let lin_w = w.require("decoder.1.weight")?;
        let lin_b = w.require("decoder.1.bias")?;
        let lin = nn.lin16(&lin_w, Some(&lin_b), false)?;
        let up_w = w.require("up.weight")?;
        let up_b = w.require("up.bias")?;
        let up = nn.conv16(up_w.data, Some(up_b.data), HIDDEN, HIDDEN, 3)?;
        Ok(Self { codebook, out_proj, embed, norm_w, norm_b, blocks, final_w, final_b, lin, up })
    }

    /// Debug helper: run decode and return intermediate time-major buffers.
    pub fn debug_steps(&self, nn: &Nn, codes: &[u32]) -> Result<Vec<(String, Vec<f32>)>> {
        let t = codes.len();
        let mut x0 = vec![0.0f32; t * 8];
        for (i, &c) in codes.iter().enumerate() {
            x0[i * 8..(i + 1) * 8].copy_from_slice(&self.codebook[c as usize * 8..(c as usize + 1) * 8]);
        }
        let x = nn.upload(&x0, "dbg.embed");
        let a = nn.alloc(t * self.out_proj.npad, "dbg.a");
        let b = nn.alloc(t * DIM, "dbg.b");
        let c = nn.alloc(t * DIM, "dbg.c");
        let d = nn.alloc(t * INTER, "dbg.d");
        let e = nn.alloc(t * INTER, "dbg.e");
        let mut f = nn.alloc(t * DIM, "dbg.f");
        let mut out = Vec::new();
        let mut batch = nn.batch("dbg");
        nn.linear(&mut batch, &x, t, &self.out_proj, &a, false);
        batch.finish();
        let raw = nn.download(&a, t * self.out_proj.npad)?;
        let mut vq = vec![0.0f32; t * HIDDEN];
        for r in 0..t {
            vq[r * HIDDEN..(r + 1) * HIDDEN].copy_from_slice(&raw[r * self.out_proj.npad..r * self.out_proj.npad + HIDDEN]);
        }
        out.push(("vq".to_string(), vq));
        let mut batch = nn.batch("dbg2");
        nn.conv1d(&mut batch, &a, t, &self.embed, &b, false);
        batch.finish();
        out.push(("embed".to_string(), nn.download(&b, t * DIM)?));
        let mut batch = nn.batch("dbg3");
        nn.layernorm(&mut batch, &b, t, DIM, &self.norm_w, &self.norm_b, &c, LN_EPS);
        batch.finish();
        let n0 = nn.download(&c, t * DIM)?;
        out.push(("norm0".to_string(), n0));
        let (mut cur, other) = (c, b);
        for (i, blk) in self.blocks.iter().enumerate() {
            let mut batch = nn.batch("dbgblk");
            nn.dwconv1d(&mut batch, &cur, t, DIM, 7, &blk.dw_w, &blk.dw_b, &other);
            nn.layernorm(&mut batch, &other, t, DIM, &blk.ln_w, &blk.ln_b, &f, LN_EPS);
            nn.linear(&mut batch, &f, t, &blk.pw1, &d, false);
            nn.gelu(&mut batch, &d, t * INTER, &e);
            nn.linear(&mut batch, &e, t, &blk.pw2, &other, false);
            nn.axpy(&mut batch, &cur, &other, 1.0, t * DIM, &f);
            batch.finish();
            std::mem::swap(&mut cur, &mut f);
            if i == 0 || i == 1 || i == 11 {
                out.push((format!("block{i}"), nn.download(&cur, t * DIM)?));
            }
        }
        let mut batch = nn.batch("dbgfl");
        nn.layernorm(&mut batch, &cur, t, DIM, &self.final_w, &self.final_b, &other, LN_EPS);
        batch.finish();
        out.push(("final_ln".to_string(), nn.download(&other, t * DIM)?));
        let z = nn.alloc(t * self.lin.npad, "dbg.z");
        let mut batch = nn.batch("dbglin");
        nn.linear(&mut batch, &other, t, &self.lin, &z, false);
        batch.finish();
        let raw = nn.download(&z, t * self.lin.npad)?;
        let mut lin = vec![0.0f32; t * HIDDEN];
        for r in 0..t {
            lin[r * HIDDEN..(r + 1) * HIDDEN].copy_from_slice(&raw[r * self.lin.npad..r * self.lin.npad + HIDDEN]);
        }
        out.push(("lin".to_string(), lin));
        let up_in = nn.alloc(2 * t * HIDDEN, "dbg.up_in");
        let outb = nn.alloc(2 * t * HIDDEN, "dbg.out");
        let mut batch = nn.batch("dbgup");
        nn.upsample2(&mut batch, &z, t, HIDDEN, &up_in);
        batch.finish();
        out.push(("upsample".to_string(), nn.download(&up_in, 2 * t * HIDDEN)?));
        let mut batch = nn.batch("dbgup2");
        nn.conv1d(&mut batch, &up_in, 2 * t, &self.up, &outb, false);
        batch.finish();
        out.push(("final".to_string(), nn.download(&outb, 2 * t * HIDDEN)?));
        Ok(out)
    }

    /// codes (len T) -> quantized features `[2T, 1024]` (row-major).
    pub fn decode(&self, nn: &Nn, codes: &[u32]) -> Result<Vec<f32>> {
        let t = codes.len();
        if t == 0 {
            bail!("codec: empty codes");
        }
        let mut x0 = vec![0.0f32; t * 8];
        for (i, &c) in codes.iter().enumerate() {
            let c = c as usize;
            if c >= 8192 {
                bail!("codec: code {c} out of range");
            }
            x0[i * 8..(i + 1) * 8].copy_from_slice(&self.codebook[c * 8..(c + 1) * 8]);
        }
        let x = nn.upload(&x0, "codec.embed");
        let a = nn.alloc(t * self.out_proj.npad, "codec.a");
        let b = nn.alloc(t * DIM, "codec.b");
        let c = nn.alloc(t * DIM, "codec.c");
        let d = nn.alloc(t * INTER, "codec.d");
        let e = nn.alloc(t * INTER, "codec.e");
        let mut f = nn.alloc(t * DIM, "codec.f");
        let mut batch = nn.batch("codec");
        // out_project
        nn.linear(&mut batch, &x, t, &self.out_proj, &a, false);
        // embed conv
        nn.conv1d(&mut batch, &a, t, &self.embed, &b, false);
        nn.layernorm(&mut batch, &b, t, DIM, &self.norm_w, &self.norm_b, &c, LN_EPS);
        let (mut cur, other) = (c, b);
        for blk in &self.blocks {
            nn.dwconv1d(&mut batch, &cur, t, DIM, 7, &blk.dw_w, &blk.dw_b, &other);
            nn.layernorm(&mut batch, &other, t, DIM, &blk.ln_w, &blk.ln_b, &f, LN_EPS);
            nn.linear(&mut batch, &f, t, &blk.pw1, &d, false);
            nn.gelu(&mut batch, &d, t * INTER, &e);
            nn.linear(&mut batch, &e, t, &blk.pw2, &other, false);
            // residual add: new_cur = cur + other
            nn.axpy(&mut batch, &cur, &other, 1.0, t * DIM, &f);
            std::mem::swap(&mut cur, &mut f);
        }
        nn.layernorm(&mut batch, &cur, t, DIM, &self.final_w, &self.final_b, &other, LN_EPS);
        let z = nn.alloc(t * self.lin.npad, "codec.z");
        nn.linear(&mut batch, &other, t, &self.lin, &z, false);
        let up_in = nn.alloc(2 * t * HIDDEN, "codec.up_in");
        nn.upsample2(&mut batch, &z, t, HIDDEN, &up_in);
        let out = nn.alloc(2 * t * HIDDEN, "codec.out");
        nn.conv1d(&mut batch, &up_in, 2 * t, &self.up, &out, false);
        batch.finish();
        let mut data = nn.download(&out, 2 * t * HIDDEN)?;
        // out is padded to cout_pad = 1024 (already multiple of 4), no-op
        if self.up.cout_pad != HIDDEN {
            let mut unpad = vec![0.0f32; 2 * t * HIDDEN];
            for r in 0..2 * t {
                unpad[r * HIDDEN..(r + 1) * HIDDEN]
                    .copy_from_slice(&data[r * self.up.cout_pad..r * self.up.cout_pad + HIDDEN]);
            }
            data = unpad;
        }
        Ok(data)
    }
}
