//! s2mel: length regulator + CFM DiT (13 layers, 25 Euler steps, CFG 0.7) + WaveNet head.

use anyhow::Result;
use std::path::Path;

use crate::nn::{Conv16, Lin16, Nn};
use crate::weights::{self, View, Weights};

const HIDDEN: usize = 512;
const HEADS: usize = 8;
const HD: usize = 64;
const DEPTH: usize = 13;
const FF: usize = 1536;
const MEL: usize = 80;
const RMS_EPS: f32 = 1e-5;

pub struct LengthRegulator {
    proj: Lin16,
    convs: Vec<Conv16>,
    gn_w: Vec<wgpu::Buffer>,
    gn_b: Vec<wgpu::Buffer>,
    out_conv: Conv16,
}

struct Block {
    wqkv: Lin16,
    wo: Lin16,
    w1: Lin16,
    w3: Lin16,
    w2: Lin16,
    attn_proj: Lin16,
    attn_w: wgpu::Buffer,
    ffn_proj: Lin16,
    ffn_w: wgpu::Buffer,
    skip_a: Lin16, // 512 -> 512 (x part)
    skip_b: Lin16, // 512 -> 512 (skip part)
}

struct WaveNet {
    in_layers: Vec<Conv16>,
    res_skip: Vec<Conv16>,
    cond: Lin16,
}

pub struct S2Mel {
    pub lr: LengthRegulator,
    cond_proj: Lin16,
    cond_proj_b: Vec<f32>,
    merge: [Lin16; 4],
    t0: [Lin16; 2],
    t2: [Lin16; 2],
    blocks: Vec<Block>,
    norm_proj: Lin16,
    norm_w: wgpu::Buffer,
    skip_a: Lin16,
    skip_b: Lin16,
    conv1: Lin16,
    wn: WaveNet,
    res_proj: Lin16,
    final_lin: Lin16,
    final_ada: Lin16,
    conv2: Lin16,
    gpt_layer: Option<[Lin16; 3]>,
    ones512: wgpu::Buffer,
    zeros512: wgpu::Buffer,
}

fn lin(w: &Weights, prefix: &str, bias: bool) -> Result<(Vec<f32>, Vec<f32>, usize, usize)> {
    let wv = w.require(&format!("{prefix}.weight"))?;
    let (n, k) = (wv.shape[0], wv.shape[1]);
    let b = if bias {
        w.require(&format!("{prefix}.bias"))?.data.to_vec()
    } else {
        vec![0.0f32; n]
    };
    Ok((wv.data.to_vec(), b, n, k))
}

fn lin16(nn: &Nn, w: &Weights, prefix: &str, bias: bool) -> Result<Lin16> {
    let (data, b, n, k) = lin(w, prefix, bias)?;
    nn.lin16(
        &View { shape: vec![n, k], data: &data },
        Some(&View { shape: vec![n], data: &b }),
        false,
    )
}

fn folded_conv(nn: &Nn, w: &Weights, prefix: &str) -> Result<Conv16> {
    let g = w.require(&format!("{prefix}.weight_g"))?.data.to_vec();
    let v = w.require(&format!("{prefix}.weight_v"))?;
    let (cout, cin, ks) = (v.shape[0], v.shape[1], v.shape[2]);
    let folded = weights::fold_weight_norm(&g, v, prefix)?;
    let b = w.require(&format!("{prefix}.bias"))?.data.to_vec();
    nn.conv16(&folded, Some(&b), cout, cin, ks)
}

fn folded_lin(nn: &Nn, w: &Weights, prefix: &str) -> Result<Lin16> {
    let g = w.require(&format!("{prefix}.weight_g"))?.data.to_vec();
    let v = w.require(&format!("{prefix}.weight_v"))?;
    let (n, k) = (v.shape[0], v.shape[1]);
    let folded = weights::fold_weight_norm(&g, v, prefix)?;
    let b = w.require(&format!("{prefix}.bias"))?.data.to_vec();
    nn.lin16(
        &View { shape: vec![n, k], data: &folded },
        Some(&View { shape: vec![n], data: &b }),
        false,
    )
}

impl LengthRegulator {
    fn load(nn: &Nn, w: &Weights) -> Result<Self> {
        let proj = lin16(nn, w, "content_in_proj", true)?;
        let mut convs = Vec::new();
        let mut gn_w = Vec::new();
        let mut gn_b = Vec::new();
        for (ci, gi) in [(0usize, 1usize), (3, 4), (6, 7), (9, 10)] {
            let cw = w.require(&format!("model.{ci}.weight"))?;
            let cb = w.require(&format!("model.{ci}.bias"))?;
            convs.push(nn.conv16(cw.data, Some(cb.data), 512, 512, 3)?);
            gn_w.push(nn.upload(w.require(&format!("model.{gi}.weight"))?.data, "lr.gn_w"));
            gn_b.push(nn.upload(w.require(&format!("model.{gi}.bias"))?.data, "lr.gn_b"));
        }
        let ow = w.require("model.12.weight")?;
        let ob = w.require("model.12.bias")?;
        let out_conv = nn.conv16(ow.data, Some(ob.data), 512, 512, 1)?;
        Ok(Self { proj, convs, gn_w, gn_b, out_conv })
    }

    /// x `[t_in, 1024]` -> `[t_out, 512]` on the GPU.
    pub fn forward(&self, nn: &Nn, x: &wgpu::Buffer, t_in: usize, t_out: usize) -> Result<wgpu::Buffer> {
        let proj = nn.alloc(t_in * self.proj.npad, "lr.proj");
        let up = nn.alloc(t_out * 512, "lr.up");
        let a = nn.alloc(t_out * 512, "lr.a");
        let b = nn.alloc(t_out * 512, "lr.b");
        let c = nn.alloc(t_out * 512, "lr.c");
        let mut batch = nn.batch("lr");
        nn.linear(&mut batch, x, t_in, &self.proj, &proj, false);
        nn.upsample_to(&mut batch, &proj, t_in, t_out, 512, &up);
        let cur = up;
        let mut other = a;
        let mut spare = b;
        for i in 0..self.convs.len() {
            nn.conv1d(&mut batch, &cur, t_out, &self.convs[i], &other, false);
            nn.groupnorm1(&mut batch, &other, t_out, 512, &self.gn_w[i], &self.gn_b[i], &spare, 1e-5);
            // mish in place-ish: spare -> cur
            nn.mish(&mut batch, &spare, t_out * 512, &cur);
            std::mem::swap(&mut other, &mut spare);
        }
        nn.conv1d(&mut batch, &cur, t_out, &self.out_conv, &c, false);
        batch.finish();
        Ok(c)
    }
}

impl S2Mel {
    pub fn load(nn: &Nn, path: &Path) -> Result<Self> {
        let w = Weights::open(path)?;
        let lr = LengthRegulator::load(nn, &w)?;
        let p = "estimator";
        let cond_proj_b = w.require(&format!("{p}.cond_projection.bias"))?.data.to_vec();
        let cond_proj = lin16(nn, &w, &format!("{p}.cond_projection"), true)?;
        // cond_x_merge_linear(864 -> 512) split into x(80), prompt_x(80), cond(512), style(192)
        let mv = w.require(&format!("{p}.cond_x_merge_linear.weight"))?;
        let mb = w.require(&format!("{p}.cond_x_merge_linear.bias"))?;
        let split_lin = |col0: usize, cols: usize| -> Result<Lin16> {
            let mut part = vec![0.0f32; 512 * cols];
            for r in 0..512 {
                part[r * cols..(r + 1) * cols]
                    .copy_from_slice(&mv.data[r * 864 + col0..r * 864 + col0 + cols]);
            }
            let bias_view = View { shape: vec![512], data: mb.data };
            nn.lin16(
                &View { shape: vec![512, cols], data: &part },
                if col0 == 0 { Some(&bias_view) } else { None },
                false,
            )
        };
        let merge = [
            split_lin(0, 80)?,
            split_lin(80, 80)?,
            split_lin(160, 512)?,
            split_lin(672, 192)?,
        ];
        let t0 = [
            lin16(nn, &w, &format!("{p}.t_embedder.mlp.0"), true)?,
            lin16(nn, &w, &format!("{p}.t_embedder.mlp.2"), true)?,
        ];
        let t2 = [
            lin16(nn, &w, &format!("{p}.t_embedder2.mlp.0"), true)?,
            lin16(nn, &w, &format!("{p}.t_embedder2.mlp.2"), true)?,
        ];
        let mut blocks = Vec::new();
        for i in 0..DEPTH {
            let lp = format!("{p}.transformer.layers.{i}");
            let sv = w.require(&format!("{lp}.skip_in_linear.weight"))?;
            let sb = w.require(&format!("{lp}.skip_in_linear.bias"))?;
            let mut first = vec![0.0f32; 512 * 512];
            let mut second = vec![0.0f32; 512 * 512];
            for r in 0..512 {
                first[r * 512..(r + 1) * 512].copy_from_slice(&sv.data[r * 1024..r * 1024 + 512]);
                second[r * 512..(r + 1) * 512].copy_from_slice(&sv.data[r * 1024 + 512..r * 1024 + 1024]);
            }
            let skip_a = nn.lin16(
                &View { shape: vec![512, 512], data: &first },
                Some(&View { shape: vec![512], data: sb.data }),
                false,
            )?;
            let skip_b = nn.lin16(
                &View { shape: vec![512, 512], data: &second },
                None,
                false,
            )?;
            blocks.push(Block {
                wqkv: lin16(nn, &w, &format!("{lp}.attention.wqkv"), false)?,
                wo: lin16(nn, &w, &format!("{lp}.attention.wo"), false)?,
                w1: lin16(nn, &w, &format!("{lp}.feed_forward.w1"), false)?,
                w3: lin16(nn, &w, &format!("{lp}.feed_forward.w3"), false)?,
                w2: lin16(nn, &w, &format!("{lp}.feed_forward.w2"), false)?,
                attn_proj: lin16(nn, &w, &format!("{lp}.attention_norm.project_layer"), true)?,
                attn_w: nn.upload(w.require(&format!("{lp}.attention_norm.norm.weight"))?.data, "dit.attn_w"),
                ffn_proj: lin16(nn, &w, &format!("{lp}.ffn_norm.project_layer"), true)?,
                ffn_w: nn.upload(w.require(&format!("{lp}.ffn_norm.norm.weight"))?.data, "dit.ffn_w"),
                skip_a,
                skip_b,
            });
        }
        let norm_proj = lin16(nn, &w, &format!("{p}.transformer.norm.project_layer"), true)?;
        let norm_w = nn.upload(w.require(&format!("{p}.transformer.norm.norm.weight"))?.data, "dit.norm_w");
        // skip_linear(592 -> 512) split x_res(512) + x(80)
        let skv = w.require(&format!("{p}.skip_linear.weight"))?;
        let skb = w.require(&format!("{p}.skip_linear.bias"))?;
        let mut ska = vec![0.0f32; 512 * 512];
        let mut skb_w = vec![0.0f32; 512 * 80];
        for r in 0..512 {
            ska[r * 512..(r + 1) * 512].copy_from_slice(&skv.data[r * 592..r * 592 + 512]);
            skb_w[r * 80..(r + 1) * 80].copy_from_slice(&skv.data[r * 592 + 512..r * 592 + 592]);
        }
        let skip_a = nn.lin16(&View { shape: vec![512, 512], data: &ska }, Some(&View { shape: vec![512], data: skb.data }), false)?;
        let skip_b = nn.lin16(&View { shape: vec![512, 80], data: &skb_w }, None, false)?;
        let conv1 = lin16(nn, &w, &format!("{p}.conv1"), true)?;
        let mut in_layers = Vec::new();
        let mut res_skip = Vec::new();
        for i in 0..8 {
            in_layers.push(folded_conv(nn, &w, &format!("{p}.wavenet.in_layers.{i}.conv.conv"))?);
            res_skip.push(folded_conv(nn, &w, &format!("{p}.wavenet.res_skip_layers.{i}.conv.conv"))?);
        }
        let cond = folded_lin(nn, &w, &format!("{p}.wavenet.cond_layer.conv.conv"))?;
        let wn = WaveNet { in_layers, res_skip, cond };
        let res_proj = lin16(nn, &w, &format!("{p}.res_projection"), true)?;
        let final_lin = folded_lin(nn, &w, &format!("{p}.final_layer.linear"))?;
        let final_ada = lin16(nn, &w, &format!("{p}.final_layer.adaLN_modulation.1"), true)?;
        let c2w = w.require(&format!("{p}.conv2.weight"))?;
        let c2b = w.require(&format!("{p}.conv2.bias"))?;
        // conv2: Conv1d(512 -> 80, k=1) -> linear 512->80
        let mut c2 = vec![0.0f32; 80 * 512];
        for o in 0..80 {
            c2[o * 512..(o + 1) * 512].copy_from_slice(&c2w.data[o * 512..(o + 1) * 512]);
        }
        let conv2 = nn.lin16(&View { shape: vec![80, 512], data: &c2 }, Some(&View { shape: vec![80], data: c2b.data }), false)?;
        let gpt_layer = if w.contains("gpt_layer.0.weight") {
            Some([
                lin16(nn, &w, "gpt_layer.0", true)?,
                lin16(nn, &w, "gpt_layer.1", true)?,
                lin16(nn, &w, "gpt_layer.2", true)?,
            ])
        } else if w.shape_of("0.weight").ok().as_deref() == Some(&[256, 1280])
            && w.shape_of("1.weight").ok().as_deref() == Some(&[128, 256])
            && w.shape_of("2.weight").ok().as_deref() == Some(&[1024, 128])
        {
            // `pt.rs` strips nested top-level dicts (`net.gpt_layer.*` -> `0.*`, `1.*`, `2.*`).
            Some([
                lin16(nn, &w, "0", true)?,
                lin16(nn, &w, "1", true)?,
                lin16(nn, &w, "2", true)?,
            ])
        } else {
            None
        };
        let ones512 = nn.upload(&vec![1.0f32; 512], "ones512");
        let zeros512 = nn.upload(&vec![0.0f32; 512], "zeros512");
        Ok(Self {
            lr, cond_proj, cond_proj_b, merge, t0, t2, blocks, norm_proj, norm_w, skip_a, skip_b, conv1, wn,
            res_proj, final_lin, final_ada, conv2, gpt_layer, ones512, zeros512,
        })
    }

    pub fn has_gpt_layer(&self) -> bool {
        self.gpt_layer.is_some()
    }

    /// IndexTTS-2.0 `s2mel.models['gpt_layer'](latent)`: `[t, 1280] -> [t, 256] -> [t, 128] -> [t, 1024]`.
    pub fn project_gpt_latent(&self, nn: &Nn, latent: &[f32], t: usize) -> Result<Vec<f32>> {
        let layers = self
            .gpt_layer
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("s2mel checkpoint does not contain gpt_layer (required for IndexTTS-2.0)"))?;
        if latent.len() != t * 1280 {
            anyhow::bail!("project_gpt_latent: expected len {} for t={t}, got {}", t * 1280, latent.len());
        }
        let x = nn.upload(latent, "s2mel.gpt_lat_in");
        let h1 = nn.alloc(t * layers[0].npad, "s2mel.gpt_lat_h1");
        let h2 = nn.alloc(t * layers[1].npad, "s2mel.gpt_lat_h2");
        let out = nn.alloc(t * layers[2].npad, "s2mel.gpt_lat_out");
        let mut batch = nn.batch("s2mel.gpt_layer");
        nn.linear(&mut batch, &x, t, &layers[0], &h1, false);
        nn.linear(&mut batch, &h1, t, &layers[1], &h2, false);
        nn.linear(&mut batch, &h2, t, &layers[2], &out, false);
        batch.finish();
        let raw = nn.download(&out, t * layers[2].npad)?;
        if layers[2].npad == 1024 {
            return Ok(raw);
        }
        let mut res = vec![0.0f32; t * 1024];
        for r in 0..t {
            res[r * 1024..(r + 1) * 1024]
                .copy_from_slice(&raw[r * layers[2].npad..r * layers[2].npad + 1024]);
        }
        Ok(res)
    }

    /// Reference conditioning: spk_emb `[t_in, 1024]` -> prompt_condition `[t_out, 512]`.
    pub fn prompt_condition(&self, nn: &Nn, spk_emb: &[f32], t_in: usize, t_out: usize) -> Result<Vec<f32>> {
        let x = nn.upload(spk_emb, "lr.spk");
        let buf = self.lr.forward(nn, &x, t_in, t_out)?;
        nn.download(&buf, t_out * 512)
    }

    /// `s_infer` `[t_in, 1024]` -> cond `[t_out, 512]`.
    pub fn cond_from_s_infer(&self, nn: &Nn, s_infer: &[f32], t_in: usize, t_out: usize) -> Result<Vec<f32>> {
        let x = nn.upload(s_infer, "lr.sinfer");
        let buf = self.lr.forward(nn, &x, t_in, t_out)?;
        nn.download(&buf, t_out * 512)
    }

    fn timestep_freqs(t: f32) -> Vec<f32> {
        let half = 128usize;
        let mut v = vec![0.0f32; 256];
        for j in 0..half {
            let freq = (-(10000.0f32).ln() * j as f32 / half as f32).exp();
            let arg = 1000.0 * t * freq;
            v[j] = arg.cos();
            v[half + j] = arg.sin();
        }
        v
    }

    #[allow(dead_code)]
    fn mlp_t(&self, nn: &Nn, t: f32, which: usize) -> (wgpu::Buffer, wgpu::Buffer) {
        let f = nn.upload(&Self::timestep_freqs(t), "t.freq");
        let h = nn.alloc(512, "t.h");
        let tmp = nn.alloc(512, "t.tmp");
        let out = nn.alloc(512, "t.out");
        let layers = if which == 0 { &self.t0 } else { &self.t2 };
        let mut batch = nn.batch("t_embed");
        nn.linear(&mut batch, &f, 1, &layers[0], &h, false);
        nn.silu(&mut batch, &h, 512, &tmp);
        nn.linear(&mut batch, &tmp, 1, &layers[1], &out, false);
        batch.finish();
        (out, tmp)
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    fn estimator(
        &self,
        nn: &Nn,
        x: &wgpu::Buffer,
        prompt_x: &wgpu::Buffer,
        cond_proj: &wgpu::Buffer,
        style_row: &wgpu::Buffer,
        mods: &[wgpu::Buffer],
        t2g: &wgpu::Buffer,
        wb_final: &wgpu::Buffer,
        t: usize,
    ) -> Result<wgpu::Buffer> {
        let mut batch = nn.batch("dit");
        let mut pool: Vec<wgpu::Buffer> = Vec::new();
        let mut alloc = |n: usize, label: &str| -> wgpu::Buffer {
            let b = nn.alloc(n, label);
            pool.push(b.clone());
            b
        };
        // merge [x(80), prompt_x(80), cond(512), style(192)] -> [t,512]
        let mut cur = alloc(t * 512, "dit.merge");
        nn.linear(&mut batch, x, t, &self.merge[0], &cur, false);
        nn.linear(&mut batch, prompt_x, t, &self.merge[1], &cur, true);
        nn.linear(&mut batch, cond_proj, t, &self.merge[2], &cur, true);
        nn.linear(&mut batch, style_row, t, &self.merge[3], &cur, true);

        let mut skips: Vec<wgpu::Buffer> = Vec::new();
        let qkv = alloc(t * 1536, "dit.qkv");
        let q = alloc(t * 512, "dit.q");
        let k = alloc(t * 512, "dit.k");
        let v = alloc(t * 512, "dit.v");
        let attn_o = alloc(t * 512, "dit.attn_o");
        let tmp512 = alloc(t * 512, "dit.tmp512");
        let w1 = alloc(t * FF, "dit.w1");
        let w3 = alloc(t * FF, "dit.w3");
        let ff_act = alloc(t * FF, "dit.ff_act");
        let skip_tmp = alloc(t * 512, "dit.skip_tmp");
        for i in 0..DEPTH {
            let blk = &self.blocks[i];
            let mut x_cur = cur.clone();
            if i >= 7 {
                let sk = skips.pop().unwrap();
                nn.linear(&mut batch, &cur, t, &blk.skip_a, &skip_tmp, false);
                nn.linear(&mut batch, &sk, t, &blk.skip_b, &skip_tmp, true);
                x_cur = skip_tmp.clone();
            }
            // attention
            nn.adaln(&mut batch, &x_cur, t, HIDDEN, &blk.attn_w, &mods[2 * i], 0, RMS_EPS, &tmp512);
            nn.linear(&mut batch, &tmp512, t, &blk.wqkv, &qkv, false);
            nn.split_qkv(&mut batch, &qkv, t, HIDDEN, &q, &k, &v);
            nn.rope(&mut batch, &q, t, HEADS, HD, 0, 10000.0, true);
            nn.rope(&mut batch, &k, t, HEADS, HD, 0, 10000.0, true);
            nn.attn(&mut batch, &q, &k, &v, t, t, HEADS, HEADS, HD, false, &attn_o)?;
            nn.linear(&mut batch, &attn_o, t, &blk.wo, &tmp512, false);
            let h = alloc(t * 512, "dit.h");
            nn.axpy(&mut batch, &x_cur, &tmp512, 1.0, t * 512, &h);
            // ffn
            nn.adaln(&mut batch, &h, t, HIDDEN, &blk.ffn_w, &mods[2 * i + 1], 0, RMS_EPS, &tmp512);
            nn.linear(&mut batch, &tmp512, t, &blk.w1, &w1, false);
            nn.linear(&mut batch, &tmp512, t, &blk.w3, &w3, false);
            nn.silu(&mut batch, &w1, t * FF, &ff_act);
            nn.mul(&mut batch, &ff_act, &w3, t * FF, &w1);
            nn.linear(&mut batch, &w1, t, &blk.w2, &tmp512, false);
            let next = alloc(t * 512, "dit.next");
            nn.axpy(&mut batch, &h, &tmp512, 1.0, t * 512, &next);
            cur = next;
            if i < 6 {
                let snap = alloc(t * 512, "dit.skip");
                nn.copy(&mut batch, &cur, 0, &snap, 0, t * 512);
                skips.push(snap);
            }
        }
        // final transformer norm
        let normed = alloc(t * 512, "dit.normed");
        nn.adaln(&mut batch, &cur, t, HIDDEN, &self.norm_w, &mods[26], 0, RMS_EPS, &normed);
        // skip_linear: [cur(512), x(80)] -> 512
        let x_res = alloc(t * 512, "dit.x_res");
        nn.linear(&mut batch, &normed, t, &self.skip_a, &x_res, false);
        nn.linear(&mut batch, x, t, &self.skip_b, &x_res, true);
        // conv1
        let c1 = alloc(t * 512, "dit.c1");
        nn.linear(&mut batch, &x_res, t, &self.conv1, &c1, false);
        // wavenet
        let xw = c1;
        let out_acc = alloc(t * 512, "wn.out");
        nn.scale(&mut batch, &xw, t * 512, 0.0, 0.0, &out_acc);
        let inp = alloc(t * 1024, "wn.inp");
        let acts = alloc(t * 512, "wn.acts");
        let res = alloc(t * 1024, "wn.res");
        let pad_in = alloc((t + 4) * 512, "wn.padin");
        let inp_pad = alloc((t + 4) * 1024, "wn.inppad");
        for i in 0..8 {
            // SConv1d with causal=False uses reflect padding (k=5 -> pad 2)
            nn.reflect_pad(&mut batch, &xw, t, 2, 512, &pad_in);
            nn.conv1d_pad(&mut batch, &pad_in, t + 4, &self.wn.in_layers[i], &inp_pad, false, 0);
            nn.copy(&mut batch, &inp_pad, 0, &inp, 0, t * 1024);
            nn.wn_gate(&mut batch, &inp, t2g, t, 512, i * 1024, &acts);
            nn.conv1d(&mut batch, &acts, t, &self.wn.res_skip[i], &res, false);
            if i < 7 {
                nn.add_strided(&mut batch, &res, t, 512, 1024, 0, &xw, 512, 0, 1.0);
                nn.add_strided(&mut batch, &res, t, 512, 1024, 512, &out_acc, 512, 0, 1.0);
            } else {
                nn.add_strided(&mut batch, &res, t, 512, 512, 0, &out_acc, 512, 0, 1.0);
            }
        }
        let res_proj = alloc(t * 512, "wn.res_proj");
        nn.linear(&mut batch, &x_res, t, &self.res_proj, &res_proj, false);
        let x_wn = alloc(t * 512, "wn.x");
        nn.axpy(&mut batch, &out_acc, &res_proj, 1.0, t * 512, &x_wn);
        // final layer: LN(no affine, eps 1e-6) + modulate(shift, scale) + linear
        let ln_out = alloc(t * 512, "fin.ln");
        nn.layernorm(&mut batch, &x_wn, t, HIDDEN, &self.ones512, &self.zeros512, &ln_out, 1e-6);
        let mod_out = alloc(t * 512, "fin.mod");
        nn.affine_col(&mut batch, &ln_out, t, HIDDEN, wb_final, 0, &mod_out);
        let fin = alloc(t * 512, "fin.lin");
        nn.linear(&mut batch, &mod_out, t, &self.final_lin, &fin, false);
        // conv2 -> [t, 80]
        let out = alloc(t * MEL, "dit.out");
        nn.linear(&mut batch, &fin, t, &self.conv2, &out, false);
        batch.finish();
        Ok(out)
    }

    /// Debug: run one estimator pass (t = 0, real branch) and dump stages.
    #[allow(clippy::too_many_arguments)]
    pub fn debug_dit(
        &self,
        nn: &Nn,
        x_tm: &[f32],
        prompt_x_tm: &[f32],
        mu: &[f32],
        style: &[f32],
        t: usize,
    ) -> Result<Vec<(String, Vec<f32>)>> {
        let mut out: Vec<(String, Vec<f32>)> = Vec::new();
        let x = nn.upload(x_tm, "dbg.x");
        let prompt_x = nn.upload(prompt_x_tm, "dbg.px");
        let mu_buf = nn.upload(mu, "dbg.mu");
        let mut style_row = vec![0.0f32; t * 192];
        for r in 0..t {
            style_row[r * 192..(r + 1) * 192].copy_from_slice(style);
        }
        let style_row = nn.upload(&style_row, "dbg.style");
        let cond_proj = nn.alloc(t * 512, "dbg.cond");
        let t1 = nn.alloc(512, "dbg.t1");
        let t2 = nn.alloc(512, "dbg.t2");
        let t1_silu = nn.alloc(512, "dbg.t1s");
        let ada_out = nn.alloc(1024, "dbg.ada");
        let wb_final = nn.alloc(1024, "dbg.wb");
        let t2g = nn.alloc(8192, "dbg.t2g");
        let mods: Vec<wgpu::Buffer> = (0..27).map(|i| nn.alloc(1024, &format!("dbg.mod{i}"))).collect();
        let mut batch = nn.batch("dbg0");
        nn.linear(&mut batch, &mu_buf, t, &self.cond_proj, &cond_proj, false);
        // t=0 timestep embedding
        let f0 = Self::timestep_freqs(0.0);
        let fb = nn.upload(&f0, "dbg.f");
        let h0 = nn.alloc(512, "dbg.h0");
        let tmp0 = nn.alloc(512, "dbg.tmp0");
        nn.linear(&mut batch, &fb, 1, &self.t0[0], &h0, false);
        nn.silu(&mut batch, &h0, 512, &tmp0);
        nn.linear(&mut batch, &tmp0, 1, &self.t0[1], &t1, false);
        nn.linear(&mut batch, &fb, 1, &self.t2[0], &h0, false);
        nn.silu(&mut batch, &h0, 512, &tmp0);
        nn.linear(&mut batch, &tmp0, 1, &self.t2[1], &t2, false);
        for i in 0..DEPTH {
            nn.linear(&mut batch, &t1, 1, &self.blocks[i].attn_proj, &mods[2 * i], false);
            nn.linear(&mut batch, &t1, 1, &self.blocks[i].ffn_proj, &mods[2 * i + 1], false);
        }
        nn.linear(&mut batch, &t1, 1, &self.norm_proj, &mods[26], false);
        nn.linear(&mut batch, &t2, 1, &self.wn.cond, &t2g, false);
        nn.silu(&mut batch, &t1, 512, &t1_silu);
        nn.linear(&mut batch, &t1_silu, 1, &self.final_ada, &ada_out, false);
        batch.finish();
        out.push(("t1".into(), nn.download(&t1, 512)?));
        out.push(("t2".into(), nn.download(&t2, 512)?));
        out.push(("cond".into(), nn.download(&cond_proj, t * 512)?));
        let ada = nn.download(&ada_out, 1024)?;
        let mut wb = vec![0.0f32; 1024];
        for c in 0..512 {
            wb[c] = 1.0 + ada[512 + c];
            wb[512 + c] = ada[c];
        }
        nn.queue.write_buffer(&wb_final, 0, bytemuck::cast_slice(&wb));

        let alloc = |n: usize, l: &str| nn.alloc(n, l);
        let mut cur = alloc(t * 512, "m");
        let mut batch = nn.batch("dbg1");
        nn.linear(&mut batch, &x, t, &self.merge[0], &cur, false);
        nn.linear(&mut batch, &prompt_x, t, &self.merge[1], &cur, true);
        nn.linear(&mut batch, &cond_proj, t, &self.merge[2], &cur, true);
        nn.linear(&mut batch, &style_row, t, &self.merge[3], &cur, true);
        batch.finish();
        out.push(("merge".into(), nn.download(&cur, t * 512)?));
        let mut skips: Vec<wgpu::Buffer> = Vec::new();
        let qkv = alloc(t * 1536, "qkv");
        let q = alloc(t * 512, "q");
        let k = alloc(t * 512, "k");
        let v = alloc(t * 512, "v");
        let attn_o = alloc(t * 512, "ao");
        let tmp512 = alloc(t * 512, "t512");
        let w1 = alloc(t * FF, "w1");
        let w3 = alloc(t * FF, "w3");
        let ff_act = alloc(t * FF, "ffa");
        let skip_tmp = alloc(t * 512, "st");
        for i in 0..DEPTH {
            let blk = &self.blocks[i];
            let mut x_cur = cur.clone();
            if i >= 7 {
                let sk = skips.pop().unwrap();
                nn.linear(&mut batch, &cur, t, &blk.skip_a, &skip_tmp, false);
                nn.linear(&mut batch, &sk, t, &blk.skip_b, &skip_tmp, true);
                x_cur = skip_tmp.clone();
            }
            nn.adaln(&mut batch, &x_cur, t, HIDDEN, &blk.attn_w, &mods[2 * i], 0, RMS_EPS, &tmp512);
            nn.linear(&mut batch, &tmp512, t, &blk.wqkv, &qkv, false);
            nn.split_qkv(&mut batch, &qkv, t, HIDDEN, &q, &k, &v);
            nn.rope(&mut batch, &q, t, HEADS, HD, 0, 10000.0, true);
            nn.rope(&mut batch, &k, t, HEADS, HD, 0, 10000.0, true);
            nn.attn(&mut batch, &q, &k, &v, t, t, HEADS, HEADS, HD, false, &attn_o)?;
            nn.linear(&mut batch, &attn_o, t, &blk.wo, &tmp512, false);
            let h = alloc(t * 512, "h");
            nn.axpy(&mut batch, &x_cur, &tmp512, 1.0, t * 512, &h);
            nn.adaln(&mut batch, &h, t, HIDDEN, &blk.ffn_w, &mods[2 * i + 1], 0, RMS_EPS, &tmp512);
            nn.linear(&mut batch, &tmp512, t, &blk.w1, &w1, false);
            nn.linear(&mut batch, &tmp512, t, &blk.w3, &w3, false);
            nn.silu(&mut batch, &w1, t * FF, &ff_act);
            nn.mul(&mut batch, &ff_act, &w3, t * FF, &w1);
            nn.linear(&mut batch, &w1, t, &blk.w2, &tmp512, false);
            let next = alloc(t * 512, "n");
            nn.axpy(&mut batch, &h, &tmp512, 1.0, t * 512, &next);
            cur = next;
            if i < 6 {
                let snap = alloc(t * 512, "s");
                nn.copy(&mut batch, &cur, 0, &snap, 0, t * 512);
                skips.push(snap);
            }
            if i >= 7 {
                batch.finish();
                out.push((format!("layer{i}"), nn.download(&cur, t * 512)?));
            }
        }
        let normed = alloc(t * 512, "nm");
        nn.adaln(&mut batch, &cur, t, HIDDEN, &self.norm_w, &mods[26], 0, RMS_EPS, &normed);
        batch.finish();
        out.push(("norm".into(), nn.download(&normed, t * 512)?));
        let mut batch = nn.batch("dbg2");
        let x_res = alloc(t * 512, "xr");
        nn.linear(&mut batch, &normed, t, &self.skip_a, &x_res, false);
        nn.linear(&mut batch, &x, t, &self.skip_b, &x_res, true);
        batch.finish();
        out.push(("skip_linear".into(), nn.download(&x_res, t * 512)?));
        let mut batch = nn.batch("dbg3");
        let c1 = alloc(t * 512, "c1");
        nn.linear(&mut batch, &x_res, t, &self.conv1, &c1, false);
        batch.finish();
        out.push(("conv1".into(), nn.download(&c1, t * 512)?));
        let mut batch = nn.batch("dbg4");
        let xw = c1;
        let out_acc = alloc(t * 512, "oa");
        nn.scale(&mut batch, &xw, t * 512, 0.0, 0.0, &out_acc);
        let inp = alloc(t * 1024, "inp");
        let acts = alloc(t * 512, "acts");
        let res = alloc(t * 1024, "res");
        let pad_in = alloc((t + 4) * 512, "wn.padin");
        let inp_pad = alloc((t + 4) * 1024, "wn.inppad");
        for i in 0..8 {
            // SConv1d with causal=False uses reflect padding (k=5 -> pad 2)
            nn.reflect_pad(&mut batch, &xw, t, 2, 512, &pad_in);
            nn.conv1d_pad(&mut batch, &pad_in, t + 4, &self.wn.in_layers[i], &inp_pad, false, 0);
            nn.copy(&mut batch, &inp_pad, 0, &inp, 0, t * 1024);
            nn.wn_gate(&mut batch, &inp, &t2g, t, 512, i * 1024, &acts);
            nn.conv1d(&mut batch, &acts, t, &self.wn.res_skip[i], &res, false);
            if i == 0 {
                batch.finish();
                out.push(("wn_in0".into(), nn.download(&inp, t * 1024)?));
                out.push(("wn_acts0".into(), nn.download(&acts, t * 512)?));
                out.push(("wn_rs0".into(), nn.download(&res, t * 1024)?));
            }
            if i < 7 {
                nn.add_strided(&mut batch, &res, t, 512, 1024, 0, &xw, 512, 0, 1.0);
                nn.add_strided(&mut batch, &res, t, 512, 1024, 512, &out_acc, 512, 0, 1.0);
            } else {
                nn.add_strided(&mut batch, &res, t, 512, 512, 0, &out_acc, 512, 0, 1.0);
            }
        }
        batch.finish();
        out.push(("wavenet".into(), nn.download(&out_acc, t * 512)?));
        // extra wavenet internals for debugging
        {
            let gbuf = nn.download(&t2g, 8192)?;
            out.push(("wn_g".into(), gbuf));
        }
        let mut batch = nn.batch("dbg5");
        let res_proj = alloc(t * 512, "rp");
        nn.linear(&mut batch, &x_res, t, &self.res_proj, &res_proj, false);
        let x_wn = alloc(t * 512, "xwn");
        nn.axpy(&mut batch, &out_acc, &res_proj, 1.0, t * 512, &x_wn);
        batch.finish();
        out.push(("wn_resproj".into(), nn.download(&x_wn, t * 512)?));
        let mut batch = nn.batch("dbg6");
        let ln_out = alloc(t * 512, "ln");
        nn.layernorm(&mut batch, &x_wn, t, HIDDEN, &self.ones512, &self.zeros512, &ln_out, 1e-6);
        let mod_out = alloc(t * 512, "mo");
        nn.affine_col(&mut batch, &ln_out, t, HIDDEN, &wb_final, 0, &mod_out);
        let fin = alloc(t * 512, "fin");
        nn.linear(&mut batch, &mod_out, t, &self.final_lin, &fin, false);
        batch.finish();
        out.push(("final".into(), nn.download(&fin, t * 512)?));
        let mut batch = nn.batch("dbg7");
        let o = alloc(t * MEL, "o");
        nn.linear(&mut batch, &fin, t, &self.conv2, &o, false);
        batch.finish();
        out.push(("out".into(), nn.download(&o, t * MEL)?));
        Ok(out)
    }

    /// 25-step Euler CFG solve with hoisted scratch buffers, GPU-side final adaLN
    /// packing, and batched `[real; null]` CFG passes (reads DiT + WaveNet weights
    /// once per Euler step instead of twice).
    ///
    /// `mu` is `[t, 512]` (prompt_condition ++ cond), `prompt_x`/`noise` are
    /// `[t, 80]` time-major, `ref_mel_tm` is `[prompt_len, 80]`, `style` is
    /// `[192]`. Returns the final `x` as `[t, 80]` time-major.
    pub fn solve_euler(
        &self,
        nn: &Nn,
        mu: &[f32],
        t: usize,
        prompt_len: usize,
        ref_mel_tm: &[f32],
        style: &[f32],
        noise_tm: &[f32],
        steps: usize,
        cfg_rate: f32,
    ) -> Result<Vec<f32>> {
        if steps == 0 {
            anyhow::bail!("diffusion_steps must be >= 1");
        }
        let use_cfg = cfg_rate > 0.0;
        let bs = if use_cfg { 2 } else { 1 };
        let t2 = bs * t;
        let mu_buf = nn.upload(mu, "dit.mu");
        let mut px_cat = vec![0.0f32; t2 * MEL];
        px_cat[..prompt_len * MEL].copy_from_slice(&ref_mel_tm[..prompt_len * MEL]);
        let prompt_x_cat = nn.upload(&px_cat, "dit.prompt_x_cat");

        let mut style_cat = vec![0.0f32; t2 * 192];
        for r in 0..t {
            style_cat[r * 192..(r + 1) * 192].copy_from_slice(style);
        }
        let style_cat = nn.upload(&style_cat, "dit.style_cat");

        // Match `flow_matching.py` + `diffusion_transformer.py`: null half feeds `mu = 0`
        // into the biased `cond_projection`, so its projection equals `cond_proj.bias`.
        let mut cond_init = vec![0.0f32; t2 * 512];
        if use_cfg {
            for r in t..t2 {
                cond_init[r * 512..(r + 1) * 512].copy_from_slice(&self.cond_proj_b);
            }
        }
        let cond_proj_cat = nn.upload(&cond_init, "dit.cond_proj_cat");
        let cond_real = nn.alloc(t * 512, "dit.cond_real");
        // Precompute the Euler-invariant merge sum once: merge[1](prompt_x) + merge[2](cond) + merge[3](style).
        let base_merge = nn.alloc(t2 * 512, "dit.base_merge");
        {
            let mut batch = nn.batch("dit.cond");
            nn.linear(&mut batch, &mu_buf, t, &self.cond_proj, &cond_real, false);
            nn.copy(&mut batch, &cond_real, 0, &cond_proj_cat, 0, t * 512);
            nn.linear(&mut batch, &prompt_x_cat, t2, &self.merge[1], &base_merge, false);
            nn.linear(&mut batch, &cond_proj_cat, t2, &self.merge[2], &base_merge, true);
            nn.linear(&mut batch, &style_cat, t2, &self.merge[3], &base_merge, true);
            batch.finish();
        }

        let mut x_data = noise_tm.to_vec();
        for v in &mut x_data[..prompt_len * MEL] {
            *v = 0.0;
        }
        let x = nn.upload(&x_data, "dit.x");

        // Hoist ALL per-step and per-layer scratch buffers out of the Euler loop.
        // Precompute timestep embeddings and all modulation rows for every Euler step
        // in a single batched pass (turns 33*steps M=1 GEMVs into 33 M=steps GEMMs).
        let mods: Vec<wgpu::Buffer> = (0..27).map(|i| nn.alloc(steps * 1024, &format!("mod{i}"))).collect();
        let mut t_freqs_all = vec![0.0f32; steps * 256];
        for s in 0..steps {
            let tt = s as f32 / steps as f32;
            let freqs = Self::timestep_freqs(tt);
            t_freqs_all[s * 256..(s + 1) * 256].copy_from_slice(&freqs);
        }
        let t_freq = nn.upload(&t_freqs_all, "dit.t_freq");
        let t_h = nn.alloc(steps * 512, "dit.t_h");
        let t_tmp = nn.alloc(steps * 512, "dit.t_tmp");
        let t1_buf = nn.alloc(steps * 512, "dit.t1");
        let t2_buf = nn.alloc(steps * 512, "dit.t2");
        let t1_silu = nn.alloc(steps * 512, "t1.silu");
        let t2g = nn.alloc(steps * 8192, "t2g");
        let ada_out = nn.alloc(steps * 1024, "ada.out");
        let wb_final = nn.alloc(steps * 1024, "wb.final");
        {
            let mut batch = nn.batch("dit.mods");
            nn.linear(&mut batch, &t_freq, steps, &self.t0[0], &t_h, false);
            nn.silu(&mut batch, &t_h, steps * 512, &t_tmp);
            nn.linear(&mut batch, &t_tmp, steps, &self.t0[1], &t1_buf, false);
            nn.linear(&mut batch, &t_freq, steps, &self.t2[0], &t_h, false);
            nn.silu(&mut batch, &t_h, steps * 512, &t_tmp);
            nn.linear(&mut batch, &t_tmp, steps, &self.t2[1], &t2_buf, false);
            for i in 0..DEPTH {
                nn.linear(&mut batch, &t1_buf, steps, &self.blocks[i].attn_proj, &mods[2 * i], false);
                nn.linear(&mut batch, &t1_buf, steps, &self.blocks[i].ffn_proj, &mods[2 * i + 1], false);
            }
            nn.linear(&mut batch, &t1_buf, steps, &self.norm_proj, &mods[26], false);
            nn.linear(&mut batch, &t2_buf, steps, &self.wn.cond, &t2g, false);
            nn.silu(&mut batch, &t1_buf, steps * 512, &t1_silu);
            nn.linear(&mut batch, &t1_silu, steps, &self.final_ada, &ada_out, false);
            nn.ada_wb_batch(&mut batch, &ada_out, steps, 512, &wb_final);
            batch.finish();
        }

        let cur_a = nn.alloc(t2 * 512, "dit.cur_a");
        let cur_b = nn.alloc(t2 * 512, "dit.cur_b");
        let qkv = nn.alloc(t2 * 1536, "dit.qkv");
        let tmp512 = nn.alloc(t2 * 512, "dit.tmp512");
        let w1 = nn.alloc(t2 * FF, "dit.w1");
        let w3 = nn.alloc(t2 * FF, "dit.w3");
        let skips: Vec<wgpu::Buffer> = (0..6).map(|i| nn.alloc(t2 * 512, &format!("dit.sk{i}"))).collect();

        // Precompute RoPE [t, 32, 2] cos/sin table once for all 25 Euler steps x 13 layers.
        let mut rope_freqs = vec![0.0f32; t * 64];
        for r in 0..t {
            for j in 0..32 {
                let freq = 1.0f32 / 10000.0f32.powf((2 * j) as f32 / HD as f32);
                let ang = r as f32 * freq;
                rope_freqs[r * 64 + j * 2] = ang.cos();
                rope_freqs[r * 64 + j * 2 + 1] = ang.sin();
            }
        }
        let rope_freqs_buf = nn.upload(&rope_freqs, "dit.rope_freqs");

        // WaveNet suffix pruning: `cfg_euler` zeros frames 0..prompt_len after every step,
        // and 8 centered k=5 WaveNet convs have receptive field radius 16 on the left.
        let wn_start = prompt_len.saturating_sub(16);
        let wn_t = t - wn_start;
        let t2_wn = bs * wn_t;
        let cur_wn = nn.alloc(t2_wn * 512, "wn.cur_in");
        let x_wn_in = nn.alloc(t2_wn * MEL, "wn.x_in");

        let normed = nn.alloc(t2_wn * 512, "dit.normed");
        let x_res = nn.alloc(t2_wn * 512, "dit.x_res");
        let xw = nn.alloc(t2_wn * 512, "dit.xw");
        let out_acc = nn.alloc(t2_wn * 512, "wn.out");
        let inp = nn.alloc(t2_wn * 1024, "wn.inp");
        let acts = nn.alloc(t2_wn * 512, "wn.acts");
        let res = nn.alloc(t2_wn * 1024, "wn.res");
        let ln_out = nn.alloc(t2_wn * 512, "fin.ln");
        let mod_out = nn.alloc(t2_wn * 512, "fin.mod");
        let fin = nn.alloc(t2_wn * 512, "fin.lin");
        let out_cat = nn.alloc(t2_wn * MEL, "dit.out_cat");

        let _bg_cache = nn.begin_bg_cache();
        let w2_inplace_full = nn.prefers_inplace_dense_residual(t2);
        let w2_inplace_wn = nn.prefers_inplace_dense_residual(t2_wn);
        let dt = 1.0 / steps as f32;
        for step in 1..=steps {
            let s_idx = step - 1;
            let mut batch = nn.batch("dit.euler_step");

            // Merge dynamic x projection once and broadcast to both CFG branches
            // (exact identity: both branches share identical x and merge[0] weights).
            nn.linear(&mut batch, &x, t, &self.merge[0], &tmp512, false);
            nn.copy(&mut batch, &base_merge, 0, &cur_a, 0, t2 * HIDDEN);
            nn.add_strided(&mut batch, &tmp512, t, HIDDEN, HIDDEN, 0, &cur_a, HIDDEN, 0, 1.0);
            if use_cfg {
                nn.add_strided(&mut batch, &tmp512, t, HIDDEN, HIDDEN, 0, &cur_a, HIDDEN, t * HIDDEN, 1.0);
            }

            let mut cur = &cur_a;
            let mut next = &cur_b;
            let mut skip_top = 0usize;
            for i in 0..DEPTH {
                let blk = &self.blocks[i];
                if i >= 7 {
                    skip_top -= 1;
                    nn.linear(&mut batch, cur, t2, &blk.skip_a, next, false);
                    nn.linear(&mut batch, &skips[skip_top], t2, &blk.skip_b, next, true);
                    std::mem::swap(&mut cur, &mut next);
                }
                nn.adaln(&mut batch, cur, t2, HIDDEN, &blk.attn_w, &mods[2 * i], s_idx, RMS_EPS, &tmp512);
                nn.linear(&mut batch, &tmp512, t2, &blk.wqkv, &qkv, false);
                nn.rope_qkv_dit(&mut batch, &rope_freqs_buf, &qkv, t, bs);
                if i + 1 == DEPTH && wn_start > 0 {
                    // Final DiT block suffix pruning: K/V attend over full `t`, while only
                    // suffix rows `wn_start..t` ever reach WaveNet.
                    nn.attn_qkv_dit_suffix(&mut batch, &qkv, t, wn_start, bs, &tmp512);
                    nn.wn_pack(&mut batch, cur, &cur_wn, t, wn_start, bs, HIDDEN);
                    nn.linear(&mut batch, &tmp512, t2_wn, &blk.wo, &cur_wn, true);

                    nn.adaln(&mut batch, &cur_wn, t2_wn, HIDDEN, &blk.ffn_w, &mods[2 * i + 1], s_idx, RMS_EPS, &tmp512);
                    nn.linear(&mut batch, &tmp512, t2_wn, &blk.w1, &w1, false);
                    nn.linear_silu_mul(&mut batch, &tmp512, t2_wn, &blk.w3, &w1, &w3);
                    if w2_inplace_wn {
                        nn.linear(&mut batch, &w3, t2_wn, &blk.w2, &cur_wn, true);
                    } else {
                        nn.linear(&mut batch, &w3, t2_wn, &blk.w2, &tmp512, false);
                        nn.axpy(&mut batch, &cur_wn, &tmp512, 1.0, t2_wn * HIDDEN, next);
                        std::mem::swap(&mut cur, &mut next);
                    }
                } else {
                    nn.attn_qkv_dit(&mut batch, &qkv, t, bs, &tmp512);
                    nn.linear(&mut batch, &tmp512, t2, &blk.wo, cur, true);

                    nn.adaln(&mut batch, cur, t2, HIDDEN, &blk.ffn_w, &mods[2 * i + 1], s_idx, RMS_EPS, &tmp512);
                    nn.linear(&mut batch, &tmp512, t2, &blk.w1, &w1, false);
                    nn.linear_silu_mul(&mut batch, &tmp512, t2, &blk.w3, &w1, &w3);
                    if w2_inplace_full {
                        nn.linear(&mut batch, &w3, t2, &blk.w2, cur, true);
                    } else {
                        nn.linear(&mut batch, &w3, t2, &blk.w2, &tmp512, false);
                        nn.axpy(&mut batch, cur, &tmp512, 1.0, t2 * HIDDEN, next);
                        std::mem::swap(&mut cur, &mut next);
                    }
                    if i < 6 {
                        nn.copy(&mut batch, cur, 0, &skips[skip_top], 0, t2 * HIDDEN);
                        skip_top += 1;
                    }
                }
            }

            // `cur_wn` holds packed `[bs, wn_t, 512]` for in-place final w2; otherwise `cur` holds it after swap.
            let norm_in = if wn_start > 0 && w2_inplace_wn { &cur_wn } else { cur };
            nn.adaln(&mut batch, norm_in, t2_wn, HIDDEN, &self.norm_w, &mods[26], s_idx, RMS_EPS, &normed);
            nn.linear(&mut batch, &normed, t2_wn, &self.skip_a, &x_res, false);
            // Compute skip_b(x_suffix) once (reusing `xw` before `conv1`) and broadcast to both CFG branches.
            nn.copy(&mut batch, &x, wn_start * MEL, &x_wn_in, 0, wn_t * MEL);
            nn.linear(&mut batch, &x_wn_in, wn_t, &self.skip_b, &xw, false);
            nn.add_strided(&mut batch, &xw, wn_t, HIDDEN, HIDDEN, 0, &x_res, HIDDEN, 0, 1.0);
            if use_cfg {
                nn.add_strided(&mut batch, &xw, wn_t, HIDDEN, HIDDEN, 0, &x_res, HIDDEN, wn_t * HIDDEN, 1.0);
            }
            nn.linear(&mut batch, &x_res, t2_wn, &self.conv1, &xw, false);
            nn.scale(&mut batch, &xw, t2_wn * HIDDEN, 0.0, 0.0, &out_acc);

            for i in 0..8 {
                nn.conv1d_k5_reflect(&mut batch, &xw, wn_t, bs, &self.wn.in_layers[i], &inp, false);
                nn.wn_gate(&mut batch, &inp, &t2g, t2_wn, HIDDEN, s_idx * 8192 + i * 1024, &acts);
                if i < 7 {
                    nn.conv1d_pad_batched(&mut batch, &acts, wn_t, bs, &self.wn.res_skip[i], &res, false, 0xffffffff);
                    nn.wn_update(&mut batch, &res, &xw, &out_acc, t2_wn);
                } else {
                    nn.conv1d_pad_batched(&mut batch, &acts, wn_t, bs, &self.wn.res_skip[i], &out_acc, true, 0xffffffff);
                }
            }

            nn.linear(&mut batch, &x_res, t2_wn, &self.res_proj, &out_acc, true);
            nn.layernorm(&mut batch, &out_acc, t2_wn, HIDDEN, &self.ones512, &self.zeros512, &ln_out, 1e-6);
            nn.affine_col(&mut batch, &ln_out, t2_wn, HIDDEN, &wb_final, s_idx, &mod_out);
            nn.linear(&mut batch, &mod_out, t2_wn, &self.final_lin, &fin, false);
            nn.linear(&mut batch, &fin, t2_wn, &self.conv2, &out_cat, false);

            // Fused in-place Euler CFG update reading suffix-pruned estimator output.
            nn.cfg_euler_suffix(&mut batch, &out_cat, &x, t * MEL, prompt_len * MEL, dt, cfg_rate, wn_start * MEL, wn_t * MEL);
            batch.finish();
        }
        nn.download(&x, t * MEL)
    }
}

