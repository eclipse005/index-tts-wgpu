//! Generic GPU ops with f16-packed weights and f32 activations.
//!
//! Weights are stored as packed f16 pairs in u32 storage buffers
//! (`unpack2x16float`) and every multiply / accumulate runs in f32 so the
//! kernels run identically on any wgpu adapter (with or without `shader_f16`)
//! while halving weight memory and bandwidth. Activations stay f32 throughout.

use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;

use crate::gpu::bindings::{
    make_bind_group_dyn, make_layout, make_pipeline, make_pipeline_layout, BindingKind,
};
use crate::gpu::buffers::storage_buffer;
use crate::gpu::device::{is_auto_spec, is_cpu_spec, open_device, AdapterReport, DeviceState};
use crate::gpu::dispatch::Batch;
use crate::gpu::shaders::validate_shader;
use crate::nn_cpu::{self, CpuBuf};
use crate::weights::View;

const UNIFORM_ARENA_BYTES: u64 = 4 * 1024 * 1024;
const UNIFORM_SLOT_BYTES: u64 = 64;

pub const MAX_ATTN_KEYS: usize = 8192;

const GEMM_SHADER: &str = include_str!("shaders/nn/gemm16.wgsl");
const GEMM_DENSE_64X128_SHADER: &str = include_str!("shaders/nn/gemm16_dense_64x128.wgsl");
const GEMM_DENSE_SMALL_V2_SHADER: &str = include_str!("shaders/nn/gemm16_dense_small_v2.wgsl");
const GEMM_DENSE_V2_SHADER: &str = include_str!("shaders/nn/gemm16_dense_v2.wgsl");
const GEMM_DENSE_F16_64X128_SHADER: &str = include_str!("shaders/nn/gemm16_dense_f16_64x128.wgsl");
const GEMM_DENSE_SILU_MUL_SHADER: &str = include_str!("shaders/nn/gemm16_dense_silu_mul.wgsl");
const GEMM_DENSE_F16_SILU_MUL_SHADER: &str = include_str!("shaders/nn/gemm16_dense_f16_silu_mul.wgsl");
const CONV_K5_REFLECT_V2_SHADER: &str = include_str!("shaders/nn/conv1d_k5_reflect_v2.wgsl");
const CONV_K5_REFLECT_F16_V2_SHADER: &str = include_str!("shaders/nn/conv1d_k5_reflect_f16_v2.wgsl");
const CONV_SHADER: &str = include_str!("shaders/nn/gemm16.wgsl");
const GEMV_SHADER: &str = include_str!("shaders/nn/gemv16.wgsl");
const GEMV_FAST_SHADER: &str = include_str!("shaders/nn/gemv16_t1_fast.wgsl");
const GEMV_M4_FAST_SHADER: &str = include_str!("shaders/nn/gemv16_m4_fast.wgsl");
const GEMV_RM_SHADER: &str = include_str!("shaders/nn/gemv16_t1_rm.wgsl");
const GEMV_M4_RM_SHADER: &str = include_str!("shaders/nn/gemv16_m4_rm.wgsl");
const GEMV_M3_2COL_SHADER: &str = include_str!("shaders/nn/gemv16_m3_rm_2col.wgsl");
const GEMM_RM_SHADER: &str = include_str!("shaders/nn/gemm16_rm.wgsl");
const LN_SHADER: &str = include_str!("shaders/nn/ln.wgsl");
const RMS_SHADER: &str = include_str!("shaders/nn/rmsnorm.wgsl");
const GELU_SHADER: &str = include_str!("shaders/nn/gelu.wgsl");
const SILU_SHADER: &str = include_str!("shaders/nn/silu.wgsl");
const MISH_SHADER: &str = include_str!("shaders/nn/mish.wgsl");
const AXPY_SHADER: &str = include_str!("shaders/nn/axpy.wgsl");
const SCALE_SHADER: &str = include_str!("shaders/nn/scale.wgsl");
const COPY_SHADER: &str = include_str!("shaders/nn/copy.wgsl");
const ATTN_SHADER: &str = include_str!("shaders/nn/attn.wgsl");
const ATTN_HD128_SHADER: &str = include_str!("shaders/nn/attn_hd128.wgsl");
const ATTN_QKV_DIT_SHADER: &str = include_str!("shaders/nn/attn_qkv_dit.wgsl");
const ATTN_QKV_DIT_F16_V2_SHADER: &str = include_str!("shaders/nn/attn_qkv_dit_f16_v2.wgsl");
const ROPE_QKV_SHADER: &str = include_str!("shaders/nn/rope_qkv.wgsl");
const WN_UPDATE_SHADER: &str = include_str!("shaders/nn/wn_update.wgsl");
const WN_PACK_SHADER: &str = include_str!("shaders/nn/wn_pack.wgsl");
const KV_ATTN_SHADER: &str = include_str!("shaders/nn/kv_attn.wgsl");
const ROPE_I_SHADER: &str = include_str!("shaders/nn/rope_interleaved.wgsl");
const ROPE_H_SHADER: &str = include_str!("shaders/nn/rope_half.wgsl");
const DWCONV_SHADER: &str = include_str!("shaders/nn/dwconv1d.wgsl");
const UPSAMPLE2_SHADER: &str = include_str!("shaders/nn/upsample2.wgsl");
const ADALN_SHADER: &str = include_str!("shaders/nn/adaln.wgsl");
const AFFINE_COL_SHADER: &str = include_str!("shaders/nn/affine_col.wgsl");
const SPLIT_QKV_SHADER: &str = include_str!("shaders/nn/split_qkv.wgsl");
const MUL_SHADER: &str = include_str!("shaders/nn/mul.wgsl");
const GATED_SHADER: &str = include_str!("shaders/nn/gated.wgsl");
const ADD_STRIDED_SHADER: &str = include_str!("shaders/nn/add_strided.wgsl");
const UPSAMPLE_TO_SHADER: &str = include_str!("shaders/nn/upsample_to.wgsl");
const WN_GATE_SHADER: &str = include_str!("shaders/nn/wn_gate.wgsl");
const GN_STATS_SHADER: &str = include_str!("shaders/nn/gn_stats.wgsl");
const GN_APPLY_SHADER: &str = include_str!("shaders/nn/gn_apply.wgsl");
const REFLECT_PAD_SHADER: &str = include_str!("shaders/nn/reflect_pad.wgsl");
const GELU_NEW_SHADER: &str = include_str!("shaders/nn/gelu_new.wgsl");
const RELU_SHADER: &str = include_str!("shaders/nn/relu.wgsl");
const SPLIT_QKV_I_SHADER: &str = include_str!("shaders/nn/split_qkv_interleaved.wgsl");
const PERMUTE_RELU_SHADER: &str = include_str!("shaders/nn/permute_relu.wgsl");
const REL_ATTN_SHADER: &str = include_str!("shaders/nn/rel_attn.wgsl");
const GLU_SHADER: &str = include_str!("shaders/nn/glu.wgsl");
const GEGLU_SHADER: &str = include_str!("shaders/nn/geglu.wgsl");
const GEMV_M_SHADER: &str = include_str!("shaders/nn/gemv16_m.wgsl");
const GEMV_M4_SHADER: &str = include_str!("shaders/nn/gemv16_m4.wgsl");
const KV_PACK_APPEND_SHADER: &str = include_str!("shaders/nn/kv_pack_append.wgsl");
const KV_PACK_QKV_SHADER: &str = include_str!("shaders/nn/kv_pack_qkv.wgsl");
const KV_ATTN_BEAM_SHADER: &str = include_str!("shaders/nn/kv_attn_beam.wgsl");
const ADA_WB_SHADER: &str = include_str!("shaders/nn/ada_wb.wgsl");
const SWIGLU_SHADER: &str = include_str!("shaders/nn/swiglu.wgsl");
const CFG_EULER_SHADER: &str = include_str!("shaders/nn/cfg_euler.wgsl");

pub const NN_SHADERS: &[(&str, &str)] = &[
    ("nn.gemm", GEMM_SHADER),
    ("nn.gemm_dense_64x128", GEMM_DENSE_64X128_SHADER),
    ("nn.gemm_dense_small_v2", GEMM_DENSE_SMALL_V2_SHADER),
    ("nn.gemm_dense_v2", GEMM_DENSE_V2_SHADER),
    ("nn.gemm_dense_f16_64x128", GEMM_DENSE_F16_64X128_SHADER),
    ("nn.gemm_dense_silu_mul", GEMM_DENSE_SILU_MUL_SHADER),
    ("nn.gemm_dense_f16_silu_mul", GEMM_DENSE_F16_SILU_MUL_SHADER),
    ("nn.conv_k5_reflect_v2", CONV_K5_REFLECT_V2_SHADER),
    ("nn.conv_k5_reflect_f16_v2", CONV_K5_REFLECT_F16_V2_SHADER),
    ("nn.conv", CONV_SHADER),
    ("nn.gemv", GEMV_SHADER),
    ("nn.gemv_fast", GEMV_FAST_SHADER),
    ("nn.gemv_m4_fast", GEMV_M4_FAST_SHADER),
    ("nn.gemv_rm", GEMV_RM_SHADER),
    ("nn.gemv_m4_rm", GEMV_M4_RM_SHADER),
    ("nn.gemv_m3_rm_2col", GEMV_M3_2COL_SHADER),
    ("nn.gemm_rm", GEMM_RM_SHADER),
    ("nn.ln", LN_SHADER),
    ("nn.rms", RMS_SHADER),
    ("nn.gelu", GELU_SHADER),
    ("nn.silu", SILU_SHADER),
    ("nn.mish", MISH_SHADER),
    ("nn.axpy", AXPY_SHADER),
    ("nn.scale", SCALE_SHADER),
    ("nn.copy", COPY_SHADER),
    ("nn.attn", ATTN_SHADER),
    ("nn.attn_hd128", ATTN_HD128_SHADER),
    ("nn.attn_qkv_dit", ATTN_QKV_DIT_SHADER),
    ("nn.attn_qkv_dit_f16_v2", ATTN_QKV_DIT_F16_V2_SHADER),
    ("nn.rope_qkv", ROPE_QKV_SHADER),
    ("nn.wn_update", WN_UPDATE_SHADER),
    ("nn.wn_pack", WN_PACK_SHADER),
    ("nn.kv_attn", KV_ATTN_SHADER),
    ("nn.rope_i", ROPE_I_SHADER),
    ("nn.rope_h", ROPE_H_SHADER),
    ("nn.dwconv", DWCONV_SHADER),
    ("nn.upsample2", UPSAMPLE2_SHADER),
    ("nn.adaln", ADALN_SHADER),
    ("nn.affine_col", AFFINE_COL_SHADER),
    ("nn.split_qkv", SPLIT_QKV_SHADER),
    ("nn.mul", MUL_SHADER),
    ("nn.gated", GATED_SHADER),
    ("nn.add_strided", ADD_STRIDED_SHADER),
    ("nn.upsample_to", UPSAMPLE_TO_SHADER),
    ("nn.wn_gate", WN_GATE_SHADER),
    ("nn.gn_stats", GN_STATS_SHADER),
    ("nn.gn_apply", GN_APPLY_SHADER),
    ("nn.reflect_pad", REFLECT_PAD_SHADER),
    ("nn.gelu_new", GELU_NEW_SHADER),
    ("nn.relu", RELU_SHADER),
    ("nn.split_qkv_i", SPLIT_QKV_I_SHADER),
    ("nn.permute_relu", PERMUTE_RELU_SHADER),
    ("nn.rel_attn", REL_ATTN_SHADER),
    ("nn.glu", GLU_SHADER),
    ("nn.geglu", GEGLU_SHADER),
    ("nn.gemv_m", GEMV_M_SHADER),
    ("nn.gemv_m4", GEMV_M4_SHADER),
    ("nn.kv_pack_append", KV_PACK_APPEND_SHADER),
    ("nn.kv_pack_qkv", KV_PACK_QKV_SHADER),
    ("nn.kv_attn_beam", KV_ATTN_BEAM_SHADER),
    ("nn.ada_wb", ADA_WB_SHADER),
    ("nn.swiglu", SWIGLU_SHADER),
    ("nn.cfg_euler", CFG_EULER_SHADER),
];

/// Generate the `subgroupAdd` reduction variant of a row-major GEMV shader.
/// Falls back to `subgroupShuffleXor` for power-of-two Wave64/Wave128 and to
/// portable shared-memory reduction for non-power-of-two widths or partially
/// populated subgroups. Naga 30 rejects `enable subgroups;`, so wgpu enables
/// the builtins via `Features::SUBGROUP` on the requested device.
pub fn gemv_rm_subgroup_wgsl(src: &str) -> String {
    let (prefix, reduction) = src
        .split_once("// Reduce the 32 partial sums.")
        .expect("gemv_rm shader reduction marker");
    let prefix = prefix.replace(
        "@builtin(local_invocation_index) tid: u32) {",
        "@builtin(local_invocation_index) li: u32,\n         @builtin(subgroup_id) sg: u32,\n         @builtin(subgroup_invocation_id) lane: u32,\n         @builtin(subgroup_size) width: u32,\n         @builtin(num_subgroups) nsg: u32) {\n    let can_sg = width >= 1u && (width & (width - 1u)) == 0u\n        && (width >= 32u || (32u % width) == 0u)\n        && (nsg * width) == 128u;\n    let tid = select(li, sg * width + lane, can_sg);",
    );
    let mut code = format!(
        "{prefix}\n    var merged = 1u;\n    if (can_sg) {{\n        merged = clamp(width, 1u, 32u);\n        if (width <= 32u) {{\n            a0 = subgroupAdd(a0);\n        }} else {{\n            for (var d = 1u; d < 32u; d *= 2u) {{\n                a0 += subgroupShuffleXor(a0, d);\n            }}\n        }}\n    }}\n"
    );
    let tail = reduction
        .replace(
            "red[0u + tid] = a0;\n    workgroupBarrier();",
            "if (merged < 32u) {\n        red[0u + tid] = a0;\n        workgroupBarrier();\n    }",
        )
        .replace(
            "var j = 1u; j < 32u; j++",
            "var j = merged; j < 32u; j += merged",
        );
    code.push_str(&tail);
    code
}

/// Generate the subgroup-reduced variant of `kv_attn_beam.wgsl`: replaces both
/// 7-barrier shared-memory reductions per 128-key tile with `subgroupMax` /
/// `subgroupAdd` + 1 barrier over `nsg` subgroup results (portable across any
/// power-of-two subgroup width with full 128-thread workgroups; falls back to
/// the shared-memory tree otherwise).
pub fn kv_attn_beam_subgroup_wgsl(src: &str) -> String {
    let (head, rest) = src
        .split_once("// Reduce tile max.")
        .expect("kv_attn_beam max marker");
    let (_, mid) = rest
        .split_once("// End reduce tile max.")
        .expect("kv_attn_beam max end marker");
    let (mid, tail_wrap) = mid
        .split_once("// Reduce tile sum.")
        .expect("kv_attn_beam sum marker");
    let (_, tail) = tail_wrap
        .split_once("// End reduce tile sum.")
        .expect("kv_attn_beam sum end marker");
    let head = head.replace(
        "@builtin(local_invocation_index) li: u32) {",
        "@builtin(local_invocation_index) li: u32,\n         @builtin(subgroup_id) sg: u32,\n         @builtin(subgroup_invocation_id) lane: u32,\n         @builtin(subgroup_size) width: u32,\n         @builtin(num_subgroups) nsg: u32) {\n    let can_sg = width >= 1u && (width & (width - 1u)) == 0u && width <= 128u && (nsg * width) == 128u;",
    );
    let max_red = r#"        var tmax = NEG_INF;
        if (can_sg) {
            let sm = subgroupMax(s);
            if (lane == 0u) { red_max[sg] = sm; }
            workgroupBarrier();
            for (var ri = 0u; ri < nsg; ri = ri + 1u) {
                tmax = max(tmax, red_max[ri]);
            }
        } else {
            red_max[li] = s;
            workgroupBarrier();
            var stride = 64u;
            loop {
                if (stride == 0u) { break; }
                if (li < stride) { red_max[li] = max(red_max[li], red_max[li + stride]); }
                workgroupBarrier();
                stride = stride >> 1u;
            }
            tmax = red_max[0];
        }
"#;
    let sum_red = r#"        var tsum = 0.0;
        if (can_sg) {
            let ss = subgroupAdd(w);
            if (lane == 0u) { red_sum[sg] = ss; }
            workgroupBarrier();
            for (var ri = 0u; ri < nsg; ri = ri + 1u) {
                tsum = tsum + red_sum[ri];
            }
        } else {
            red_sum[li] = w;
            workgroupBarrier();
            var stride = 64u;
            loop {
                if (stride == 0u) { break; }
                if (li < stride) { red_sum[li] = red_sum[li] + red_sum[li + stride]; }
                workgroupBarrier();
                stride = stride >> 1u;
            }
            tsum = red_sum[0];
        }
"#;
    format!("{head}{max_red}{mid}{sum_red}{tail}")
}

/// Generate the subgroup-reduced variant of `gemv16_m3_rm_2col.wgsl`.
pub fn gemv_rm_2col_subgroup_wgsl(src: &str) -> String {
    let (prefix, reduction) = src
        .split_once("// Reduce the 32 partial sums.")
        .expect("gemv_rm_2col shader reduction marker");
    let prefix = prefix.replace(
        "@builtin(local_invocation_index) tid: u32) {",
        "@builtin(local_invocation_index) li: u32,\n         @builtin(subgroup_id) sg: u32,\n         @builtin(subgroup_invocation_id) lane: u32,\n         @builtin(subgroup_size) width: u32,\n         @builtin(num_subgroups) nsg: u32) {\n    let can_sg = width >= 1u && (width & (width - 1u)) == 0u\n        && (width >= 32u || (32u % width) == 0u)\n        && (nsg * width) == 128u;\n    let tid = select(li, sg * width + lane, can_sg);",
    );
    let mut code = format!(
        "{prefix}\n    var merged = 1u;\n    if (can_sg) {{\n        merged = clamp(width, 1u, 32u);\n        if (width <= 32u) {{\n            a0 = subgroupAdd(a0);\n            a1 = subgroupAdd(a1);\n        }} else {{\n            for (var d = 1u; d < 32u; d *= 2u) {{\n                a0 += subgroupShuffleXor(a0, d);\n                a1 += subgroupShuffleXor(a1, d);\n            }}\n        }}\n    }}\n"
    );
    let tail = reduction
        .replace(
            "red0[tid] = a0;\n    red1[tid] = a1;\n    workgroupBarrier();",
            "if (merged < 32u) {\n        red0[tid] = a0;\n        red1[tid] = a1;\n        workgroupBarrier();\n    }",
        )
        .replace(
            "var j = 1u; j < 32u; j++",
            "var j = merged; j < 32u; j += merged",
        );
    code.push_str(&tail);
    code
}

pub fn validate_all() -> Result<()> {
    for (name, src) in NN_SHADERS {
        validate_shader(name, src)?;
    }
    validate_shader("nn.gemv_rm_sg", &gemv_rm_subgroup_wgsl(GEMV_RM_SHADER))?;
    validate_shader("nn.gemv_m4_rm_sg", &gemv_rm_subgroup_wgsl(GEMV_M4_RM_SHADER))?;
    validate_shader("nn.gemv_m3_rm_2col_sg", &gemv_rm_2col_subgroup_wgsl(GEMV_M3_2COL_SHADER))?;
    validate_shader("nn.kv_attn_beam_sg", &kv_attn_beam_subgroup_wgsl(KV_ATTN_BEAM_SHADER))?;
    Ok(())
}

// ---------------------------------------------------------------- f16 packing

pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let mut exp = ((bits >> 23) & 0xff) as i32;
    let mut mant = bits & 0x7f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 };
    }
    exp = exp - 127 + 15;
    if exp >= 31 {
        return sign | 0x7c00;
    }
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        mant |= 0x80_0000;
        let shift = (14 - exp) as u32;
        let round = (mant >> shift) & 1;
        let half = (1u32 << (shift - 1)) - 1;
        let m = (mant + half + round) >> shift;
        return sign | (m as u16);
    }
    let round = (mant >> 13) & 1;
    let mut m = (mant + 0xfff + round) >> 13;
    if m == 0x400 {
        m = 0;
        exp += 1;
        if exp >= 31 {
            return sign | 0x7c00;
        }
    }
    sign | ((exp as u16) << 10) | (m as u16)
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut e = -14;
            let mut m = mant;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

pub fn pack_pair(a: f32, b: f32) -> u32 {
    (f32_to_f16(a) as u32) | ((f32_to_f16(b) as u32) << 16)
}

/// Pack four consecutive values as `vec2<u32>`: x = (a,b), y = (c,d).
pub fn pack4(a: f32, b: f32, c: f32, d: f32) -> [u32; 2] {
    [pack_pair(a, b), pack_pair(c, d)]
}

// ------------------------------------------------------------------- device

#[derive(Clone, Hash, PartialEq, Eq)]
struct BgKey {
    layout: usize,
    bufs: [Option<wgpu::Buffer>; 6],
}

/// Backend-agnostic compute buffer (`wgpu::Buffer` on GPU, `CpuBuf` on CPU).
#[derive(Clone)]
pub enum NnBuf {
    Gpu(wgpu::Buffer),
    Cpu(CpuBuf),
}

impl NnBuf {
    #[inline]
    fn gpu(&self) -> &wgpu::Buffer {
        match self {
            NnBuf::Gpu(b) => b,
            NnBuf::Cpu(_) => panic!("expected GPU NnBuf, got CPU buffer"),
        }
    }

    #[inline]
    fn cpu(&self) -> &CpuBuf {
        match self {
            NnBuf::Cpu(b) => b,
            NnBuf::Gpu(_) => panic!("expected CPU NnBuf, got GPU buffer"),
        }
    }
}

/// RAII scope that caches dynamic-uniform bind groups across repeated dispatches
/// (e.g. Euler diffusion steps) and clears all buffer refs on drop.
pub struct BgCacheGuard<'a> {
    cache: Option<&'a RefCell<Option<HashMap<BgKey, wgpu::BindGroup>>>>,
}

impl Drop for BgCacheGuard<'_> {
    fn drop(&mut self) {
        if let Some(c) = self.cache {
            *c.borrow_mut() = None;
        }
    }
}

enum NnInner {
    Gpu(Box<GpuNn>),
    Cpu,
}

/// Dual-backend neural operator facade (`wgpu` GPU or pure safe Rust CPU).
pub struct Nn {
    inner: NnInner,
}

struct GpuNn {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub report: AdapterReport,
    pub _instance: wgpu::Instance,
    pub _adapter: wgpu::Adapter,
    pub max_wg: u32,
    primed: Cell<bool>,
    uniform_arena: wgpu::Buffer,
    uniform_align: u64,
    uniform_cursor: Cell<u64>,
    staging: RefCell<Option<(wgpu::Buffer, usize)>>,
    bg_cache: RefCell<Option<HashMap<BgKey, wgpu::BindGroup>>>,
    lay_lin: wgpu::BindGroupLayout,
    lay_rms: wgpu::BindGroupLayout,
    lay_elem: wgpu::BindGroupLayout,
    lay_axpy: wgpu::BindGroupLayout,
    lay_scale: wgpu::BindGroupLayout,
    lay_copy: wgpu::BindGroupLayout,
    lay_attn: wgpu::BindGroupLayout,
    lay_kv: wgpu::BindGroupLayout,
    lay_rope: wgpu::BindGroupLayout,
    lay_dw: wgpu::BindGroupLayout,
    lay_out3: wgpu::BindGroupLayout,
    p_gemm: wgpu::ComputePipeline,
    p_gemm_dense: wgpu::ComputePipeline,
    p_gemm_dense_add: wgpu::ComputePipeline,
    p_gemm_dense_small: Option<wgpu::ComputePipeline>,
    p_gemm_dense_v2: Option<wgpu::ComputePipeline>,
    p_gemm_dense_v2_add: Option<wgpu::ComputePipeline>,
    p_gemm_dense_silu_mul: wgpu::ComputePipeline,
    dit_q_tile: u32,
    p_conv_k5_reflect: wgpu::ComputePipeline,
    p_conv_k5_reflect_add: wgpu::ComputePipeline,
    p_conv: wgpu::ComputePipeline,
    p_gemm_add: wgpu::ComputePipeline,
    p_conv_add: wgpu::ComputePipeline,
    p_gemv: wgpu::ComputePipeline,
    p_gemv_fast: wgpu::ComputePipeline,
    p_gemv_m4_fast: wgpu::ComputePipeline,
    p_gemv_rm: wgpu::ComputePipeline,
    p_gemv_rm_gelu: wgpu::ComputePipeline,
    p_gemv_rm_add: wgpu::ComputePipeline,
    p_gemv_m4_rm: wgpu::ComputePipeline,
    p_gemv_m4_rm_gelu: wgpu::ComputePipeline,
    p_gemv_m4_rm_add: wgpu::ComputePipeline,
    p_gemv_m3_rm: wgpu::ComputePipeline,
    p_gemv_m3_rm_gelu: wgpu::ComputePipeline,
    p_gemv_m3_rm_add: wgpu::ComputePipeline,
    m3_cols: u32,
    p_gemm_rm: wgpu::ComputePipeline,
    p_gemm_rm_add: wgpu::ComputePipeline,
    p_ln: wgpu::ComputePipeline,
    p_rms: wgpu::ComputePipeline,
    p_gelu: wgpu::ComputePipeline,
    p_silu: wgpu::ComputePipeline,
    p_mish: wgpu::ComputePipeline,
    p_axpy: wgpu::ComputePipeline,
    p_scale: wgpu::ComputePipeline,
    p_copy: wgpu::ComputePipeline,
    p_attn: wgpu::ComputePipeline,
    p_attn_hd128: wgpu::ComputePipeline,
    p_attn_qkv_dit: wgpu::ComputePipeline,
    p_rope_qkv: wgpu::ComputePipeline,
    p_wn_update: wgpu::ComputePipeline,
    p_wn_pack: wgpu::ComputePipeline,
    p_kv: wgpu::ComputePipeline,
    p_rope_i: wgpu::ComputePipeline,
    p_rope_h: wgpu::ComputePipeline,
    p_dw: wgpu::ComputePipeline,
    p_upsample2: wgpu::ComputePipeline,
    p_adaln: wgpu::ComputePipeline,
    p_affine_col: wgpu::ComputePipeline,
    p_split_qkv: wgpu::ComputePipeline,
    p_mul: wgpu::ComputePipeline,
    p_gated: wgpu::ComputePipeline,
    p_add_strided: wgpu::ComputePipeline,
    p_upsample_to: wgpu::ComputePipeline,
    p_wn_gate: wgpu::ComputePipeline,
    p_gn_stats: wgpu::ComputePipeline,
    p_gn_apply: wgpu::ComputePipeline,
    p_reflect_pad: wgpu::ComputePipeline,
    p_gelu_new: wgpu::ComputePipeline,
    p_relu: wgpu::ComputePipeline,
    p_split_qkv_i: wgpu::ComputePipeline,
    p_permute_relu: wgpu::ComputePipeline,
    p_rel_attn: wgpu::ComputePipeline,
    p_glu: wgpu::ComputePipeline,
    p_geglu: wgpu::ComputePipeline,
    p_gemv_m: wgpu::ComputePipeline,
    p_kv_pack_append: wgpu::ComputePipeline,
    p_kv_pack_qkv: wgpu::ComputePipeline,
    p_kv_attn_beam: wgpu::ComputePipeline,
    p_ada_wb: wgpu::ComputePipeline,
    p_swiglu: wgpu::ComputePipeline,
    p_cfg_euler: wgpu::ComputePipeline,
    lay_rel: wgpu::BindGroupLayout,
    lay_kv_beam: wgpu::BindGroupLayout,
    lay_rww: wgpu::BindGroupLayout,
    lay_lin_gate: wgpu::BindGroupLayout,
    lay_gn: wgpu::BindGroupLayout,
}

fn make_pipeline_const(
    device: &wgpu::Device,
    label: &str,
    wgsl: &str,
    layout: &wgpu::PipelineLayout,
    constants: &[(&str, f64)],
) -> wgpu::ComputePipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module: &module,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions {
            constants,
            ..Default::default()
        },
        cache: None,
    })
}

impl GpuNn {
    /// Reuse an existing [`DeviceState`] (shares the underlying ref-counted wgpu
    /// device/queue without opening a duplicate backend handle).
    fn open_on(dev: &DeviceState) -> Self {
        let dev = dev.clone();
        let d = &dev.device;
        use BindingKind::{Read as R, UniformDyn as U, Write as W};
        let uniform_align = (d.limits().min_uniform_buffer_offset_alignment as u64).max(UNIFORM_SLOT_BYTES);
        let uniform_arena = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nn.uniform_arena"),
            size: UNIFORM_ARENA_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let lay_lin = make_layout(d, "nn.lin", &[U, R, R, R, W]);
        let lay_rms = make_layout(d, "nn.rms", &[U, R, R, W]);
        let lay_elem = make_layout(d, "nn.elem", &[U, R, W]);
        let lay_axpy = make_layout(d, "nn.axpy", &[U, R, R, W]);
        let lay_scale = make_layout(d, "nn.scale", &[U, R, W]);
        let lay_copy = make_layout(d, "nn.copy", &[U, R, W]);
        let lay_attn = make_layout(d, "nn.attn", &[U, R, R, R, W]);
        let lay_kv = make_layout(d, "nn.kv", &[U, R, R, R, W]);
        let lay_rope = make_layout(d, "nn.rope", &[U, W]);
        let lay_dw = make_layout(d, "nn.dw", &[U, R, R, R, W]);
        let lay_out3 = make_layout(d, "nn.out3", &[U, R, W, W, W]);
        let lay_gn = make_layout(d, "nn.gn", &[U, R, R, R, R, W]);
        let lay_rel = make_layout(d, "nn.rel", &[U, R, R, R, R, R, W]);
        let lay_kv_beam = make_layout(d, "nn.kv_beam", &[U, R, R, R, R, W]);
        let lay_rww = make_layout(d, "nn.rww", &[U, R, W, W]);
        let lay_lin_gate = make_layout(d, "nn.lin_gate", &[U, R, R, R, W, R]);

        let pl_lin = make_pipeline_layout(d, "nn.pl.lin", &lay_lin);
        let pl_rms = make_pipeline_layout(d, "nn.pl.rms", &lay_rms);
        let pl_elem = make_pipeline_layout(d, "nn.pl.elem", &lay_elem);
        let pl_axpy = make_pipeline_layout(d, "nn.pl.axpy", &lay_axpy);
        let pl_scale = make_pipeline_layout(d, "nn.pl.scale", &lay_scale);
        let pl_copy = make_pipeline_layout(d, "nn.pl.copy", &lay_copy);
        let pl_attn = make_pipeline_layout(d, "nn.pl.attn", &lay_attn);
        let pl_kv = make_pipeline_layout(d, "nn.pl.kv", &lay_kv);
        let pl_rope = make_pipeline_layout(d, "nn.pl.rope", &lay_rope);
        let pl_dw = make_pipeline_layout(d, "nn.pl.dw", &lay_dw);
        let pl_out3 = make_pipeline_layout(d, "nn.pl.out3", &lay_out3);
        let pl_gn = make_pipeline_layout(d, "nn.pl.gn", &lay_gn);
        let pl_rel = make_pipeline_layout(d, "nn.pl.rel", &lay_rel);
        let pl_kv_beam = make_pipeline_layout(d, "nn.pl.kv_beam", &lay_kv_beam);
        let pl_rww = make_pipeline_layout(d, "nn.pl.rww", &lay_rww);
        let pl_lin_gate = make_pipeline_layout(d, "nn.pl.lin_gate", &lay_lin_gate);

        let use_f16 = dev.shader_f16 && d.features().contains(wgpu::Features::SHADER_F16);
        let dense_src = if use_f16 {
            GEMM_DENSE_F16_64X128_SHADER
        } else {
            GEMM_DENSE_64X128_SHADER
        };
        let dense_silu_src = if use_f16 {
            GEMM_DENSE_F16_SILU_MUL_SHADER
        } else {
            GEMM_DENSE_SILU_MUL_SHADER
        };
        let k5_src = if use_f16 {
            CONV_K5_REFLECT_F16_V2_SHADER
        } else {
            CONV_K5_REFLECT_V2_SHADER
        };
        let (attn_dit_src, dit_q_tile) = if use_f16 {
            (ATTN_QKV_DIT_F16_V2_SHADER, 16u32)
        } else {
            (ATTN_QKV_DIT_SHADER, 8u32)
        };
        let (p_gemm_dense_small, p_gemm_dense_v2, p_gemm_dense_v2_add) = if use_f16 {
            (None, None, None)
        } else {
            (
                Some(make_pipeline(d, "nn.gemm_dense_small_v2", GEMM_DENSE_SMALL_V2_SHADER, &pl_lin)),
                Some(make_pipeline(d, "nn.gemm_dense_v2", GEMM_DENSE_V2_SHADER, &pl_lin)),
                Some(make_pipeline_const(d, "nn.gemm_dense_v2_add", GEMM_DENSE_V2_SHADER, &pl_lin, &[("add_residual", 1.0)])),
            )
        };
        let use_sg = dev.report.subgroups && d.features().contains(wgpu::Features::SUBGROUP);
        let gemv_rm_src = if use_sg {
            gemv_rm_subgroup_wgsl(GEMV_RM_SHADER)
        } else {
            GEMV_RM_SHADER.to_owned()
        };
        let gemv_m4_rm_src = if use_sg {
            gemv_rm_subgroup_wgsl(GEMV_M4_RM_SHADER)
        } else {
            GEMV_M4_RM_SHADER.to_owned()
        };
        let kv_beam_src = if use_sg {
            kv_attn_beam_subgroup_wgsl(KV_ATTN_BEAM_SHADER)
        } else {
            KV_ATTN_BEAM_SHADER.to_owned()
        };
        let (p_gemv_m3_rm, p_gemv_m3_rm_gelu, p_gemv_m3_rm_add, m3_cols) = if !use_f16 && use_sg {
            let s = gemv_rm_2col_subgroup_wgsl(GEMV_M3_2COL_SHADER);
            (
                make_pipeline(d, "nn.gemv_m3_rm_2col", &s, &pl_lin),
                make_pipeline_const(d, "nn.gemv_m3_rm_2col_gelu", &s, &pl_lin, &[("epilogue", 1.0)]),
                make_pipeline_const(d, "nn.gemv_m3_rm_2col_add", &s, &pl_lin, &[("epilogue", 2.0)]),
                8u32,
            )
        } else {
            (
                make_pipeline_const(d, "nn.gemv_m3_rm", &gemv_m4_rm_src, &pl_lin, &[("fixed_m", 3.0)]),
                make_pipeline_const(d, "nn.gemv_m3_rm_gelu", &gemv_m4_rm_src, &pl_lin, &[("epilogue", 1.0), ("fixed_m", 3.0)]),
                make_pipeline_const(d, "nn.gemv_m3_rm_add", &gemv_m4_rm_src, &pl_lin, &[("epilogue", 2.0), ("fixed_m", 3.0)]),
                4u32,
            )
        };
        Self {
            p_gemm: make_pipeline(d, "nn.gemm", GEMM_SHADER, &pl_lin),
            p_gemm_dense: make_pipeline(d, "nn.gemm_dense", dense_src, &pl_lin),
            p_gemm_dense_add: make_pipeline_const(d, "nn.gemm_dense_add", dense_src, &pl_lin, &[("add_residual", 1.0)]),
            p_gemm_dense_small,
            p_gemm_dense_v2,
            p_gemm_dense_v2_add,
            p_gemm_dense_silu_mul: make_pipeline(d, "nn.gemm_dense_silu_mul", dense_silu_src, &pl_lin_gate),
            dit_q_tile,
            p_conv_k5_reflect: make_pipeline(d, "nn.conv_k5_reflect", k5_src, &pl_lin),
            p_conv_k5_reflect_add: make_pipeline_const(d, "nn.conv_k5_reflect_add", k5_src, &pl_lin, &[("add_residual", 1.0)]),
            p_conv: make_pipeline_const(d, "nn.conv", CONV_SHADER, &pl_lin, &[("CONVOLUTION", 1.0)]),
            p_gemm_add: make_pipeline_const(d, "nn.gemm_add", GEMM_SHADER, &pl_lin, &[("add_residual", 1.0)]),
            p_conv_add: make_pipeline_const(d, "nn.conv_add", CONV_SHADER, &pl_lin, &[("CONVOLUTION", 1.0), ("add_residual", 1.0)]),
            p_gemv: make_pipeline(d, "nn.gemv", GEMV_SHADER, &pl_lin),
            p_gemv_fast: make_pipeline(d, "nn.gemv_fast", GEMV_FAST_SHADER, &pl_lin),
            p_gemv_m4_fast: make_pipeline(d, "nn.gemv_m4_fast", GEMV_M4_FAST_SHADER, &pl_lin),
            p_gemv_rm: make_pipeline(d, "nn.gemv_rm", &gemv_rm_src, &pl_lin),
            p_gemv_rm_gelu: make_pipeline_const(d, "nn.gemv_rm_gelu", &gemv_rm_src, &pl_lin, &[("epilogue", 1.0)]),
            p_gemv_rm_add: make_pipeline_const(d, "nn.gemv_rm_add", &gemv_rm_src, &pl_lin, &[("epilogue", 2.0)]),
            p_gemv_m4_rm: make_pipeline(d, "nn.gemv_m4_rm", &gemv_m4_rm_src, &pl_lin),
            p_gemv_m4_rm_gelu: make_pipeline_const(d, "nn.gemv_m4_rm_gelu", &gemv_m4_rm_src, &pl_lin, &[("epilogue", 1.0)]),
            p_gemv_m4_rm_add: make_pipeline_const(d, "nn.gemv_m4_rm_add", &gemv_m4_rm_src, &pl_lin, &[("epilogue", 2.0)]),
            p_gemv_m3_rm,
            p_gemv_m3_rm_gelu,
            p_gemv_m3_rm_add,
            m3_cols,
            p_gemm_rm: make_pipeline(d, "nn.gemm_rm", GEMM_RM_SHADER, &pl_lin),
            p_gemm_rm_add: make_pipeline_const(d, "nn.gemm_rm_add", GEMM_RM_SHADER, &pl_lin, &[("add_residual", 1.0)]),
            p_ln: make_pipeline(d, "nn.ln", LN_SHADER, &pl_lin),
            p_rms: make_pipeline(d, "nn.rms", RMS_SHADER, &pl_rms),
            p_gelu: make_pipeline(d, "nn.gelu", GELU_SHADER, &pl_elem),
            p_silu: make_pipeline(d, "nn.silu", SILU_SHADER, &pl_elem),
            p_mish: make_pipeline(d, "nn.mish", MISH_SHADER, &pl_elem),
            p_axpy: make_pipeline(d, "nn.axpy", AXPY_SHADER, &pl_axpy),
            p_scale: make_pipeline(d, "nn.scale", SCALE_SHADER, &pl_scale),
            p_copy: make_pipeline(d, "nn.copy", COPY_SHADER, &pl_copy),
            p_attn: make_pipeline(d, "nn.attn", ATTN_SHADER, &pl_attn),
            p_attn_hd128: make_pipeline(d, "nn.attn_hd128", ATTN_HD128_SHADER, &pl_attn),
            p_attn_qkv_dit: make_pipeline(d, "nn.attn_qkv_dit", attn_dit_src, &pl_elem),
            p_rope_qkv: make_pipeline(d, "nn.rope_qkv", ROPE_QKV_SHADER, &pl_elem),
            p_wn_update: make_pipeline(d, "nn.wn_update", WN_UPDATE_SHADER, &pl_rww),
            p_wn_pack: make_pipeline(d, "nn.wn_pack", WN_PACK_SHADER, &pl_elem),
            p_kv: make_pipeline(d, "nn.kv", KV_ATTN_SHADER, &pl_kv),
            p_rope_i: make_pipeline(d, "nn.rope_i", ROPE_I_SHADER, &pl_rope),
            p_rope_h: make_pipeline(d, "nn.rope_h", ROPE_H_SHADER, &pl_rope),
            p_dw: make_pipeline(d, "nn.dw", DWCONV_SHADER, &pl_dw),
            p_upsample2: make_pipeline(d, "nn.upsample2", UPSAMPLE2_SHADER, &pl_elem),
            p_adaln: make_pipeline(d, "nn.adaln", ADALN_SHADER, &pl_lin),
            p_affine_col: make_pipeline(d, "nn.affine_col", AFFINE_COL_SHADER, &pl_axpy),
            p_split_qkv: make_pipeline(d, "nn.split_qkv", SPLIT_QKV_SHADER, &pl_out3),
            p_mul: make_pipeline(d, "nn.mul", MUL_SHADER, &pl_axpy),
            p_gated: make_pipeline(d, "nn.gated", GATED_SHADER, &pl_elem),
            p_add_strided: make_pipeline(d, "nn.add_strided", ADD_STRIDED_SHADER, &pl_scale),
            p_upsample_to: make_pipeline(d, "nn.upsample_to", UPSAMPLE_TO_SHADER, &pl_elem),
            p_wn_gate: make_pipeline(d, "nn.wn_gate", WN_GATE_SHADER, &pl_axpy),
            p_gn_stats: make_pipeline(d, "nn.gn_stats", GN_STATS_SHADER, &pl_elem),
            p_gn_apply: make_pipeline(d, "nn.gn_apply", GN_APPLY_SHADER, &pl_gn),
            p_reflect_pad: make_pipeline(d, "nn.reflect_pad", REFLECT_PAD_SHADER, &pl_elem),
            p_gelu_new: make_pipeline(d, "nn.gelu_new", GELU_NEW_SHADER, &pl_elem),
            p_relu: make_pipeline(d, "nn.relu", RELU_SHADER, &pl_elem),
            p_split_qkv_i: make_pipeline(d, "nn.split_qkv_i", SPLIT_QKV_I_SHADER, &pl_out3),
            p_permute_relu: make_pipeline(d, "nn.permute_relu", PERMUTE_RELU_SHADER, &pl_axpy),
            p_rel_attn: make_pipeline(d, "nn.rel_attn", REL_ATTN_SHADER, &pl_rel),
            p_glu: make_pipeline(d, "nn.glu", GLU_SHADER, &pl_elem),
            p_geglu: make_pipeline(d, "nn.geglu", GEGLU_SHADER, &pl_elem),
            p_gemv_m: make_pipeline(d, "nn.gemv_m", GEMV_M_SHADER, &pl_lin),
            p_kv_pack_append: make_pipeline(d, "nn.kv_pack_append", KV_PACK_APPEND_SHADER, &pl_elem),
            p_kv_pack_qkv: make_pipeline(d, "nn.kv_pack_qkv", KV_PACK_QKV_SHADER, &pl_out3),
            p_kv_attn_beam: make_pipeline(d, "nn.kv_attn_beam", &kv_beam_src, &pl_kv_beam),
            p_ada_wb: make_pipeline(d, "nn.ada_wb", ADA_WB_SHADER, &pl_elem),
            p_swiglu: make_pipeline(d, "nn.swiglu", SWIGLU_SHADER, &pl_elem),
            p_cfg_euler: make_pipeline(d, "nn.cfg_euler", CFG_EULER_SHADER, &pl_elem),
            lay_rel,
            lay_kv_beam,
            lay_rww,
            lay_lin_gate,
            lay_gn,
            max_wg: d.limits().max_compute_workgroups_per_dimension.max(1),
            primed: Cell::new(false),
            uniform_arena,
            uniform_align,
            uniform_cursor: Cell::new(0),
            staging: RefCell::new(None),
            bg_cache: RefCell::new(None),
            device: dev.device,
            queue: dev.queue,
            report: dev.report,
            _instance: dev._instance,
            _adapter: dev._adapter,
            lay_lin,
            lay_rms,
            lay_elem,
            lay_axpy,
            lay_scale,
            lay_copy,
            lay_attn,
            lay_kv,
            lay_rope,
            lay_dw,
            lay_out3,
        }
    }

    /// Clone the ref-counted [`DeviceState`] so other GPU modules can share it.
    fn device_state(&self) -> DeviceState {
        DeviceState {
            _instance: self._instance.clone(),
            _adapter: self._adapter.clone(),
            device: self.device.clone(),
            queue: self.queue.clone(),
            binding_arrays: self.report.binding_arrays,
            shader_f16: self.report.shader_f16,
            report: self.report.clone(),
        }
    }

    pub fn batch(&self, label: &'static str) -> Batch<'_> {
        Batch::new(&self.device, &self.queue, &self.primed, label)
    }

    pub fn alloc(&self, len: usize, label: &str) -> wgpu::Buffer {
        storage_buffer(&self.device, len, label)
    }

    pub fn upload(&self, data: &[f32], label: &str) -> wgpu::Buffer {
        let buf = self.alloc(data.len(), label);
        if !data.is_empty() {
            self.queue.write_buffer(&buf, 0, bytemuck::cast_slice(data));
        }
        buf
    }

    pub fn upload_words(&self, words: &[u32], label: &str) -> wgpu::Buffer {
        let buf = self.alloc(words.len(), label);
        if !words.is_empty() {
            self.queue.write_buffer(&buf, 0, bytemuck::cast_slice(words));
        }
        buf
    }

    pub fn download(&self, buf: &wgpu::Buffer, len: usize) -> Result<Vec<f32>> {
        self.download_inner(None, buf, len)
    }

    /// Finish `batch` and record the readback copy on the same command encoder,
    /// saving one command buffer submission per token.
    pub fn download_with_batch(
        &self,
        batch: &mut Batch<'_>,
        buf: &wgpu::Buffer,
        len: usize,
    ) -> Result<Vec<f32>> {
        self.download_inner(Some(batch), buf, len)
    }

    fn download_inner(
        &self,
        batch: Option<&mut Batch<'_>>,
        buf: &wgpu::Buffer,
        len: usize,
    ) -> Result<Vec<f32>> {
        if len == 0 {
            if let Some(b) = batch {
                b.finish();
            }
            return Ok(Vec::new());
        }
        let bytes = (len * std::mem::size_of::<f32>()) as u64;
        let mut guard = self.staging.borrow_mut();
        let need_new = guard.as_ref().is_none_or(|(_, cap)| *cap < len);
        if need_new {
            let cap = len.max(8196);
            let sb = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("nn.staging"),
                size: (cap * std::mem::size_of::<f32>()) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            *guard = Some((sb, cap));
        }
        let staging = &guard.as_ref().unwrap().0;
        if let Some(b) = batch {
            b.finish_with_copy(buf, 0, staging, 0, bytes);
        } else {
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("nn.readback"),
                });
            enc.copy_buffer_to_buffer(buf, 0, staging, 0, bytes);
            self.queue.submit(Some(enc.finish()));
        }
        let slice = staging.slice(..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| anyhow::anyhow!("nn readback channel: {e}"))?
            .map_err(|e| anyhow::anyhow!("nn readback map: {e}"))?;
        let data = slice
            .get_mapped_range()
            .map_err(|e| anyhow::anyhow!("nn readback range: {e}"))?;
        let out = bytemuck::cast_slice::<u8, f32>(&data).to_vec();
        drop(data);
        staging.unmap();
        Ok(out)
    }

    fn alloc_uniform(&self, batch: &mut Batch<'_>, words: &[u32]) -> u32 {
        let mut off = self.uniform_cursor.get();
        if off + self.uniform_align > UNIFORM_ARENA_BYTES {
            batch.finish();
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            off = 0;
        }
        let mut padded = [0u32; 16];
        let n = words.len().min(16);
        padded[..n].copy_from_slice(&words[..n]);
        self.queue
            .write_buffer(&self.uniform_arena, off, bytemuck::cast_slice(&padded));
        self.uniform_cursor.set(off + self.uniform_align);
        off as u32
    }

    pub fn begin_bg_cache(&self) -> BgCacheGuard<'_> {
        *self.bg_cache.borrow_mut() = Some(HashMap::new());
        BgCacheGuard { cache: Some(&self.bg_cache) }
    }

    fn dispatch_u(
        &self,
        batch: &mut Batch<'_>,
        pipe: &wgpu::ComputePipeline,
        layout: &wgpu::BindGroupLayout,
        words: &[u32],
        bufs: &[&wgpu::Buffer],
        grid: (u32, u32, u32),
    ) {
        let off = self.alloc_uniform(batch, words);
        let mut cache_guard = self.bg_cache.borrow_mut();
        if let Some(map) = cache_guard.as_mut() {
            if bufs.len() <= 6 {
                let mut key_bufs: [Option<wgpu::Buffer>; 6] = [None, None, None, None, None, None];
                for (dst, &b) in key_bufs.iter_mut().zip(bufs) {
                    *dst = Some(b.clone());
                }
                let key = BgKey {
                    layout: layout as *const wgpu::BindGroupLayout as usize,
                    bufs: key_bufs,
                };
                let bg = map.entry(key).or_insert_with(|| {
                    make_bind_group_dyn(
                        &self.device,
                        layout,
                        "nn.bg",
                        &self.uniform_arena,
                        UNIFORM_SLOT_BYTES,
                        bufs,
                    )
                });
                batch.dispatch_dyn(pipe, bg, off, grid);
                return;
            }
        }
        drop(cache_guard);
        let bg = make_bind_group_dyn(
            &self.device,
            layout,
            "nn.bg",
            &self.uniform_arena,
            UNIFORM_SLOT_BYTES,
            bufs,
        );
        batch.dispatch_dyn(pipe, &bg, off, grid);
    }

    fn grid_1d(&self, len: usize) -> (u32, u32, u32) {
        let groups = (len as u32).div_ceil(256);
        let max_x = self.max_wg.min(32768).max(1);
        let gx = groups.min(max_x);
        let gy = groups.div_ceil(gx);
        (gx, gy, 1)
    }
}

impl Nn {
    pub fn open(spec: Option<&str>) -> Result<Self> {
        if is_cpu_spec(spec) {
            return Ok(Self::open_cpu());
        }
        if is_auto_spec(spec) {
            return match open_device(Some("auto")) {
                Ok(dev) => Ok(Self::open_on(&dev)),
                Err(err) => {
                    eprintln!(
                        "[device] no usable hardware GPU ({err:#}); falling back to pure-Rust CPU backend"
                    );
                    Ok(Self::open_cpu())
                }
            };
        }
        let dev = open_device(spec)?;
        Ok(Self::open_on(&dev))
    }

    pub fn open_cpu() -> Self {
        Self {
            inner: NnInner::Cpu,
        }
    }

    /// Reuse an existing [`DeviceState`] (shares the underlying ref-counted wgpu
    /// device/queue without opening a duplicate backend handle).
    pub fn open_on(dev: &DeviceState) -> Self {
        Self {
            inner: NnInner::Gpu(Box::new(GpuNn::open_on(dev))),
        }
    }

    #[inline]
    pub fn is_cpu(&self) -> bool {
        matches!(self.inner, NnInner::Cpu)
    }

    pub fn summary(&self) -> String {
        match &self.inner {
            NnInner::Gpu(g) => g.report.summary(),
            NnInner::Cpu => format!("cpu (pure-Rust rayon, {} threads)", rayon::current_num_threads()),
        }
    }

    pub fn try_device_state(&self) -> Option<DeviceState> {
        match &self.inner {
            NnInner::Gpu(g) => Some(g.device_state()),
            NnInner::Cpu => None,
        }
    }

    /// Clone the ref-counted [`DeviceState`] so other GPU modules can share it.
    pub fn device_state(&self) -> DeviceState {
        self.try_device_state()
            .expect("Nn::device_state() called on CPU backend")
    }

    pub fn sync(&self) {
        if let NnInner::Gpu(g) = &self.inner {
            let _ = g.device.poll(wgpu::PollType::wait_indefinitely());
        }
    }

    pub fn write_buf(&self, buf: &NnBuf, byte_offset: u64, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        match (&self.inner, buf) {
            (NnInner::Gpu(g), NnBuf::Gpu(b)) => g.queue.write_buffer(b, byte_offset, data),
            (NnInner::Cpu, NnBuf::Cpu(b)) => b.write_bytes(byte_offset, data),
            _ => panic!("Nn/NnBuf backend mismatch in write_buf"),
        }
    }

    pub fn max_storage_binding_size(&self) -> u64 {
        let base = match &self.inner {
            NnInner::Gpu(g) => g.device.limits().max_storage_buffer_binding_size as u64,
            NnInner::Cpu => 1u64 << 60,
        };
        if let Ok(v) = std::env::var("INDEX_TTS_MAX_BIND_BYTES") {
            if let Ok(cap) = v.parse::<u64>() {
                return base.min(cap.max(1024));
            }
        }
        base
    }

    pub fn check_bind_limit(&self, elems: usize, label: &str) -> Result<()> {
        if elems > u32::MAX as usize {
            bail!("nn: {label} has {elems} elements, exceeding u32");
        }
        let bytes = elems
            .checked_mul(std::mem::size_of::<f32>())
            .context("nn: buffer byte size overflow")? as u64;
        let max_buf = match &self.inner {
            NnInner::Gpu(g) => g.device.limits().max_buffer_size,
            NnInner::Cpu => 1u64 << 60,
        };
        let max_bind = self.max_storage_binding_size();
        let limit = max_buf.min(max_bind);
        if bytes > limit {
            bail!(
                "nn: {label} needs {bytes} bytes, exceeding storage binding/buffer limit {limit} (max_buffer={max_buf}, max_bind={max_bind})"
            );
        }
        Ok(())
    }

    pub fn batch(&self, label: &'static str) -> Batch<'_> {
        match &self.inner {
            NnInner::Gpu(g) => g.batch(label),
            NnInner::Cpu => Batch::cpu(),
        }
    }

    pub fn alloc(&self, len: usize, label: &str) -> NnBuf {
        match &self.inner {
            NnInner::Gpu(g) => NnBuf::Gpu(g.alloc(len, label)),
            NnInner::Cpu => NnBuf::Cpu(CpuBuf::zeros(len)),
        }
    }

    pub fn upload(&self, data: &[f32], label: &str) -> NnBuf {
        match &self.inner {
            NnInner::Gpu(g) => NnBuf::Gpu(g.upload(data, label)),
            NnInner::Cpu => NnBuf::Cpu(CpuBuf::from_f32(data)),
        }
    }

    pub fn upload_words(&self, words: &[u32], label: &str) -> NnBuf {
        match &self.inner {
            NnInner::Gpu(g) => NnBuf::Gpu(g.upload_words(words, label)),
            NnInner::Cpu => NnBuf::Cpu(CpuBuf::from_u32(words)),
        }
    }

    pub fn download(&self, buf: &NnBuf, len: usize) -> Result<Vec<f32>> {
        match (&self.inner, buf) {
            (NnInner::Gpu(g), NnBuf::Gpu(b)) => g.download(b, len),
            (NnInner::Cpu, NnBuf::Cpu(b)) => Ok(b.download_f32(len)),
            _ => bail!("Nn/NnBuf backend mismatch in download"),
        }
    }

    /// Finish `batch` and record the readback copy on the same command encoder,
    /// saving one command buffer submission per token.
    pub fn download_with_batch(
        &self,
        batch: &mut Batch<'_>,
        buf: &NnBuf,
        len: usize,
    ) -> Result<Vec<f32>> {
        match (&self.inner, buf) {
            (NnInner::Gpu(g), NnBuf::Gpu(b)) => g.download_with_batch(batch, b, len),
            (NnInner::Cpu, NnBuf::Cpu(b)) => {
                batch.finish();
                Ok(b.download_f32(len))
            }
            _ => bail!("Nn/NnBuf backend mismatch in download_with_batch"),
        }
    }

    pub fn begin_bg_cache(&self) -> BgCacheGuard<'_> {
        match &self.inner {
            NnInner::Gpu(g) => g.begin_bg_cache(),
            NnInner::Cpu => BgCacheGuard { cache: None },
        }
    }

    // ------------------------------------------------------------ weight prep

    /// Linear weight from a PyTorch `[n, k]` (or `[k, n]` when `already_kn`)
    /// view, packed as f16 `[k, npad]` on GPU or `[n, k]` on CPU (npad = n rounded up to a multiple of 4).
    pub fn lin16(&self, w: &View, b: Option<&View>, already_kn: bool) -> Result<Lin16> {
        let (rows, cols) = if w.shape.len() == 2 {
            (w.shape[0], w.shape[1])
        } else {
            bail!("lin16: weight shape {:?}", w.shape);
        };
        let (n, k_in) = if already_kn { (cols, rows) } else { (rows, cols) };
        let k = (k_in + 3) / 4 * 4;
        let npad = (n + 3) / 4 * 4;
        let n4 = npad / 4;
        let src = w.data;
        let mut bias = vec![0.0f32; npad];
        if let Some(bv) = b {
            if bv.data.len() != n {
                bail!("lin16: bias len {} != {n}", bv.data.len());
            }
            bias[..n].copy_from_slice(bv.data);
        }
        let store = match &self.inner {
            NnInner::Gpu(g) => {
                let mut words = vec![0u32; k * n4 * 2];
                words
                    .par_chunks_mut(n4 * 2)
                    .enumerate()
                    .for_each(|(kk, row_out)| {
                        if kk >= k_in {
                            return;
                        }
                        for g in 0..n4 {
                            let mut vals = [0.0f32; 4];
                            for j in 0..4 {
                                let nn = g * 4 + j;
                                if nn < n {
                                    vals[j] = if already_kn {
                                        src[kk * n + nn]
                                    } else {
                                        src[nn * k_in + kk]
                                    };
                                }
                            }
                            let p = pack4(vals[0], vals[1], vals[2], vals[3]);
                            row_out[g * 2] = p[0];
                            row_out[g * 2 + 1] = p[1];
                        }
                    });
                let wbuf = g.upload_words(&words, "lin16.w");
                let bbuf = g.upload(&bias, "lin16.b");
                Lin16Store::Gpu { w: wbuf, b: bbuf }
            }
            NnInner::Cpu => {
                let n_strips = n.div_ceil(8);
                let mut w_f16 = vec![0u16; n_strips * k * 8];
                w_f16
                    .par_chunks_mut(k * 8)
                    .enumerate()
                    .for_each(|(cs, strip)| {
                        let c0 = cs * 8;
                        let valid = (n - c0).min(8);
                        if already_kn {
                            for kk in 0..k_in {
                                let dst = &mut strip[kk * 8..kk * 8 + valid];
                                let src_row = &src[kk * n + c0..kk * n + c0 + valid];
                                for j in 0..valid {
                                    dst[j] = f32_to_f16(src_row[j]);
                                }
                            }
                        } else {
                            for j in 0..valid {
                                let src_row = &src[(c0 + j) * k_in..(c0 + j + 1) * k_in];
                                for kk in 0..k_in {
                                    strip[kk * 8 + j] = f32_to_f16(src_row[kk]);
                                }
                            }
                        }
                    });
                Lin16Store::CpuPacked8 { w_f16, b_f32: bias }
            }
        };
        Ok(Lin16 { store, k, n, npad, n4 })
    }

    /// Row-major packed f16 linear weight (`[n, k]` with `k % 8 == 0`).
    /// Gives contiguous 128-bit `vec4<u32>` reads along `k` during GPU decode.
    pub fn lin16_rm(&self, w: &View, b: Option<&View>, already_kn: bool) -> Result<Lin16Rm> {
        let (rows, cols) = if w.shape.len() == 2 {
            (w.shape[0], w.shape[1])
        } else {
            bail!("lin16_rm: weight shape {:?}", w.shape);
        };
        let (n, k) = if already_kn { (cols, rows) } else { (rows, cols) };
        if k % 8 != 0 {
            bail!("lin16_rm: k={k} must be a multiple of 8");
        }
        let npad = (n + 3) / 4 * 4;
        let src = w.data;
        let mut bias = vec![0.0f32; npad];
        if let Some(bv) = b {
            if bv.data.len() != n {
                bail!("lin16_rm: bias len {} != {n}", bv.data.len());
            }
            bias[..n].copy_from_slice(bv.data);
        }
        let store = match &self.inner {
            NnInner::Gpu(g) => {
                let k2 = k / 2;
                let mut words = vec![0u32; npad * k2];
                words
                    .par_chunks_mut(k2)
                    .enumerate()
                    .for_each(|(nn, row_out)| {
                        if nn >= n {
                            return;
                        }
                        for p in 0..k2 {
                            let kk0 = p * 2;
                            let (a, c) = if already_kn {
                                (src[kk0 * n + nn], src[(kk0 + 1) * n + nn])
                            } else {
                                (src[nn * k + kk0], src[nn * k + kk0 + 1])
                            };
                            row_out[p] = pack_pair(a, c);
                        }
                    });
                let wbuf = g.upload_words(&words, "lin16_rm.w");
                let bbuf = g.upload(&bias, "lin16_rm.b");
                Lin16Store::Gpu { w: wbuf, b: bbuf }
            }
            NnInner::Cpu => {
                let mut w_f16 = vec![0u16; n * k];
                w_f16
                    .par_chunks_mut(k)
                    .enumerate()
                    .for_each(|(nn, row_out)| {
                        for kk in 0..k {
                            let v = if already_kn {
                                src[kk * n + nn]
                            } else {
                                src[nn * k + kk]
                            };
                            row_out[kk] = f32_to_f16(v);
                        }
                    });
                Lin16Store::CpuRm { w_f16, b_f32: bias }
            }
        };
        Ok(Lin16Rm { store, k, n, npad })
    }

    /// Linear weight directly from raw little-endian BF16 `[n, k]` bytes,
    /// packed as f16 without allocating an intermediate f32 copy.
    pub fn lin16_bf16(&self, raw: &[u8], n: usize, k_in: usize) -> Result<Lin16> {
        if raw.len() != n * k_in * 2 {
            bail!("lin16_bf16: byte len {} != {n}*{k_in}*2", raw.len());
        }
        let k = (k_in + 3) / 4 * 4;
        let npad = (n + 3) / 4 * 4;
        let n4 = npad / 4;
        let read_bf16 = |idx: usize| -> f32 {
            let off = idx * 2;
            let bits = u16::from_le_bytes([raw[off], raw[off + 1]]);
            f32::from_bits((bits as u32) << 16)
        };
        let store = match &self.inner {
            NnInner::Gpu(g) => {
                let mut words = vec![0u32; k * n4 * 2];
                words
                    .par_chunks_mut(n4 * 2)
                    .enumerate()
                    .for_each(|(kk, row_out)| {
                        if kk >= k_in {
                            return;
                        }
                        for g in 0..n4 {
                            let mut vals = [0.0f32; 4];
                            for j in 0..4 {
                                let nn = g * 4 + j;
                                if nn < n {
                                    vals[j] = read_bf16(nn * k_in + kk);
                                }
                            }
                            let p = pack4(vals[0], vals[1], vals[2], vals[3]);
                            row_out[g * 2] = p[0];
                            row_out[g * 2 + 1] = p[1];
                        }
                    });
                let wbuf = g.upload_words(&words, "lin16_bf16.w");
                let bbuf = g.upload(&vec![0.0f32; npad], "lin16_bf16.b");
                Lin16Store::Gpu { w: wbuf, b: bbuf }
            }
            NnInner::Cpu => {
                let n_strips = n.div_ceil(8);
                let mut w_f16 = vec![0u16; n_strips * k * 8];
                w_f16
                    .par_chunks_mut(k * 8)
                    .enumerate()
                    .for_each(|(cs, strip)| {
                        let c0 = cs * 8;
                        let valid = (n - c0).min(8);
                        for j in 0..valid {
                            let base = (c0 + j) * k_in;
                            for kk in 0..k_in {
                                strip[kk * 8 + j] = f32_to_f16(read_bf16(base + kk));
                            }
                        }
                    });
                Lin16Store::CpuPacked8 {
                    w_f16,
                    b_f32: vec![0.0f32; npad],
                }
            }
        };
        Ok(Lin16 { store, k, n, npad, n4 })
    }

    /// Conv1d weight from `[cout, cin, ks]` (or already-folded `[cout, cin*ks]`),
    /// packed as f16 `[ks, cin, cout_pad]` on GPU or `[cout, ks * cin]` on CPU.
    pub fn conv16(&self, w: &[f32], b: Option<&[f32]>, cout: usize, cin: usize, ks: usize) -> Result<Conv16> {
        if w.len() != cout * cin * ks {
            bail!("conv16: weight len {} != {cout}*{cin}*{ks}", w.len());
        }
        let npad = (cout + 3) / 4 * 4;
        let n4 = npad / 4;
        let mut bias = vec![0.0f32; npad];
        if let Some(bv) = b {
            if bv.len() != cout {
                bail!("conv16: bias len {} != {cout}", bv.len());
            }
            bias[..cout].copy_from_slice(bv);
        }
        let store = match &self.inner {
            NnInner::Gpu(g) => {
                let mut words = vec![0u32; ks * cin * n4 * 2];
                words
                    .par_chunks_mut(n4 * 2)
                    .enumerate()
                    .for_each(|(tc, row_out)| {
                        let tap = tc / cin;
                        let ci = tc % cin;
                        for g in 0..n4 {
                            let mut vals = [0.0f32; 4];
                            for j in 0..4 {
                                let o = g * 4 + j;
                                if o < cout {
                                    vals[j] = w[(o * cin + ci) * ks + tap];
                                }
                            }
                            let p = pack4(vals[0], vals[1], vals[2], vals[3]);
                            row_out[g * 2] = p[0];
                            row_out[g * 2 + 1] = p[1];
                        }
                    });
                let wbuf = g.upload_words(&words, "conv16.w");
                let bbuf = g.upload(&bias, "conv16.b");
                Lin16Store::Gpu { w: wbuf, b: bbuf }
            }
            NnInner::Cpu => {
                let k_col = ks * cin;
                let n_strips = cout.div_ceil(8);
                let mut w_f16 = vec![0u16; n_strips * k_col * 8];
                w_f16
                    .par_chunks_mut(k_col * 8)
                    .enumerate()
                    .for_each(|(cs, strip)| {
                        let c0 = cs * 8;
                        let valid = (cout - c0).min(8);
                        for j in 0..valid {
                            let o = c0 + j;
                            for tap in 0..ks {
                                for ci in 0..cin {
                                    strip[(tap * cin + ci) * 8 + j] =
                                        f32_to_f16(w[(o * cin + ci) * ks + tap]);
                                }
                            }
                        }
                    });
                Lin16Store::CpuPacked8 { w_f16, b_f32: bias }
            }
        };
        Ok(Conv16 { store, cin, cout, cout_pad: npad, n4, ks })
    }

    // ---------------------------------------------------------------- ops

    /// Fused dense linear + SwiGLU epilogue: `y = silu(gate) * (x @ w + b)`.
    /// Falls back cleanly to separate linear + swiglu for small `m` / narrow `n` on GPU.
    pub fn linear_silu_mul(&self, batch: &mut Batch<'_>, x: &NnBuf, m: usize, l: &Lin16, gate: &NnBuf, y: &NnBuf) {
        match &self.inner {
            NnInner::Gpu(g) => {
                if m >= 32 && l.n >= 128 {
                    let (lw, lb) = l.store.gpu();
                    g.dispatch_u(
                        batch,
                        &g.p_gemm_dense_silu_mul,
                        &g.lay_lin_gate,
                        &[m as u32, l.npad as u32, l.k as u32, 1, 1, 0],
                        &[x.gpu(), lw, lb, y.gpu(), gate.gpu()],
                        ((l.npad as u32).div_ceil(128), (m as u32).div_ceil(64), 1),
                    );
                } else {
                    self.linear(batch, x, m, l, y, false);
                    self.swiglu(batch, y, gate, m * l.npad);
                }
            }
            NnInner::Cpu => {
                let (w_f16, b_f32) = l.store.cpu_packed8();
                nn_cpu::linear_f16_packed8_buf(x.cpu(), m, w_f16, b_f32, l.n, l.k, l.npad, y.cpu(), false, false, Some(gate.cpu()));
            }
        }
    }

    /// Pack a K-column slice `[k0..k0+ck]` of a PyTorch `[n, k_total]` weight as `Lin16`.
    pub fn lin16_k_slice(
        &self,
        src: &[f32],
        n: usize,
        k_total: usize,
        k0: usize,
        ck: usize,
        b: Option<&View>,
    ) -> Result<Lin16> {
        if src.len() != n * k_total || k0 + ck > k_total {
            bail!("lin16_k_slice: invalid shape/slice n={n} k_total={k_total} k0={k0} ck={ck}");
        }
        let k = ck.div_ceil(4) * 4;
        let npad = n.div_ceil(4) * 4;
        let n4 = npad / 4;
        let mut bias = vec![0.0f32; npad];
        if let Some(bv) = b {
            if bv.data.len() != n {
                bail!("lin16_k_slice: bias len {} != {n}", bv.data.len());
            }
            bias[..n].copy_from_slice(bv.data);
        }
        let store = match &self.inner {
            NnInner::Gpu(g) => {
                let mut words = vec![0u32; k * n4 * 2];
                words
                    .par_chunks_mut(n4 * 2)
                    .enumerate()
                    .for_each(|(kk, row_out)| {
                        if kk >= ck {
                            return;
                        }
                        for g in 0..n4 {
                            let mut vals = [0.0f32; 4];
                            for (j, slot) in vals.iter_mut().enumerate() {
                                let nn = g * 4 + j;
                                if nn < n {
                                    *slot = src[nn * k_total + k0 + kk];
                                }
                            }
                            let p = pack4(vals[0], vals[1], vals[2], vals[3]);
                            row_out[g * 2] = p[0];
                            row_out[g * 2 + 1] = p[1];
                        }
                    });
                let wbuf = g.upload_words(&words, "lin16.w_shard");
                let bbuf = g.upload(&bias, "lin16.b_shard");
                Lin16Store::Gpu { w: wbuf, b: bbuf }
            }
            NnInner::Cpu => {
                let n_strips = n.div_ceil(8);
                let mut w_f16 = vec![0u16; n_strips * k * 8];
                w_f16
                    .par_chunks_mut(k * 8)
                    .enumerate()
                    .for_each(|(cs, strip)| {
                        let c0 = cs * 8;
                        let valid = (n - c0).min(8);
                        for j in 0..valid {
                            let base = (c0 + j) * k_total + k0;
                            for kk in 0..ck {
                                strip[kk * 8 + j] = f32_to_f16(src[base + kk]);
                            }
                        }
                    });
                Lin16Store::CpuPacked8 { w_f16, b_f32: bias }
            }
        };
        Ok(Lin16 { store, k, n, npad, n4 })
    }

    /// K-sharded `Lin16` so large-K weights (e.g. `embed.out.0`, ~255.5 MiB) fit
    /// inside adapters with 128-256 MiB `max_storage_buffer_binding_size`.
    pub fn sharded_lin16_k(&self, w: &View, b: Option<&View>) -> Result<ShardedLin16K> {
        self.sharded_lin16_k_with_limit(w, b, self.max_storage_binding_size())
    }

    pub fn sharded_lin16_k_with_limit(&self, w: &View, b: Option<&View>, max_bind: u64) -> Result<ShardedLin16K> {
        if w.shape.len() != 2 {
            bail!("sharded_lin16_k: expected 2D weight, got {:?}", w.shape);
        }
        let (n, k_total) = (w.shape[0], w.shape[1]);
        if n == 0 || k_total == 0 {
            bail!("sharded_lin16_k: empty dimension n={n} k={k_total}");
        }
        let expected = n
            .checked_mul(k_total)
            .ok_or_else(|| anyhow::anyhow!("sharded_lin16_k: size overflow n={n} k={k_total}"))?;
        if w.data.len() != expected {
            bail!("sharded_lin16_k: data len {} != {expected}", w.data.len());
        }
        let npad = n.div_ceil(4) * 4;
        let row_bytes = (npad as u64)
            .checked_mul(2)
            .ok_or_else(|| anyhow::anyhow!("sharded_lin16_k: row_bytes overflow npad={npad}"))?;
        let max_k = ((max_bind / row_bytes) & !3) as usize;
        if max_k < 4 {
            bail!(
                "sharded_lin16_k: npad={npad} requires at least {} B for 4 K-rows, exceeds limit {max_bind} B",
                row_bytes.saturating_mul(4)
            );
        }
        let k_padded = k_total.div_ceil(4) * 4;
        if (k_padded as u64).saturating_mul(row_bytes) <= max_bind {
            let lin = self.lin16(w, b, false)?;
            return Ok(ShardedLin16K {
                k_total,
                n,
                npad,
                shards: vec![(0, k_total, lin)],
            });
        }
        let mut shards = Vec::new();
        let mut k0 = 0usize;
        while k0 < k_total {
            let ck = (k_total - k0).min(max_k);
            let lin = self.lin16_k_slice(w.data, n, k_total, k0, ck, if k0 == 0 { b } else { None })?;
            shards.push((k0, ck, lin));
            k0 += ck;
        }
        Ok(ShardedLin16K { k_total, n, npad, shards })
    }

    /// Dispatch a K-sharded `Lin16` (zero overhead when single-shard and K is 4-aligned).
    pub fn linear_k_sharded(
        &self,
        batch: &mut Batch<'_>,
        x: &NnBuf,
        m: usize,
        l: &ShardedLin16K,
        y: &NnBuf,
        residual: bool,
    ) {
        if self.is_cpu() {
            let shards: Vec<_> = l
                .shards
                .iter()
                .map(|(k0, ck, lin)| {
                    let (w, b) = lin.store.cpu_packed8();
                    (*k0, *ck, w, b, lin.k, lin.n, lin.npad)
                })
                .collect();
            nn_cpu::linear_k_sharded_buf(x.cpu(), m, l.k_total, &shards, y.cpu(), residual);
            return;
        }
        if l.shards.len() == 1 && l.shards[0].2.k == l.k_total {
            self.linear(batch, x, m, &l.shards[0].2, y, residual);
            return;
        }
        for (si, (k0, ck, lin)) in l.shards.iter().enumerate() {
            // Newly allocated wgpu buffers are zero-initialized, so tail padding stays 0.
            let tmp_x = self.alloc(m * lin.k, "lin16k.x");
            for r in 0..m {
                self.copy(batch, x, r * l.k_total + k0, &tmp_x, r * lin.k, *ck);
            }
            self.linear(batch, &tmp_x, m, lin, y, residual || si > 0);
        }
    }

    /// Row-major packed f16 linear weight directly from raw little-endian BF16 `[n, k]`.
    pub fn lin16_rm_bf16(&self, raw: &[u8], n: usize, k: usize) -> Result<Lin16Rm> {
        if k % 8 != 0 {
            bail!("lin16_rm_bf16: k={k} must be a multiple of 8");
        }
        if raw.len() != n * k * 2 {
            bail!("lin16_rm_bf16: byte len {} != {n}*{k}*2", raw.len());
        }
        let npad = n.div_ceil(4) * 4;
        let read_bf16 = |idx: usize| -> f32 {
            let off = idx * 2;
            let bits = u16::from_le_bytes([raw[off], raw[off + 1]]);
            f32::from_bits((bits as u32) << 16)
        };
        let store = match &self.inner {
            NnInner::Gpu(g) => {
                let k2 = k / 2;
                let mut words = vec![0u32; npad * k2];
                words
                    .par_chunks_mut(k2)
                    .enumerate()
                    .for_each(|(nn, row_out)| {
                        if nn >= n {
                            return;
                        }
                        for (p, dst) in row_out.iter_mut().enumerate() {
                            let kk0 = p * 2;
                            *dst = pack_pair(read_bf16(nn * k + kk0), read_bf16(nn * k + kk0 + 1));
                        }
                    });
                let wbuf = g.upload_words(&words, "lin16_rm_bf16.w");
                let bbuf = g.upload(&vec![0.0f32; npad], "lin16_rm_bf16.b");
                Lin16Store::Gpu { w: wbuf, b: bbuf }
            }
            NnInner::Cpu => {
                let mut w_f16 = vec![0u16; n * k];
                w_f16
                    .par_chunks_mut(k)
                    .enumerate()
                    .for_each(|(nn, row_out)| {
                        for (kk, dst) in row_out.iter_mut().enumerate() {
                            *dst = f32_to_f16(read_bf16(nn * k + kk));
                        }
                    });
                Lin16Store::CpuRm {
                    w_f16,
                    b_f32: vec![0.0f32; npad],
                }
            }
        };
        Ok(Lin16Rm { store, k, n, npad })
    }

    /// N-sharded `Lin16Rm` so large-vocab heads (e.g. Qwen `lm_head`, ~296.75 MiB)
    /// fit inside adapters with 128-256 MiB `max_storage_buffer_binding_size`.
    pub fn sharded_lin16_rm_bf16(&self, raw: &[u8], n: usize, k: usize) -> Result<ShardedLin16Rm> {
        self.sharded_lin16_rm_bf16_with_limit(raw, n, k, self.max_storage_binding_size())
    }

    pub fn sharded_lin16_rm_bf16_with_limit(&self, raw: &[u8], n: usize, k: usize, max_bind: u64) -> Result<ShardedLin16Rm> {
        if n == 0 || k == 0 {
            bail!("sharded_lin16_rm_bf16: empty dimension n={n} k={k}");
        }
        if k % 8 != 0 {
            bail!("sharded_lin16_rm_bf16: k={k} must be a multiple of 8");
        }
        let expected = n
            .checked_mul(k)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| anyhow::anyhow!("sharded_lin16_rm_bf16: size overflow n={n} k={k}"))?;
        if raw.len() != expected {
            bail!("sharded_lin16_rm_bf16: byte len {} != {expected}", raw.len());
        }
        let row_bytes = (k as u64)
            .checked_mul(2)
            .ok_or_else(|| anyhow::anyhow!("sharded_lin16_rm_bf16: row_bytes overflow k={k}"))?;
        let max_n = ((max_bind / row_bytes) & !3) as usize;
        if max_n < 4 {
            bail!(
                "sharded_lin16_rm_bf16: k={k} requires at least {} B for 4 padded rows, exceeds limit {max_bind} B",
                row_bytes.saturating_mul(4)
            );
        }
        let mut shards = Vec::new();
        let mut n0 = 0usize;
        while n0 < n {
            let cn = (n - n0).min(max_n);
            let slice = &raw[n0 * k * 2..(n0 + cn) * k * 2];
            shards.push(self.lin16_rm_bf16(slice, cn, k)?);
            n0 += cn;
        }
        Ok(ShardedLin16Rm { n, k, shards })
    }

    /// N-sharded `Lin16Rm` from f32 `[n, k]` view (no bias).
    pub fn sharded_lin16_rm(&self, w: &View) -> Result<ShardedLin16Rm> {
        self.sharded_lin16_rm_with_limit(w, self.max_storage_binding_size())
    }

    pub fn sharded_lin16_rm_with_limit(&self, w: &View, max_bind: u64) -> Result<ShardedLin16Rm> {
        if w.shape.len() != 2 {
            bail!("sharded_lin16_rm: expected 2D weight, got {:?}", w.shape);
        }
        let (n, k) = (w.shape[0], w.shape[1]);
        if n == 0 || k == 0 {
            bail!("sharded_lin16_rm: empty dimension n={n} k={k}");
        }
        if k % 8 != 0 {
            bail!("sharded_lin16_rm: k={k} must be a multiple of 8");
        }
        let expected = n
            .checked_mul(k)
            .ok_or_else(|| anyhow::anyhow!("sharded_lin16_rm: size overflow n={n} k={k}"))?;
        if w.data.len() != expected {
            bail!("sharded_lin16_rm: data len {} != {expected}", w.data.len());
        }
        let row_bytes = (k as u64)
            .checked_mul(2)
            .ok_or_else(|| anyhow::anyhow!("sharded_lin16_rm: row_bytes overflow k={k}"))?;
        let max_n = ((max_bind / row_bytes) & !3) as usize;
        if max_n < 4 {
            bail!(
                "sharded_lin16_rm: k={k} requires at least {} B for 4 padded rows, exceeds limit {max_bind} B",
                row_bytes.saturating_mul(4)
            );
        }
        let mut shards = Vec::new();
        let mut n0 = 0usize;
        while n0 < n {
            let cn = (n - n0).min(max_n);
            let view = View {
                shape: vec![cn, k],
                data: &w.data[n0 * k..(n0 + cn) * k],
            };
            shards.push(self.lin16_rm(&view, None, false)?);
            n0 += cn;
        }
        Ok(ShardedLin16Rm { n, k, shards })
    }

    /// Dense linear using row-major packed f16 weights (`Lin16Rm`).
    pub fn linear_rm(&self, batch: &mut Batch<'_>, x: &NnBuf, m: usize, l: &Lin16Rm, y: &NnBuf, residual: bool) {
        match &self.inner {
            NnInner::Gpu(g) => {
                let (lw, lb) = l.store.gpu();
                if m == 1 {
                    let pipe = if residual { &g.p_gemv_rm_add } else { &g.p_gemv_rm };
                    g.dispatch_u(
                        batch,
                        pipe,
                        &g.lay_lin,
                        &[l.n as u32, l.k as u32, (l.npad / 2) as u32, 0],
                        &[x.gpu(), lw, lb, y.gpu()],
                        ((l.n as u32).div_ceil(4), 1, 1),
                    );
                } else if (2..=4).contains(&m) {
                    let pipe = if m == 3 {
                        if residual { &g.p_gemv_m3_rm_add } else { &g.p_gemv_m3_rm }
                    } else if residual {
                        &g.p_gemv_m4_rm_add
                    } else {
                        &g.p_gemv_m4_rm
                    };
                    let cols = if m == 3 { g.m3_cols } else { 4 };
                    g.dispatch_u(
                        batch,
                        pipe,
                        &g.lay_lin,
                        &[l.n as u32, l.k as u32, (l.npad / 2) as u32, m as u32],
                        &[x.gpu(), lw, lb, y.gpu()],
                        ((l.n as u32).div_ceil(cols), 1, 1),
                    );
                } else {
                    let pipe = if residual { &g.p_gemm_rm_add } else { &g.p_gemm_rm };
                    g.dispatch_u(
                        batch,
                        pipe,
                        &g.lay_lin,
                        &[m as u32, l.n as u32, l.k as u32, (l.npad / 2) as u32, 0, 0],
                        &[x.gpu(), lw, lb, y.gpu()],
                        ((l.n as u32).div_ceil(64), (m as u32).div_ceil(64), 1),
                    );
                }
            }
            NnInner::Cpu => {
                let (w_f16, b_f32) = l.store.cpu_rm();
                nn_cpu::linear_f16_rm_buf(x.cpu(), m, w_f16, b_f32, l.n, l.k, l.npad, y.cpu(), residual, false, None);
            }
        }
    }

    /// Fused `linear_rm` + `gelu_new` epilogue for `1 <= m <= 4` (falls back for `m > 4`).
    pub fn linear_rm_gelu(&self, batch: &mut Batch<'_>, x: &NnBuf, m: usize, l: &Lin16Rm, y: &NnBuf) {
        match &self.inner {
            NnInner::Gpu(g) => {
                let (lw, lb) = l.store.gpu();
                if m == 1 {
                    g.dispatch_u(
                        batch,
                        &g.p_gemv_rm_gelu,
                        &g.lay_lin,
                        &[l.n as u32, l.k as u32, (l.npad / 2) as u32, 0],
                        &[x.gpu(), lw, lb, y.gpu()],
                        ((l.n as u32).div_ceil(4), 1, 1),
                    );
                } else if (2..=4).contains(&m) {
                    let pipe = if m == 3 { &g.p_gemv_m3_rm_gelu } else { &g.p_gemv_m4_rm_gelu };
                    let cols = if m == 3 { g.m3_cols } else { 4 };
                    g.dispatch_u(
                        batch,
                        pipe,
                        &g.lay_lin,
                        &[l.n as u32, l.k as u32, (l.npad / 2) as u32, m as u32],
                        &[x.gpu(), lw, lb, y.gpu()],
                        ((l.n as u32).div_ceil(cols), 1, 1),
                    );
                } else {
                    let tmp = self.alloc(m * l.npad, "rm.gelu_tmp");
                    self.linear_rm(batch, x, m, l, &tmp, false);
                    self.gelu_new(batch, &tmp, m * l.npad, y);
                }
            }
            NnInner::Cpu => {
                let (w_f16, b_f32) = l.store.cpu_rm();
                nn_cpu::linear_f16_rm_buf(x.cpu(), m, w_f16, b_f32, l.n, l.k, l.npad, y.cpu(), false, true, None);
            }
        }
    }

    /// Whether in-place `linear(..., residual=true)` stays on the same fast
    /// dense GEMM family (avoids falling back from `small_v2` to `64x128` when
    /// `256 <= m < 1200` on non-f16 paths).
    pub fn prefers_inplace_dense_residual(&self, m: usize) -> bool {
        match &self.inner {
            NnInner::Gpu(g) => g.p_gemm_dense_small.is_none() || !(256..1200).contains(&m),
            NnInner::Cpu => true,
        }
    }

    /// Dense linear: y[m, npad] = x[m, k] @ w + b. `x` is `[m, k]` row-major.
    pub fn linear(&self, batch: &mut Batch<'_>, x: &NnBuf, m: usize, l: &Lin16, y: &NnBuf, residual: bool) {
        match &self.inner {
            NnInner::Gpu(g) => {
                let (lw, lb) = l.store.gpu();
                if m == 1 && !residual {
                    let (pipe, cols) = if l.n <= 2048 { (&g.p_gemv_fast, 16u32) } else { (&g.p_gemv, 128u32) };
                    g.dispatch_u(
                        batch,
                        pipe,
                        &g.lay_lin,
                        &[l.n as u32, l.k as u32, (l.npad / 2) as u32, 0],
                        &[x.gpu(), lw, lb, y.gpu()],
                        ((l.n as u32).div_ceil(cols), 1, 1),
                    );
                } else if (2..=8).contains(&m) && !residual {
                    let (pipe, cols) = if m <= 4 { (&g.p_gemv_m4_fast, 16u32) } else { (&g.p_gemv_m, 64u32) };
                    g.dispatch_u(
                        batch,
                        pipe,
                        &g.lay_lin,
                        &[l.n as u32, l.k as u32, (l.npad / 2) as u32, m as u32],
                        &[x.gpu(), lw, lb, y.gpu()],
                        ((l.n as u32).div_ceil(cols), 1, 1),
                    );
                } else if m >= 32 && l.n >= 128 {
                    let (pipe, tile_m) = if m >= 1200 {
                        let p = if residual {
                            g.p_gemm_dense_v2_add.as_ref()
                        } else {
                            g.p_gemm_dense_v2.as_ref()
                        };
                        match p {
                            Some(p) => (p, 128u32),
                            None => (if residual { &g.p_gemm_dense_add } else { &g.p_gemm_dense }, 64u32),
                        }
                    } else if !residual && m >= 256 {
                        match g.p_gemm_dense_small.as_ref() {
                            Some(p) => (p, 64u32),
                            None => (&g.p_gemm_dense, 64u32),
                        }
                    } else {
                        (if residual { &g.p_gemm_dense_add } else { &g.p_gemm_dense }, 64u32)
                    };
                    g.dispatch_u(
                        batch,
                        pipe,
                        &g.lay_lin,
                        &[m as u32, l.npad as u32, l.k as u32, 1, 1, 0],
                        &[x.gpu(), lw, lb, y.gpu()],
                        ((l.npad as u32).div_ceil(128), (m as u32).div_ceil(tile_m), 1),
                    );
                } else {
                    let pipe = if residual { &g.p_gemm_add } else { &g.p_gemm };
                    g.dispatch_u(
                        batch,
                        pipe,
                        &g.lay_lin,
                        &[m as u32, l.npad as u32, l.k as u32, 1, 0, 0xffffffff],
                        &[x.gpu(), lw, lb, y.gpu()],
                        ((l.n4 as u32).div_ceil(16), (m as u32).div_ceil(64), 1),
                    );
                }
            }
            NnInner::Cpu => {
                let (w_f16, b_f32) = l.store.cpu_packed8();
                nn_cpu::linear_f16_packed8_buf(x.cpu(), m, w_f16, b_f32, l.n, l.k, l.npad, y.cpu(), residual, false, None);
            }
        }
    }

    /// Conv1d: x [t, cin] -> y [t, cout_pad], symmetric zero padding.
    pub fn conv1d(&self, batch: &mut Batch<'_>, x: &NnBuf, t: usize, c: &Conv16, y: &NnBuf, residual: bool) {
        self.conv1d_pad(batch, x, t, c, y, residual, 0xffffffff);
    }

    /// Conv1d with an explicit padding override (`0xffffffff` = symmetric auto).
    pub fn conv1d_pad(&self, batch: &mut Batch<'_>, x: &NnBuf, t: usize, c: &Conv16, y: &NnBuf, residual: bool, pad: u32) {
        self.conv1d_pad_batched(batch, x, t, 1, c, y, residual, pad);
    }

    /// Batched Conv1d over `[batch_size, t, cin]` reading weights once across the batch.
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_pad_batched(&self, batch: &mut Batch<'_>, x: &NnBuf, t: usize, batch_size: usize, c: &Conv16, y: &NnBuf, residual: bool, pad: u32) {
        match &self.inner {
            NnInner::Gpu(g) => {
                let (cw, cb) = c.store.gpu();
                if c.ks == 1 && batch_size * t >= 32 && c.cout_pad >= 128 {
                    let rows = batch_size * t;
                    let (pipe, tile_m) = if rows >= 1200 {
                        let p = if residual {
                            g.p_gemm_dense_v2_add.as_ref()
                        } else {
                            g.p_gemm_dense_v2.as_ref()
                        };
                        match p {
                            Some(p) => (p, 128u32),
                            None => (if residual { &g.p_gemm_dense_add } else { &g.p_gemm_dense }, 64u32),
                        }
                    } else if !residual && rows >= 256 {
                        match g.p_gemm_dense_small.as_ref() {
                            Some(p) => (p, 64u32),
                            None => (&g.p_gemm_dense, 64u32),
                        }
                    } else {
                        (if residual { &g.p_gemm_dense_add } else { &g.p_gemm_dense }, 64u32)
                    };
                    g.dispatch_u(
                        batch,
                        pipe,
                        &g.lay_lin,
                        &[rows as u32, c.cout_pad as u32, c.cin as u32, 1, 1, 0],
                        &[x.gpu(), cw, cb, y.gpu()],
                        ((c.cout_pad as u32).div_ceil(128), (rows as u32).div_ceil(tile_m), 1),
                    );
                    return;
                }
                let pipe = if residual { &g.p_conv_add } else { &g.p_conv };
                g.dispatch_u(
                    batch,
                    pipe,
                    &g.lay_lin,
                    &[t as u32, c.cout_pad as u32, c.cin as u32, c.ks as u32, 1, pad],
                    &[x.gpu(), cw, cb, y.gpu()],
                    ((c.n4 as u32).div_ceil(16), (t as u32).div_ceil(64), batch_size as u32),
                );
            }
            NnInner::Cpu => {
                let (w_f16, b_f32) = c.store.cpu_packed8();
                nn_cpu::conv1d_buf(x.cpu(), t, batch_size, c.cin, c.cout, c.cout_pad, c.ks, w_f16, b_f32, y.cpu(), residual, pad, false);
            }
        }
    }

    /// Dedicated WaveNet K=5, dilation=1, reflect-padded batched Conv1d directly
    /// over unpadded `[batch_size, t, cin]` inputs (independent reflection per batch).
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_k5_reflect(&self, batch: &mut Batch<'_>, x: &NnBuf, t: usize, batch_size: usize, c: &Conv16, y: &NnBuf, residual: bool) {
        debug_assert_eq!(c.ks, 5, "conv1d_k5_reflect requires ks == 5");
        match &self.inner {
            NnInner::Gpu(g) => {
                let (cw, cb) = c.store.gpu();
                let pipe = if residual { &g.p_conv_k5_reflect_add } else { &g.p_conv_k5_reflect };
                g.dispatch_u(
                    batch,
                    pipe,
                    &g.lay_lin,
                    &[t as u32, c.cout_pad as u32, c.cin as u32, 5, 1, 2],
                    &[x.gpu(), cw, cb, y.gpu()],
                    ((c.cout_pad as u32).div_ceil(128), (t as u32).div_ceil(64), batch_size as u32),
                );
            }
            NnInner::Cpu => {
                let (w_f16, b_f32) = c.store.cpu_packed8();
                nn_cpu::conv1d_buf(x.cpu(), t, batch_size, c.cin, c.cout, c.cout_pad, 5, w_f16, b_f32, y.cpu(), residual, 2, true);
            }
        }
    }

    /// Convert DiT final adaLN `[shift(dim), scale(dim)]` to `affine_col` wb on GPU.
    pub fn ada_wb(&self, batch: &mut Batch<'_>, ada: &NnBuf, dim: usize, wb: &NnBuf) {
        self.ada_wb_batch(batch, ada, 1, dim, wb);
    }

    /// Batched variant converting `[rows, 2*dim]` final adaLN outputs to `affine_col` wb rows.
    pub fn ada_wb_batch(&self, batch: &mut Batch<'_>, ada: &NnBuf, rows: usize, dim: usize, wb: &NnBuf) {
        match &self.inner {
            NnInner::Gpu(g) => g.dispatch_u(
                batch,
                &g.p_ada_wb,
                &g.lay_elem,
                &[dim as u32, rows as u32, 0, 0],
                &[ada.gpu(), wb.gpu()],
                (((rows * dim) as u32).div_ceil(256), 1, 1),
            ),
            NnInner::Cpu => nn_cpu::ada_wb_batch(ada.cpu(), rows, dim, wb.cpu()),
        }
    }

    /// Reflect-pad `[rows, dim]` by `pad` on both sides.
    pub fn reflect_pad(&self, batch: &mut Batch<'_>, x: &NnBuf, rows: usize, pad: usize, dim: usize, y: &NnBuf) {
        let out_rows = rows + 2 * pad;
        match &self.inner {
            NnInner::Gpu(g) => g.dispatch_u(
                batch,
                &g.p_reflect_pad,
                &g.lay_elem,
                &[rows as u32, pad as u32, dim as u32, 0],
                &[x.gpu(), y.gpu()],
                (((out_rows * dim) as u32).div_ceil(256), 1, 1),
            ),
            NnInner::Cpu => nn_cpu::reflect_pad(x.cpu(), rows, pad, dim, y.cpu()),
        }
    }

    pub fn layernorm(&self, batch: &mut Batch<'_>, x: &NnBuf, rows: usize, dim: usize, w: &NnBuf, b: &NnBuf, y: &NnBuf, eps: f32) {
        match &self.inner {
            NnInner::Gpu(g) => g.dispatch_u(
                batch,
                &g.p_ln,
                &g.lay_lin,
                &[rows as u32, dim as u32, eps.to_bits(), 0],
                &[x.gpu(), w.gpu(), b.gpu(), y.gpu()],
                (rows as u32, 1, 1),
            ),
            NnInner::Cpu => nn_cpu::layernorm(x.cpu(), rows, dim, w.cpu(), b.cpu(), y.cpu(), eps),
        }
    }

    pub fn rmsnorm(&self, batch: &mut Batch<'_>, x: &NnBuf, rows: usize, dim: usize, w: &NnBuf, y: &NnBuf, eps: f32) {
        match &self.inner {
            NnInner::Gpu(g) => g.dispatch_u(
                batch,
                &g.p_rms,
                &g.lay_rms,
                &[rows as u32, dim as u32, eps.to_bits(), 0],
                &[x.gpu(), w.gpu(), y.gpu()],
                (rows as u32, 1, 1),
            ),
            NnInner::Cpu => nn_cpu::rmsnorm(x.cpu(), rows, dim, w.cpu(), y.cpu(), eps),
        }
    }

    pub fn gelu(&self, batch: &mut Batch<'_>, x: &NnBuf, len: usize, y: &NnBuf) {
        match &self.inner {
            NnInner::Gpu(g) => g.dispatch_u(batch, &g.p_gelu, &g.lay_elem, &[len as u32, 0], &[x.gpu(), y.gpu()], ((len as u32).div_ceil(256), 1, 1)),
            NnInner::Cpu => nn_cpu::gelu(x.cpu(), y.cpu(), len),
        }
    }

    pub fn silu(&self, batch: &mut Batch<'_>, x: &NnBuf, len: usize, y: &NnBuf) {
        match &self.inner {
            NnInner::Gpu(g) => g.dispatch_u(batch, &g.p_silu, &g.lay_elem, &[len as u32, 0], &[x.gpu(), y.gpu()], ((len as u32).div_ceil(256), 1, 1)),
            NnInner::Cpu => nn_cpu::silu(x.cpu(), y.cpu(), len),
        }
    }

    pub fn gelu_new(&self, batch: &mut Batch<'_>, x: &NnBuf, len: usize, y: &NnBuf) {
        match &self.inner {
            NnInner::Gpu(g) => g.dispatch_u(batch, &g.p_gelu_new, &g.lay_elem, &[len as u32, 0], &[x.gpu(), y.gpu()], ((len as u32).div_ceil(256), 1, 1)),
            NnInner::Cpu => nn_cpu::gelu_new(x.cpu(), y.cpu(), len),
        }
    }

    pub fn relu(&self, batch: &mut Batch<'_>, x: &NnBuf, len: usize, y: &NnBuf) {
        match &self.inner {
            NnInner::Gpu(g) => g.dispatch_u(batch, &g.p_relu, &g.lay_elem, &[len as u32, 0], &[x.gpu(), y.gpu()], ((len as u32).div_ceil(256), 1, 1)),
            NnInner::Cpu => nn_cpu::relu(x.cpu(), y.cpu(), len),
        }
    }

    pub fn split_qkv_interleaved(&self, batch: &mut Batch<'_>, x: &NnBuf, rows: usize, heads: usize, hd: usize, q: &NnBuf, k: &NnBuf, v: &NnBuf) {
        let dim = heads * hd;
        match &self.inner {
            NnInner::Gpu(g) => g.dispatch_u(batch, &g.p_split_qkv_i, &g.lay_out3, &[rows as u32, heads as u32, hd as u32, 0], &[x.gpu(), q.gpu(), k.gpu(), v.gpu()], (((rows * dim) as u32).div_ceil(256), 1, 1)),
            NnInner::Cpu => nn_cpu::split_qkv_interleaved(x.cpu(), rows, heads, hd, q.cpu(), k.cpu(), v.cpu()),
        }
    }

    pub fn mish(&self, batch: &mut Batch<'_>, x: &NnBuf, len: usize, y: &NnBuf) {
        match &self.inner {
            NnInner::Gpu(g) => g.dispatch_u(batch, &g.p_mish, &g.lay_elem, &[len as u32, 0], &[x.gpu(), y.gpu()], ((len as u32).div_ceil(256), 1, 1)),
            NnInner::Cpu => nn_cpu::mish(x.cpu(), y.cpu(), len),
        }
    }

    /// y = a + b * scale
    pub fn axpy(&self, batch: &mut Batch<'_>, a: &NnBuf, b: &NnBuf, scale: f32, len: usize, y: &NnBuf) {
        match &self.inner {
            NnInner::Gpu(g) => g.dispatch_u(batch, &g.p_axpy, &g.lay_axpy, &[len as u32, scale.to_bits(), 0], &[a.gpu(), b.gpu(), y.gpu()], g.grid_1d(len)),
            NnInner::Cpu => nn_cpu::axpy(a.cpu(), b.cpu(), scale, len, y.cpu()),
        }
    }

    pub fn scale(&self, batch: &mut Batch<'_>, x: &NnBuf, len: usize, scale: f32, bias: f32, y: &NnBuf) {
        match &self.inner {
            NnInner::Gpu(g) => g.dispatch_u(batch, &g.p_scale, &g.lay_scale, &[len as u32, scale.to_bits(), bias.to_bits(), 0], &[x.gpu(), y.gpu()], g.grid_1d(len)),
            NnInner::Cpu => nn_cpu::scale(x.cpu(), len, scale, bias, y.cpu()),
        }
    }

    pub fn copy(&self, batch: &mut Batch<'_>, x: &NnBuf, src_off: usize, dst: &NnBuf, dst_off: usize, len: usize) {
        match &self.inner {
            NnInner::Gpu(g) => g.dispatch_u(batch, &g.p_copy, &g.lay_copy, &[len as u32, src_off as u32, dst_off as u32, 0], &[x.gpu(), dst.gpu()], g.grid_1d(len)),
            NnInner::Cpu => nn_cpu::copy(x.cpu(), src_off, dst.cpu(), dst_off, len),
        }
    }

    pub fn dwconv1d(&self, batch: &mut Batch<'_>, x: &NnBuf, t: usize, c: usize, ks: usize, w: &[f32], b: &[f32], y: &NnBuf) {
        match &self.inner {
            NnInner::Gpu(g) => {
                let pad = (ks - 1) / 2;
                let wb = g.upload(w, "dw.w");
                let bb = g.upload(b, "dw.b");
                g.dispatch_u(batch, &g.p_dw, &g.lay_dw, &[t as u32, c as u32, ks as u32, pad as u32], &[x.gpu(), &wb, &bb, y.gpu()], ((c as u32).div_ceil(64), (t as u32).div_ceil(4), 1));
            }
            NnInner::Cpu => nn_cpu::dwconv1d(x.cpu(), t, c, ks, w, b, y.cpu()),
        }
    }

    /// Multi-head attention over [tq, heads*hd] / [tk, kv_heads*hd].
    pub fn attn(&self, batch: &mut Batch<'_>, q: &NnBuf, k: &NnBuf, v: &NnBuf, tq: usize, tk: usize, heads: usize, kv_heads: usize, hd: usize, causal: bool, out: &NnBuf) -> Result<()> {
        self.attn_masked(batch, q, k, v, tq, tk, heads, kv_heads, hd, causal, 0, out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_masked(&self, batch: &mut Batch<'_>, q: &NnBuf, k: &NnBuf, v: &NnBuf, tq: usize, tk: usize, heads: usize, kv_heads: usize, hd: usize, causal: bool, key_start: usize, out: &NnBuf) -> Result<()> {
        self.attn_batched(batch, q, k, v, tq, tk, 1, heads, kv_heads, hd, causal, key_start, out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_batched(&self, batch: &mut Batch<'_>, q: &NnBuf, k: &NnBuf, v: &NnBuf, tq: usize, tk: usize, batch_size: usize, heads: usize, kv_heads: usize, hd: usize, causal: bool, key_start: usize, out: &NnBuf) -> Result<()> {
        match &self.inner {
            NnInner::Gpu(g) => {
                if hd == 0 || hd > 128 {
                    bail!("attn: unsupported head_dim {hd} (must be 1..=128)");
                }
                let scale = 1.0f32 / (hd as f32).sqrt();
                let (pipe, bq) = if hd <= 64 {
                    (&g.p_attn, 8u32)
                } else {
                    (&g.p_attn_hd128, 4u32)
                };
                g.dispatch_u(
                    batch,
                    pipe,
                    &g.lay_attn,
                    &[tq as u32, tk as u32, heads as u32, kv_heads as u32, hd as u32, causal as u32, scale.to_bits(), key_start as u32],
                    &[q.gpu(), k.gpu(), v.gpu(), out.gpu()],
                    (heads as u32, (tq as u32).div_ceil(bq), batch_size as u32),
                );
                Ok(())
            }
            NnInner::Cpu => nn_cpu::attn_batched(q.cpu(), k.cpu(), v.cpu(), tq, tk, batch_size, heads, kv_heads, hd, causal, key_start, out.cpu()),
        }
    }

    /// Single-query attention over KV cache [max_len, heads*hd].
    pub fn kv_attn(&self, batch: &mut Batch<'_>, q: &NnBuf, k: &NnBuf, v: &NnBuf, len: usize, heads: usize, hd: usize, out: &NnBuf) {
        self.kv_attn_masked(batch, q, k, v, len, heads, hd, 0, out);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_attn_masked(&self, batch: &mut Batch<'_>, q: &NnBuf, k: &NnBuf, v: &NnBuf, len: usize, heads: usize, hd: usize, key_start: usize, out: &NnBuf) {
        self.kv_attn_gqa_masked(batch, q, k, v, len, heads, heads, hd, key_start, out);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_attn_gqa_masked(&self, batch: &mut Batch<'_>, q: &NnBuf, k: &NnBuf, v: &NnBuf, len: usize, heads: usize, kv_heads: usize, hd: usize, key_start: usize, out: &NnBuf) {
        match &self.inner {
            NnInner::Gpu(g) => {
                let scale = 1.0f32 / (hd as f32).sqrt();
                g.dispatch_u(batch, &g.p_kv, &g.lay_kv, &[len as u32, len as u32, heads as u32, hd as u32, scale.to_bits(), key_start as u32, kv_heads as u32, 0], &[q.gpu(), k.gpu(), v.gpu(), out.gpu()], (heads as u32, 1, 1));
            }
            NnInner::Cpu => nn_cpu::kv_attn_gqa_masked(q.cpu(), k.cpu(), v.cpu(), len, heads, kv_heads, hd, key_start, out.cpu()),
        }
    }

    /// Pack f32 `[rows, dim]` rows into f16-pair `u32` KV cache starting at `row_base`.
    pub fn kv_pack_append(&self, batch: &mut Batch<'_>, src: &NnBuf, rows: usize, dim: usize, dst: &NnBuf, row_base: usize) {
        match &self.inner {
            NnInner::Gpu(g) => {
                let dim2 = dim / 2;
                let total = rows * dim2;
                g.dispatch_u(
                    batch,
                    &g.p_kv_pack_append,
                    &g.lay_elem,
                    &[rows as u32, dim2 as u32, row_base as u32, 0],
                    &[src.gpu(), dst.gpu()],
                    ((total as u32).div_ceil(256), 1, 1),
                );
            }
            NnInner::Cpu => nn_cpu::kv_pack_append(src.cpu(), rows, dim, dst.cpu(), row_base),
        }
    }

    /// Fused `split_qkv` + f16-pair pack append for K and V caches (saves 2 dispatches/layer).
    #[allow(clippy::too_many_arguments)]
    pub fn kv_pack_qkv(
        &self,
        batch: &mut Batch<'_>,
        qkv: &NnBuf,
        rows: usize,
        dim: usize,
        q_out: &NnBuf,
        k_cache: &NnBuf,
        v_cache: &NnBuf,
        row_base: usize,
    ) {
        debug_assert_eq!(dim % 2, 0);
        match &self.inner {
            NnInner::Gpu(g) => {
                let dim2 = dim / 2;
                let total = rows * dim2;
                g.dispatch_u(
                    batch,
                    &g.p_kv_pack_qkv,
                    &g.lay_out3,
                    &[rows as u32, dim as u32, dim2 as u32, row_base as u32],
                    &[qkv.gpu(), q_out.gpu(), k_cache.gpu(), v_cache.gpu()],
                    ((total as u32).div_ceil(256), 1, 1),
                );
            }
            NnInner::Cpu => nn_cpu::kv_pack_qkv(qkv.cpu(), rows, dim, q_out.cpu(), k_cache.cpu(), v_cache.cpu(), row_base),
        }
    }

    /// Batched online-softmax KV attention with f16-packed `u32` KV cache and
    /// token-level beam ancestry indirection (zero KV reorder copies).
    #[allow(clippy::too_many_arguments)]
    pub fn kv_attn_beam(
        &self,
        batch: &mut Batch<'_>,
        q: &NnBuf,
        k_cache: &NnBuf,
        v_cache: &NnBuf,
        ancestry: &NnBuf,
        prefix_len: usize,
        gen_len: usize,
        beams: usize,
        max_new: usize,
        heads: usize,
        hd: usize,
        key_start: usize,
        out: &NnBuf,
    ) {
        match &self.inner {
            NnInner::Gpu(g) => {
                let scale = 1.0f32 / (hd as f32).sqrt();
                g.dispatch_u(
                    batch,
                    &g.p_kv_attn_beam,
                    &g.lay_kv_beam,
                    &[
                        prefix_len as u32,
                        gen_len as u32,
                        beams as u32,
                        max_new as u32,
                        heads as u32,
                        hd as u32,
                        scale.to_bits(),
                        key_start as u32,
                    ],
                    &[q.gpu(), k_cache.gpu(), v_cache.gpu(), ancestry.gpu(), out.gpu()],
                    (heads as u32, beams as u32, 1),
                );
            }
            NnInner::Cpu => nn_cpu::kv_attn_beam(q.cpu(), k_cache.cpu(), v_cache.cpu(), ancestry.cpu(), prefix_len, gen_len, beams, max_new, heads, hd, key_start, out.cpu()),
        }
    }

    /// Nearest x2 upsample of `[rows, dim]` into `[2*rows, dim]`.
    pub fn upsample2(&self, batch: &mut Batch<'_>, x: &NnBuf, rows: usize, dim: usize, y: &NnBuf) {
        let out_rows = 2 * rows;
        match &self.inner {
            NnInner::Gpu(g) => g.dispatch_u(batch, &g.p_upsample2, &g.lay_elem, &[out_rows as u32, dim as u32, 0, 0], &[x.gpu(), y.gpu()], (((out_rows * dim) as u32).div_ceil(256), 1, 1)),
            NnInner::Cpu => nn_cpu::upsample2(x.cpu(), rows, dim, y.cpu()),
        }
    }

    /// y = mod_w * rmsnorm(x, norm_w) + mod_b, mod = [batch, 2*dim].
    pub fn adaln(&self, batch: &mut Batch<'_>, x: &NnBuf, rows: usize, dim: usize, norm_w: &NnBuf, mod_buf: &NnBuf, mod_row: usize, eps: f32, y: &NnBuf) {
        match &self.inner {
            NnInner::Gpu(g) => g.dispatch_u(batch, &g.p_adaln, &g.lay_lin, &[rows as u32, dim as u32, eps.to_bits(), mod_row as u32], &[x.gpu(), norm_w.gpu(), mod_buf.gpu(), y.gpu()], (rows as u32, 1, 1)),
            NnInner::Cpu => nn_cpu::adaln(x.cpu(), rows, dim, norm_w.cpu(), mod_buf.cpu(), mod_row, eps, y.cpu()),
        }
    }

    /// y[r,c] = x[r,c] * wb[row][c] + wb[row][dim+c]
    pub fn affine_col(&self, batch: &mut Batch<'_>, x: &NnBuf, rows: usize, dim: usize, wb: &NnBuf, row: usize, y: &NnBuf) {
        match &self.inner {
            NnInner::Gpu(g) => g.dispatch_u(batch, &g.p_affine_col, &g.lay_axpy, &[rows as u32, dim as u32, row as u32, 0], &[x.gpu(), wb.gpu(), y.gpu()], g.grid_1d(rows * dim)),
            NnInner::Cpu => nn_cpu::affine_col(x.cpu(), rows, dim, wb.cpu(), row, y.cpu()),
        }
    }

    pub fn split_qkv(&self, batch: &mut Batch<'_>, x: &NnBuf, rows: usize, dim: usize, q: &NnBuf, k: &NnBuf, v: &NnBuf) {
        match &self.inner {
            NnInner::Gpu(g) => g.dispatch_u(batch, &g.p_split_qkv, &g.lay_out3, &[rows as u32, dim as u32, 0, 0], &[x.gpu(), q.gpu(), k.gpu(), v.gpu()], g.grid_1d(rows * dim)),
            NnInner::Cpu => nn_cpu::split_qkv(x.cpu(), rows, dim, q.cpu(), k.cpu(), v.cpu()),
        }
    }

    pub fn mul(&self, batch: &mut Batch<'_>, a: &NnBuf, b: &NnBuf, len: usize, y: &NnBuf) {
        match &self.inner {
            NnInner::Gpu(g) => g.dispatch_u(batch, &g.p_mul, &g.lay_axpy, &[len as u32, 0], &[a.gpu(), b.gpu(), y.gpu()], g.grid_1d(len)),
            NnInner::Cpu => nn_cpu::mul(a.cpu(), b.cpu(), len, y.cpu()),
        }
    }

    pub fn gated(&self, batch: &mut Batch<'_>, a: &NnBuf, rows: usize, dim: usize, y: &NnBuf) {
        match &self.inner {
            NnInner::Gpu(g) => g.dispatch_u(batch, &g.p_gated, &g.lay_elem, &[rows as u32, dim as u32, 0, 0], &[a.gpu(), y.gpu()], (((rows * dim) as u32).div_ceil(256), 1, 1)),
            NnInner::Cpu => nn_cpu::gated(a.cpu(), rows, dim, y.cpu()),
        }
    }

    /// y[dst_off + r*dst_stride + c] += scale * x[src_off + r*src_stride + c]
    #[allow(clippy::too_many_arguments)]
    pub fn add_strided(&self, batch: &mut Batch<'_>, x: &NnBuf, rows: usize, dim: usize, src_stride: usize, src_off: usize, y: &NnBuf, dst_stride: usize, dst_off: usize, scale: f32) {
        match &self.inner {
            NnInner::Gpu(g) => g.dispatch_u(batch, &g.p_add_strided, &g.lay_scale, &[rows as u32, dim as u32, src_stride as u32, src_off as u32, dst_stride as u32, dst_off as u32, scale.to_bits(), 0], &[x.gpu(), y.gpu()], g.grid_1d(rows * dim)),
            NnInner::Cpu => nn_cpu::add_strided(x.cpu(), rows, dim, src_stride, src_off, y.cpu(), dst_stride, dst_off, scale),
        }
    }

    /// Nearest interpolation `[rows_in, dim]` -> `[rows_out, dim]`.
    pub fn upsample_to(&self, batch: &mut Batch<'_>, x: &NnBuf, rows_in: usize, rows_out: usize, dim: usize, y: &NnBuf) {
        match &self.inner {
            NnInner::Gpu(g) => g.dispatch_u(batch, &g.p_upsample_to, &g.lay_elem, &[rows_in as u32, rows_out as u32, dim as u32, 0], &[x.gpu(), y.gpu()], g.grid_1d(rows_out * dim)),
            NnInner::Cpu => nn_cpu::upsample_to(x.cpu(), rows_in, rows_out, dim, y.cpu()),
        }
    }

    /// WaveNet gated activation with a broadcast conditioning vector slice.
    pub fn wn_gate(&self, batch: &mut Batch<'_>, inp: &NnBuf, g_buf: &NnBuf, rows: usize, dim: usize, g_off: usize, y: &NnBuf) {
        match &self.inner {
            NnInner::Gpu(g) => g.dispatch_u(batch, &g.p_wn_gate, &g.lay_axpy, &[rows as u32, dim as u32, g_off as u32, 0], &[inp.gpu(), g_buf.gpu(), y.gpu()], g.grid_1d(rows * dim)),
            NnInner::Cpu => nn_cpu::wn_gate(inp.cpu(), g_buf.cpu(), rows, dim, g_off, y.cpu()),
        }
    }

    /// GroupNorm(1, dim) over the whole `[rows, dim]` tensor (per batch).
    pub fn groupnorm1(&self, batch: &mut Batch<'_>, x: &NnBuf, rows: usize, dim: usize, w: &NnBuf, b: &NnBuf, y: &NnBuf, eps: f32) {
        match &self.inner {
            NnInner::Gpu(g) => {
                let len = rows * dim;
                let stats = g.alloc(2, "nn.gn_stats");
                g.dispatch_u(batch, &g.p_gn_stats, &g.lay_elem, &[len as u32, eps.to_bits(), 0, 0], &[x.gpu(), &stats], (1, 1, 1));
                g.dispatch_u(batch, &g.p_gn_apply, &g.lay_gn, &[len as u32, dim as u32, 0, 0], &[x.gpu(), &stats, w.gpu(), b.gpu(), y.gpu()], ((len as u32).div_ceil(256), 1, 1));
            }
            NnInner::Cpu => nn_cpu::groupnorm1(x.cpu(), rows, dim, w.cpu(), b.cpu(), y.cpu(), eps),
        }
    }

    pub fn permute_relu(&self, batch: &mut Batch<'_>, y: &NnBuf, h: usize, w: usize, c: usize, bias: &NnBuf, out: &NnBuf) {
        match &self.inner {
            NnInner::Gpu(g) => g.dispatch_u(batch, &g.p_permute_relu, &g.lay_axpy, &[h as u32, w as u32, c as u32, 0], &[y.gpu(), bias.gpu(), out.gpu()], (((w * c) as u32).div_ceil(256), h as u32, 1)),
            NnInner::Cpu => nn_cpu::permute_relu(y.cpu(), h, w, c, bias.cpu(), out.cpu()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rel_attn(&self, batch: &mut Batch<'_>, qu: &NnBuf, qv: &NnBuf, k: &NnBuf, pos: &NnBuf, v: &NnBuf, t: usize, heads: usize, hd: usize, out: &NnBuf) {
        match &self.inner {
            NnInner::Gpu(g) => {
                let scale = 1.0f32 / (hd as f32).sqrt();
                g.dispatch_u(batch, &g.p_rel_attn, &g.lay_rel, &[t as u32, heads as u32, hd as u32, scale.to_bits()], &[qu.gpu(), qv.gpu(), k.gpu(), pos.gpu(), v.gpu(), out.gpu()], (heads as u32, t as u32, 1));
            }
            NnInner::Cpu => nn_cpu::rel_attn(qu.cpu(), qv.cpu(), k.cpu(), pos.cpu(), v.cpu(), t, heads, hd, out.cpu()),
        }
    }

    pub fn glu(&self, batch: &mut Batch<'_>, a: &NnBuf, rows: usize, dim: usize, y: &NnBuf) {
        match &self.inner {
            NnInner::Gpu(g) => g.dispatch_u(batch, &g.p_glu, &g.lay_elem, &[rows as u32, dim as u32, 0, 0], &[a.gpu(), y.gpu()], (((rows * dim) as u32).div_ceil(256), 1, 1)),
            NnInner::Cpu => nn_cpu::glu(a.cpu(), rows, dim, y.cpu()),
        }
    }

    /// GEGLU with padded row strides: `a` is `[rows, in_stride]` holding
    /// `[x(dim), gate(dim)]`, `y` is `[rows, out_stride]` zero-padded.
    pub fn geglu(&self, batch: &mut Batch<'_>, a: &NnBuf, rows: usize, dim: usize, in_stride: usize, out_stride: usize, y: &NnBuf) {
        match &self.inner {
            NnInner::Gpu(g) => g.dispatch_u(batch, &g.p_geglu, &g.lay_elem, &[rows as u32, dim as u32, in_stride as u32, out_stride as u32], &[a.gpu(), y.gpu()], (((rows * out_stride) as u32).div_ceil(256), 1, 1)),
            NnInner::Cpu => nn_cpu::geglu(a.cpu(), rows, dim, in_stride, out_stride, y.cpu()),
        }
    }

    /// Fused in-place SwiGLU: `y[i] = silu(y[i]) * b[i]` (2D-safe past 65535 workgroups).
    pub fn swiglu(&self, batch: &mut Batch<'_>, y: &NnBuf, b: &NnBuf, len: usize) {
        match &self.inner {
            NnInner::Gpu(g) => {
                let groups = (len as u32).div_ceil(256);
                let max_x = g.max_wg.min(32768).max(1);
                let gx = groups.min(max_x);
                let gy = groups.div_ceil(gx);
                let stride = gx * 256;
                g.dispatch_u(
                    batch,
                    &g.p_swiglu,
                    &g.lay_elem,
                    &[len as u32, stride, 0, 0],
                    &[b.gpu(), y.gpu()],
                    (gx, gy, 1),
                );
            }
            NnInner::Cpu => nn_cpu::swiglu(y.cpu(), b.cpu(), len),
        }
    }

    /// In-place interleaved RoPE on packed DiT QKV `[batch, rows, 1536]` using precomputed `[rows, 32, 2]` freqs.
    pub fn rope_qkv_dit(&self, batch: &mut Batch<'_>, freqs: &NnBuf, qkv: &NnBuf, rows: usize, batch_size: usize) {
        match &self.inner {
            NnInner::Gpu(g) => g.dispatch_u(
                batch,
                &g.p_rope_qkv,
                &g.lay_elem,
                &[rows as u32, batch_size as u32, 0, 0],
                &[freqs.gpu(), qkv.gpu()],
                (rows as u32, batch_size as u32, 1),
            ),
            NnInner::Cpu => nn_cpu::rope_qkv_dit(freqs.cpu(), qkv.cpu(), rows, batch_size),
        }
    }

    /// Direct-QKV online-softmax attention specialized for s2mel DiT (`DIM=512, HEADS=8, HD=64, QKV=1536`).
    pub fn attn_qkv_dit(&self, batch: &mut Batch<'_>, qkv: &NnBuf, rows: usize, batch_size: usize, out: &NnBuf) {
        self.attn_qkv_dit_suffix(batch, qkv, rows, 0, batch_size, out);
    }

    /// Suffix-pruned variant: reads all `rows` K/V keys but computes and writes
    /// only query rows `[q_start..rows]` contiguously into `[batch_size, rows - q_start, 512]`.
    pub fn attn_qkv_dit_suffix(&self, batch: &mut Batch<'_>, qkv: &NnBuf, rows: usize, q_start: usize, batch_size: usize, out: &NnBuf) {
        match &self.inner {
            NnInner::Gpu(g) => {
                let out_rows = rows - q_start;
                g.dispatch_u(
                    batch,
                    &g.p_attn_qkv_dit,
                    &g.lay_elem,
                    &[rows as u32, q_start as u32, 0, 0],
                    &[qkv.gpu(), out.gpu()],
                    ((out_rows as u32).div_ceil(g.dit_q_tile), 8, batch_size as u32),
                );
            }
            NnInner::Cpu => nn_cpu::attn_qkv_dit_suffix(qkv.cpu(), rows, q_start, batch_size, out.cpu()),
        }
    }

    /// Fused WaveNet residual + skip update: `cur += rs[..512]; out += rs[512..]`.
    pub fn wn_update(&self, batch: &mut Batch<'_>, rs: &NnBuf, cur: &NnBuf, out: &NnBuf, rows: usize) {
        match &self.inner {
            NnInner::Gpu(g) => {
                let total = rows * 512;
                let groups = (total as u32).div_ceil(256);
                let max_x = g.max_wg.min(32768).max(1);
                let gx = groups.min(max_x);
                let gy = groups.div_ceil(gx);
                let stride = gx * 256;
                g.dispatch_u(
                    batch,
                    &g.p_wn_update,
                    &g.lay_rww,
                    &[total as u32, stride, 0, 0],
                    &[rs.gpu(), cur.gpu(), out.gpu()],
                    (gx, gy, 1),
                );
            }
            NnInner::Cpu => nn_cpu::wn_update(rs.cpu(), cur.cpu(), out.cpu(), rows),
        }
    }

    /// Pack suffix rows `[start..rows]` across `batch_size` branches into contiguous `[batch_size, rows - start, dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn wn_pack(&self, batch: &mut Batch<'_>, src: &NnBuf, dst: &NnBuf, rows: usize, start: usize, batch_size: usize, dim: usize) {
        match &self.inner {
            NnInner::Gpu(g) => {
                let suffix = rows - start;
                g.dispatch_u(
                    batch,
                    &g.p_wn_pack,
                    &g.lay_elem,
                    &[rows as u32, start as u32, suffix as u32, dim as u32],
                    &[src.gpu(), dst.gpu()],
                    (suffix as u32, batch_size as u32, 1),
                );
            }
            NnInner::Cpu => nn_cpu::wn_pack(src.cpu(), dst.cpu(), rows, start, batch_size, dim),
        }
    }

    /// In-place CFM Euler (+ optional CFG) update over `[0..n]`.
    #[allow(clippy::too_many_arguments)]
    pub fn cfg_euler(&self, batch: &mut Batch<'_>, out_cat: &NnBuf, x: &NnBuf, n: usize, prompt_elems: usize, dt: f32, cfg_rate: f32) {
        self.cfg_euler_suffix(batch, out_cat, x, n, prompt_elems, dt, cfg_rate, 0, n);
    }

    /// In-place CFM Euler (+ optional CFG) update reading suffix-pruned estimator output.
    #[allow(clippy::too_many_arguments)]
    pub fn cfg_euler_suffix(&self, batch: &mut Batch<'_>, out_cat: &NnBuf, x: &NnBuf, total: usize, prompt_elems: usize, dt: f32, cfg_rate: f32, out_off: usize, out_stride: usize) {
        match &self.inner {
            NnInner::Gpu(g) => g.dispatch_u(
                batch,
                &g.p_cfg_euler,
                &g.lay_elem,
                &[total as u32, prompt_elems as u32, dt.to_bits(), cfg_rate.to_bits(), out_off as u32, out_stride as u32, 0, 0],
                &[out_cat.gpu(), x.gpu()],
                ((total as u32).div_ceil(256), 1, 1),
            ),
            NnInner::Cpu => nn_cpu::cfg_euler_suffix(out_cat.cpu(), x.cpu(), total, prompt_elems, dt, cfg_rate, out_off, out_stride),
        }
    }

    /// In-place RoPE over [rows, heads, hd].
    pub fn rope(&self, batch: &mut Batch<'_>, x: &NnBuf, rows: usize, heads: usize, hd: usize, pos_offset: usize, theta: f32, interleaved: bool) {
        self.rope_batched(batch, x, rows, heads, hd, pos_offset, theta, 0, interleaved);
    }

    /// In-place RoPE where positions wrap modulo `seq_len` (`0` = single sequence).
    #[allow(clippy::too_many_arguments)]
    pub fn rope_batched(&self, batch: &mut Batch<'_>, x: &NnBuf, rows: usize, heads: usize, hd: usize, pos_offset: usize, theta: f32, seq_len: usize, interleaved: bool) {
        match &self.inner {
            NnInner::Gpu(g) => {
                let pipe = if interleaved { &g.p_rope_i } else { &g.p_rope_h };
                let total = ((rows * heads * (hd / 2)) as u32).div_ceil(64);
                g.dispatch_u(batch, pipe, &g.lay_rope, &[rows as u32, heads as u32, hd as u32, pos_offset as u32, theta.to_bits(), seq_len as u32, 0, 0], &[x.gpu()], (total, 1, 1));
            }
            NnInner::Cpu => nn_cpu::rope_batched(x.cpu(), rows, heads, hd, pos_offset, theta, seq_len, interleaved),
        }
    }
}

pub(crate) enum Lin16Store {
    Gpu { w: wgpu::Buffer, b: wgpu::Buffer },
    CpuRm { w_f16: Vec<u16>, b_f32: Vec<f32> },
    CpuPacked8 { w_f16: Vec<u16>, b_f32: Vec<f32> },
}

impl Lin16Store {
    #[inline]
    pub(crate) fn gpu(&self) -> (&wgpu::Buffer, &wgpu::Buffer) {
        match self {
            Lin16Store::Gpu { w, b } => (w, b),
            _ => panic!("Lin16Store::gpu called on CPU weight"),
        }
    }

    #[inline]
    pub(crate) fn cpu_rm(&self) -> (&[u16], &[f32]) {
        match self {
            Lin16Store::CpuRm { w_f16, b_f32 } => (w_f16, b_f32),
            _ => panic!("Lin16Store::cpu_rm called on non-CpuRm weight"),
        }
    }

    #[inline]
    pub(crate) fn cpu_packed8(&self) -> (&[u16], &[f32]) {
        match self {
            Lin16Store::CpuPacked8 { w_f16, b_f32 } => (w_f16, b_f32),
            _ => panic!("Lin16Store::cpu_packed8 called on non-CpuPacked8 weight"),
        }
    }
}

pub struct Lin16 {
    pub(crate) store: Lin16Store,
    pub k: usize,
    pub n: usize,
    pub npad: usize,
    pub n4: usize,
}

pub struct Lin16Rm {
    pub(crate) store: Lin16Store,
    pub k: usize,
    pub n: usize,
    pub npad: usize,
}

pub struct ShardedLin16K {
    pub k_total: usize,
    pub n: usize,
    pub npad: usize,
    pub shards: Vec<(usize, usize, Lin16)>,
}

pub struct ShardedLin16Rm {
    pub n: usize,
    pub k: usize,
    pub shards: Vec<Lin16Rm>,
}

impl ShardedLin16Rm {
    pub fn max_shard_npad(&self) -> usize {
        self.shards.iter().map(|s| s.npad).max().unwrap_or(0)
    }

    /// Project a single row `x` `[1, k]` into `[n]` logits across all N-shards.
    pub fn forward_row(&self, nn: &Nn, x: &NnBuf, scratch: &NnBuf) -> Result<Vec<f32>> {
        let mut out = Vec::with_capacity(self.n);
        for shard in &self.shards {
            let mut batch = nn.batch("lin16rm.shard");
            nn.linear_rm(&mut batch, x, 1, shard, scratch, false);
            batch.finish();
            let part = nn.download(scratch, shard.npad)?;
            out.extend_from_slice(&part[..shard.n]);
        }
        Ok(out)
    }
}

pub struct Conv16 {
    pub(crate) store: Lin16Store,
    pub cin: usize,
    pub cout: usize,
    pub cout_pad: usize,
    pub n4: usize,
    pub ks: usize,
}

impl Lin16 {
    pub fn out_len(&self, m: usize) -> usize {
        m * self.npad
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_to_f16_rne_and_subnormal_carry() {
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(1.0 + f32::from_bits(0x3a00_0000)), 0x3c00);
        assert_eq!(f32_to_f16(1.0 + 2.0f32.powi(-10) + 2.0f32.powi(-11)), 0x3c02);
        assert_eq!(f32_to_f16(f32::from_bits(0x3f80_1001)), 0x3c01);
        let largest_sub = f16_to_f32(0x03ff);
        let smallest_norm = f16_to_f32(0x0400);
        assert_eq!(f32_to_f16((largest_sub + smallest_norm) * 0.5), 0x0400);
        assert_eq!(f32_to_f16(2.0f32.powi(-25)), 0x0000);
        assert_eq!(f32_to_f16(2.0f32.powi(-25) * 1.0001), 0x0001);
        assert_eq!(f32_to_f16(65536.0), 0x7c00);
        assert_eq!(f32_to_f16(-65536.0), 0xfc00);
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7c00);
        assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xfc00);
        assert_eq!(f32_to_f16(f32::NAN) & 0x7c00, 0x7c00);
        assert_ne!(f32_to_f16(f32::NAN) & 0x03ff, 0);
        assert_eq!(f32_to_f16(65504.0), 0x7bff);
        assert_eq!(f32_to_f16(65520.0), 0x7c00);
    }
}
