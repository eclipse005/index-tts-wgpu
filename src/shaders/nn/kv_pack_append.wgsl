// Pack f32 rows [rows, dim] into f16-pair u32 cache at row_base..row_base+rows.
// Used for both prefill (row_base = 0, rows = prefill_len) and batched beam decode
// (row_base = prefill_len + gen_idx * beams, rows = beams).
struct P { rows: u32, dim2: u32, row_base: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = p.rows * p.dim2;
    let i = gid.x;
    if (i >= total) { return; }
    let r = i / p.dim2;
    let c2 = i % p.dim2;
    let sbase = i * 2u;
    let v = vec2<f32>(src[sbase], src[sbase + 1u]);
    dst[(p.row_base + r) * p.dim2 + c2] = pack2x16float(v);
}
