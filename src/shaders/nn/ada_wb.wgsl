// Convert DiT final adaLN output [rows, shift(dim), scale(dim)] into affine_col wb [rows, 1+scale(dim), shift(dim)].
struct P { dim: u32, rows: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> ada: array<f32>;
@group(0) @binding(2) var<storage, read_write> wb: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let rows = max(p.rows, 1u);
    let idx = gid.x;
    if (idx >= rows * p.dim) { return; }
    let r = idx / p.dim;
    let c = idx % p.dim;
    let base = r * 2u * p.dim;
    wb[base + c] = 1.0 + ada[base + p.dim + c];
    wb[base + p.dim + c] = ada[base + c];
}
