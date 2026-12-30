// y[r, c] = x[r / 2, c] (nearest x2 upsample), dim padded to multiple of 4.
struct P { rows: u32, dim: u32, pad: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = p.rows * p.dim;
    if (idx >= total) { return; }
    let c = idx % p.dim;
    let r = idx / p.dim;
    y[idx] = x[(r / 2u) * p.dim + c];
}
