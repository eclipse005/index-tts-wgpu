// Split [rows, 3*dim] into three [rows, dim] buffers.
struct P { rows: u32, dim: u32, pad: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> q: array<f32>;
@group(0) @binding(3) var<storage, read_write> k: array<f32>;
@group(0) @binding(4) var<storage, read_write> v: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= p.rows * p.dim) { return; }
    let c = idx % p.dim;
    let r = idx / p.dim;
    let base = r * 3u * p.dim;
    q[idx] = x[base + c];
    k[idx] = x[base + p.dim + c];
    v[idx] = x[base + 2u * p.dim + c];
}
