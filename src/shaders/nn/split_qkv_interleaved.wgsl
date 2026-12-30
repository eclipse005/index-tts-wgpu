// GPT-2 split: [rows, heads * 3 * hd] -> q, k, v each [rows, heads * hd]
struct P { rows: u32, heads: u32, hd: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> q: array<f32>;
@group(0) @binding(3) var<storage, read_write> k: array<f32>;
@group(0) @binding(4) var<storage, read_write> v: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dim = p.heads * p.hd;
    let idx = gid.x;
    if (idx >= p.rows * dim) { return; }
    let c = idx % dim;
    let row = idx / dim;
    let head = c / p.hd;
    let d = c % p.hd;
    let base = row * dim * 3u + head * 3u * p.hd + d;
    q[idx] = x[base];
    k[idx] = x[base + p.hd];
    v[idx] = x[base + 2u * p.hd];
}
