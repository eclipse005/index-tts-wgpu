// y[r, c] = x[r, c] * wb[row][c] + wb[row][dim + c]
struct P { rows: u32, dim: u32, row: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> wb: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.y * (nwg.x * 256u) + gid.x;
    if (idx >= p.rows * p.dim) { return; }
    let c = idx % p.dim;
    let base = p.row * 2u * p.dim;
    y[idx] = x[idx] * wb[base + c] + wb[base + p.dim + c];
}
