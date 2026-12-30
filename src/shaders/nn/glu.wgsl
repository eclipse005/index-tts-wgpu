// GLU along last dim: out[r,c] = a[r,c] * sigmoid(a[r,dim+c]), a is [rows, 2*dim].
struct P { rows: u32, dim: u32, pad: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= p.rows * p.dim) { return; }
    let c = idx % p.dim;
    let r = idx / p.dim;
    let base = r * 2u * p.dim;
    y[idx] = a[base + c] / (1.0 + exp(-a[base + p.dim + c]));
}
