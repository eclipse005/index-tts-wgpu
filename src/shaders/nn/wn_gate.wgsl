// WaveNet gated activation: acts[r,c] = tanh(in[r,c] + g[off+c]) * sigmoid(in[r,dim+c] + g[off+dim+c])
struct P { rows: u32, dim: u32, g_off: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> inp: array<f32>;
@group(0) @binding(2) var<storage, read> g: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.y * (nwg.x * 256u) + gid.x;
    if (idx >= p.rows * p.dim) { return; }
    let c = idx % p.dim;
    let r = idx / p.dim;
    let base = r * 2u * p.dim;
    let t = tanh(inp[base + c] + g[p.g_off + c]);
    let s = 1.0 / (1.0 + exp(-(inp[base + p.dim + c] + g[p.g_off + p.dim + c])));
    y[idx] = t * s;
}
