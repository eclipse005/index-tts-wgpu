// Fused SwiGLU in-place: y[i] = silu(y[i]) * b[i]
struct P { len: u32, stride: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.y * p.stride + gid.x;
    if (i >= p.len) { return; }
    let v = y[i];
    y[i] = (v / (1.0 + exp(-v))) * b[i];
}
