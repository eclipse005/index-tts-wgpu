// y[dst_stride*r + dst_off + c] += scale * x[src_stride*r + src_off + c]
struct P { rows: u32, dim: u32, src_stride: u32, src_off: u32, dst_stride: u32, dst_off: u32, scale_bits: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.y * (nwg.x * 256u) + gid.x;
    if (idx >= p.rows * p.dim) { return; }
    let c = idx % p.dim;
    let r = idx / p.dim;
    let scale = bitcast<f32>(p.scale_bits);
    let si = r * p.src_stride + p.src_off + c;
    let di = r * p.dst_stride + p.dst_off + c;
    y[di] = y[di] + scale * x[si];
}
