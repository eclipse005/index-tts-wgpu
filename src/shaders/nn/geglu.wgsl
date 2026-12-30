// GEGLU with padded strides: out[r,c] = c < dim ? a[r,c] * gelu(a[r, dim+c]) : 0
struct P { rows: u32, dim: u32, in_stride: u32, out_stride: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
fn erf_approx(z: f32) -> f32 {
    let sign = select(-1.0, 1.0, z >= 0.0);
    let a = abs(z);
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    return sign * (1.0 - poly * exp(-a * a));
}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= p.rows * p.out_stride) { return; }
    let c = idx % p.out_stride;
    let r = idx / p.out_stride;
    if (c < p.dim) {
        let base = r * p.in_stride;
        let v = a[base + p.dim + c];
        y[idx] = a[base + c] * 0.5 * v * (1.0 + erf_approx(v * 0.7071067811865476));
    } else {
        y[idx] = 0.0;
    }
}
