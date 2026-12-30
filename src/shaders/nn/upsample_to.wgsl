// Nearest interpolation from rows_in to rows_out: torch computes
// scale = f32(in)/f32(out), src = floor(f32(r) * scale), clamped to in-1.
struct P { rows_in: u32, rows_out: u32, dim: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= p.rows_out * p.dim) { return; }
    let c = idx % p.dim;
    let r = idx / p.dim;
    let scale = f32(p.rows_in) / f32(p.rows_out);
    var src = u32(floor(f32(r) * scale));
    if (src >= p.rows_in) { src = p.rows_in - 1u; }
    y[idx] = x[src * p.dim + c];
}
