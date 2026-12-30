// Reflect-pad [rows, dim] by `pad` on both sides -> [rows + 2*pad, dim]
struct P { rows: u32, pad: u32, dim: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_rows = p.rows + 2u * p.pad;
    let idx = gid.x;
    if (idx >= out_rows * p.dim) { return; }
    let c = idx % p.dim;
    let r = idx / p.dim;
    let ri = i32(r) - i32(p.pad);
    var src: i32;
    if (ri < 0) { src = -ri; } else if (ri >= i32(p.rows)) { src = 2 * i32(p.rows) - 2 - ri; } else { src = ri; }
    if (src < 0) { src = 0; }
    if (src >= i32(p.rows)) { src = i32(p.rows) - 1; }
    y[idx] = x[u32(src) * p.dim + c];
}
