// Pack suffix rows [start..rows] across each CFG branch (for WaveNet suffix pruning):
// dst[(b * suffix + r) * dim + c] = src[(b * rows + start + r) * dim + c]
struct P { rows: u32, start: u32, suffix: u32, dim: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let r = wg.x;
    let b = wg.y;
    let suffix = p.suffix;
    if (r >= suffix) { return; }
    let src_base = (b * p.rows + p.start + r) * p.dim;
    let dst_base = (b * suffix + r) * p.dim;
    var c = li;
    loop {
        if (c >= p.dim) { break; }
        dst[dst_base + c] = src[src_base + c];
        c = c + 256u;
    }
}
