// In-place RoPE over [batch, seq_len, heads, hd] (flattened as [rows, heads, hd])
// with interleaved (x[2j], x[2j+1]) pairs. When seq_len == 0, uses rows as one batch.
struct P { rows: u32, heads: u32, hd: u32, pos_offset: u32, theta: f32, seq_len: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> x: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half = p.hd / 2u;
    let total = p.rows * p.heads * half;
    let idx = gid.x;
    if (idx >= total) { return; }
    let j = idx % half;
    let rest = idx / half;
    let h = rest % p.heads;
    let row = rest / p.heads;
    let base = ((row * p.heads + h) * p.hd) + j * 2u;
    let pos_row = select(row % p.seq_len, row, p.seq_len == 0u);
    let pos = f32(pos_row + p.pos_offset);
    let freq = 1.0 / pow(p.theta, f32(2u * j) / f32(p.hd));
    let ang = pos * freq;
    let c = cos(ang);
    let s = sin(ang);
    let x0 = x[base];
    let x1 = x[base + 1u];
    x[base] = x0 * c - x1 * s;
    x[base + 1u] = x0 * s + x1 * c;
}
