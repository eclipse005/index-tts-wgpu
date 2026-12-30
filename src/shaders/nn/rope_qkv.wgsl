// In-place interleaved RoPE directly on packed QKV [batch, rows, 1536] (DIM=512, 8x64)
// using precomputed [rows, 32, 2] cos/sin table (eliminates split_qkv + trig ops).
// 2D-safe dispatch: (256_row_groups_x, rows_y, batch) -> grid = (rows, batch, 1).
struct RopeParams { rows: u32, batch: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> p: RopeParams;
@group(0) @binding(1) var<storage, read> freqs: array<f32>;
@group(0) @binding(2) var<storage, read_write> qkv: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let row = wg.x;
    let batch = wg.y;
    if (row >= p.rows || batch >= p.batch) { return; }
    let head = li / 32u;
    let pair = li % 32u;
    let cs = freqs[row * 64u + pair * 2u];
    let sn = freqs[row * 64u + pair * 2u + 1u];
    let qb = (batch * p.rows + row) * 1536u + head * 64u + pair * 2u;
    let kb = qb + 512u;
    let q0 = qkv[qb];
    let q1 = qkv[qb + 1u];
    qkv[qb] = q0 * cs - q1 * sn;
    qkv[qb + 1u] = q1 * cs + q0 * sn;
    let k0 = qkv[kb];
    let k1 = qkv[kb + 1u];
    qkv[kb] = k0 * cs - k1 * sn;
    qkv[kb + 1u] = k1 * cs + k0 * sn;
}
