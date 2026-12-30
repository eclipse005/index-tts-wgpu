// Specialized FP32 Conv1d(cin=24 -> cout=1, ks=7, dilation=1, pad=3) for BigVGAN conv_post.
// Strictly preserves the reference accumulation order (k0=0 then k0=16, tap=0..6, kk, bias last).
// mode: 0 = raw (for tracing), 1 = tanh, 2 = clamp[-1, 1].
// Workgroup storage: 70*25 f32 (7,000 B) + 7*24 f32 (672 B) = 7,672 B (<= 16 KiB).
struct ConvPostParams {
    rows: u32,
    grid_x: u32,
    mode: u32,
    pad0: u32,
}
@group(0) @binding(0) var<uniform> p: ConvPostParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

const TILE_T: u32 = 64u;
const WIN_T: u32 = 70u;
const PITCH: u32 = 25u;

var<workgroup> a_tile: array<f32, 1750>;
var<workgroup> w_tile: array<f32, 168>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
) {
    let row0 = (wg.x + wg.y * p.grid_x) * TILE_T;

    for (var wi = li; wi < 168u; wi = wi + 64u) {
        w_tile[wi] = w[wi];
    }

    let r_slot = li >> 3u;
    let c0 = (li & 7u) * 3u;
    for (var tr = r_slot; tr < WIN_T; tr = tr + 8u) {
        let shifted = i32(row0) + i32(tr) - 3;
        let dst = tr * PITCH + c0;
        if (shifted >= 0 && shifted < i32(p.rows)) {
            let src = u32(shifted) * 24u + c0;
            a_tile[dst] = x[src];
            a_tile[dst + 1u] = x[src + 1u];
            a_tile[dst + 2u] = x[src + 2u];
        } else {
            a_tile[dst] = 0.0;
            a_tile[dst + 1u] = 0.0;
            a_tile[dst + 2u] = 0.0;
        }
    }
    workgroupBarrier();

    let t_out = row0 + li;
    if (t_out >= p.rows) { return; }

    var acc = 0.0;
    for (var tap = 0u; tap < 7u; tap = tap + 1u) {
        let ba = (li + tap) * PITCH;
        let bw = tap * 24u;
        for (var kk = 0u; kk < 16u; kk = kk + 1u) {
            acc = acc + a_tile[ba + kk] * w_tile[bw + kk];
        }
    }
    for (var tap = 0u; tap < 7u; tap = tap + 1u) {
        let ba = (li + tap) * PITCH + 16u;
        let bw = tap * 24u + 16u;
        for (var kk = 0u; kk < 8u; kk = kk + 1u) {
            acc = acc + a_tile[ba + kk] * w_tile[bw + kk];
        }
    }
    var v = acc + b[0];
    if (p.mode == 1u) {
        v = tanh(v);
    } else if (p.mode == 2u) {
        v = clamp(v, -1.0, 1.0);
    }
    y[t_out] = v;
}
