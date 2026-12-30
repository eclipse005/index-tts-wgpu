// Batched small-M linear: y[r, col] = bias[col] + sum_k x[r, k] * w16[k, col]
// for 1 <= m <= 8. Reads each packed f16 weight pair once and reuses it across
// all m rows (major bandwidth win for GPT beam search).
// 64 output columns (32 pairs) x 4 K-splits per workgroup.
struct P { n: u32, k: u32, npad2: u32, m: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<u32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<vec2<f32>, 128 * 8>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let pair = tid % 32u;
    let ks = tid / 32u;
    let col0 = wg.x * 64u + pair * 2u;
    let wcol = wg.x * 32u + pair;
    let npad = p.npad2 * 2u;

    var acc0 = vec2<f32>(0.0);
    var acc1 = vec2<f32>(0.0);
    var acc2 = vec2<f32>(0.0);
    var acc3 = vec2<f32>(0.0);
    var acc4 = vec2<f32>(0.0);
    var acc5 = vec2<f32>(0.0);
    var acc6 = vec2<f32>(0.0);
    var acc7 = vec2<f32>(0.0);

    if (col0 < p.n) {
        var kk = ks;
        loop {
            if (kk >= p.k) { break; }
            let wv = unpack2x16float(w[kk * p.npad2 + wcol]);
            acc0 = acc0 + x[kk] * wv;
            if (p.m > 1u) { acc1 = acc1 + x[p.k + kk] * wv; }
            if (p.m > 2u) { acc2 = acc2 + x[2u * p.k + kk] * wv; }
            if (p.m > 3u) { acc3 = acc3 + x[3u * p.k + kk] * wv; }
            if (p.m > 4u) { acc4 = acc4 + x[4u * p.k + kk] * wv; }
            if (p.m > 5u) { acc5 = acc5 + x[5u * p.k + kk] * wv; }
            if (p.m > 6u) { acc6 = acc6 + x[6u * p.k + kk] * wv; }
            if (p.m > 7u) { acc7 = acc7 + x[7u * p.k + kk] * wv; }
            kk = kk + 4u;
        }
    }
    red[tid] = acc0;
    red[128u + tid] = acc1;
    red[256u + tid] = acc2;
    red[384u + tid] = acc3;
    red[512u + tid] = acc4;
    red[640u + tid] = acc5;
    red[768u + tid] = acc6;
    red[896u + tid] = acc7;
    workgroupBarrier();

    if (ks == 0u && col0 < p.n) {
        let b0 = b[col0];
        let has1 = col0 + 1u < p.n;
        let b1 = select(0.0, b[col0 + 1u], has1);
        var r = 0u;
        loop {
            if (r >= p.m) { break; }
            let base = r * 128u + pair;
            let s = red[base] + red[base + 32u] + red[base + 64u] + red[base + 96u];
            let out_base = r * npad + col0;
            y[out_base] = s.x + b0;
            if (has1) {
                y[out_base + 1u] = s.y + b1;
            }
            r = r + 1u;
        }
    }
}
