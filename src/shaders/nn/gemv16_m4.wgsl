// Batched small-M linear specialized for 2 <= m <= 4 (covers num_beams = 2..=4).
// Halves register pressure and shared memory (4 KiB vs 8 KiB) compared to gemv16_m.
struct P { n: u32, k: u32, npad2: u32, m: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<u32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<vec2<f32>, 128 * 4>;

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

    if (col0 < p.n) {
        var kk = ks;
        loop {
            if (kk >= p.k) { break; }
            let wv = unpack2x16float(w[kk * p.npad2 + wcol]);
            acc0 = fma(vec2<f32>(x[kk]), wv, acc0);
            if (p.m > 1u) { acc1 = fma(vec2<f32>(x[p.k + kk]), wv, acc1); }
            if (p.m > 2u) { acc2 = fma(vec2<f32>(x[2u * p.k + kk]), wv, acc2); }
            if (p.m > 3u) { acc3 = fma(vec2<f32>(x[3u * p.k + kk]), wv, acc3); }
            kk = kk + 4u;
        }
    }
    red[tid] = acc0;
    red[128u + tid] = acc1;
    red[256u + tid] = acc2;
    red[384u + tid] = acc3;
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
