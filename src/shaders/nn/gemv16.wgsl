// y[col] = bias[col] + sum_k x[k] * w16[k, col], m == 1.
// 128 output columns (64 pairs) x 4 K-splits per workgroup.
struct P { n: u32, k: u32, npad2: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<u32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<vec2<f32>, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let pair = tid % 64u;
    let ks = tid / 64u;
    let col0 = wg.x * 128u + pair * 2u;
    let wcol = wg.x * 64u + pair;
    var acc = vec2<f32>(0.0, 0.0);
    if (col0 < p.n) {
        var kk = ks;
        loop {
            if (kk >= p.k) { break; }
            let wv = unpack2x16float(w[kk * p.npad2 + wcol]);
            acc = acc + x[kk] * wv;
            kk = kk + 4u;
        }
    }
    red[tid] = acc;
    workgroupBarrier();
    if (ks == 0u && col0 < p.n) {
        let s = red[pair] + red[64u + pair] + red[128u + pair] + red[192u + pair];
        y[col0] = s.x + b[col0];
        if (col0 + 1u < p.n) {
            y[col0 + 1u] = s.y + b[col0 + 1u];
        }
    }
}
