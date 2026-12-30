// Lin16 f16 W[K,npad]. Eight adjacent pairs per K split, 32 splits.
// Dispatch ceil(N/16) groups. M = 1, last uniform word ignored.
struct P { n: u32, k: u32, npad2: u32, m: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<u32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<vec2<f32>, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let pair = wg.x * 8u + tid % 8u;
    let col = pair * 2u;
    let split = tid / 8u;
    var a0 = vec2<f32>(0.0);
    if (col < p.n) {
        // Issue four independent weight reads before using the first result.
        var i = split;
        for (; i + 96u < p.k; i += 128u) {
            let v0 = unpack2x16float(w[(i + 0u) * p.npad2 + pair]);
            let v1 = unpack2x16float(w[(i + 32u) * p.npad2 + pair]);
            let v2 = unpack2x16float(w[(i + 64u) * p.npad2 + pair]);
            let v3 = unpack2x16float(w[(i + 96u) * p.npad2 + pair]);
            a0 += x[i + 0u] * v0;
            a0 += x[i + 32u] * v1;
            a0 += x[i + 64u] * v2;
            a0 += x[i + 96u] * v3;
        }
        for (; i < p.k; i += 32u) {
            let v = unpack2x16float(w[i * p.npad2 + pair]);
            a0 += x[i] * v;
        }
    }

    // Reduce the 32 partial sums.
    red[0u + tid] = a0;
    workgroupBarrier();
    if (split == 0u && col < p.n) {
        for (var r = 0u; r < 1u; r++) {
            let base = r * 256u + tid;
            var sum = red[base];
            for (var j = 1u; j < 32u; j++) {
                sum += red[base + j * 8u];
            }
            let out = r * 2u * p.npad2 + col;
            y[out] = sum.x + b[col];
            if (col + 1u < p.n) { y[out + 1u] = sum.y + b[col + 1u]; }
        }
    }
}
