// Transposed f16 W[N,K], K divisible by 8. One 32-lane team per column.
// Dispatch ceil(N/4) groups. M = 1..4 (fixed_m = 3 specializes beam=3 unrolled).
// epilogue: 0 = store, 1 = gelu_new, 2 = add_residual (in-place onto y).
override epilogue: u32 = 0u;
override fixed_m: u32 = 0u;
struct P { n: u32, k: u32, npad2: u32, m: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<vec4<f32>, 128>;

fn dot8(i: u32, lo: vec4<f32>, hi: vec4<f32>) -> f32 {
    return dot(x[i], lo) + dot(x[i + 1u], hi);
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let col = wg.x * 4u + tid / 32u;
    let split = tid % 32u;
    let stride = p.k / 8u;
    var a0 = vec4<f32>(0.0);
    if (col < p.n) {
        let row_base = col * stride;
        if (fixed_m == 3u) {
            let x1_off = 2u * stride;
            let x2_off = 4u * stride;
            for (var i = split; i < stride; i += 32u) {
                let v = w[row_base + i];
                let lo = vec4<f32>(unpack2x16float(v.x), unpack2x16float(v.y));
                let hi = vec4<f32>(unpack2x16float(v.z), unpack2x16float(v.w));
                let xi = 2u * i;
                a0.x += dot8(xi, lo, hi);
                a0.y += dot8(xi + x1_off, lo, hi);
                a0.z += dot8(xi + x2_off, lo, hi);
            }
        } else {
            for (var i = split; i < stride; i += 32u) {
                let v = w[row_base + i];
                let lo = vec4<f32>(unpack2x16float(v.x), unpack2x16float(v.y));
                let hi = vec4<f32>(unpack2x16float(v.z), unpack2x16float(v.w));
                a0.x += dot8(2u * i, lo, hi);
                if (p.m > 1u) { a0.y += dot8(2u * (i + stride), lo, hi); }
                if (p.m > 2u) { a0.z += dot8(2u * (i + 2u * stride), lo, hi); }
                if (p.m > 3u) { a0.w += dot8(2u * (i + 3u * stride), lo, hi); }
            }
        }
    }

    // Reduce the 32 partial sums.
    red[0u + tid] = a0;
    workgroupBarrier();
    if (split == 0u && col < p.n) {
        for (var j = 1u; j < 32u; j++) {
            a0 += red[tid + j];
        }
        let rows = select(p.m, 3u, fixed_m == 3u);
        for (var r = 0u; r < rows; r++) {
            let out = r * 2u * p.npad2 + col;
            let v = a0[r] + b[col];
            if (epilogue == 1u) {
                let inner = 0.7978845608028654 * (v + 0.044715 * v * v * v);
                y[out] = 0.5 * v * (1.0 + tanh(inner));
            } else if (epilogue == 2u) {
                y[out] = y[out] + v;
            } else {
                y[out] = v;
            }
        }
    }
}
