// Transposed f16 W[N,K], K divisible by 8. One 32-lane team per 2 output columns (M = 3).
// Reuses all 3 activation rows across both columns and halves workgroup count.
// Dispatch ceil(N/8) groups. epilogue: 0 = store, 1 = gelu_new, 2 = add_residual (in-place onto y).
override epilogue: u32 = 0u;
struct P { n: u32, k: u32, npad2: u32, m: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> red0: array<vec4<f32>, 128>;
var<workgroup> red1: array<vec4<f32>, 128>;

fn apply_ep(idx: u32, val: f32) {
    if (epilogue == 1u) {
        let inner = 0.7978845608028654 * (val + 0.044715 * val * val * val);
        y[idx] = 0.5 * val * (1.0 + tanh(inner));
    } else if (epilogue == 2u) {
        y[idx] = y[idx] + val;
    } else {
        y[idx] = val;
    }
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let col0 = (wg.x * 4u + tid / 32u) * 2u;
    let col1 = col0 + 1u;
    let split = tid % 32u;
    let stride = p.k / 8u;
    let x1_off = 2u * stride;
    let x2_off = 4u * stride;
    var a0 = vec4<f32>(0.0);
    var a1 = vec4<f32>(0.0);
    let has0 = col0 < p.n;
    let has1 = col1 < p.n;
    if (has0) {
        let r0 = col0 * stride;
        let r1 = col1 * stride;
        for (var i = split; i < stride; i += 32u) {
            let xi = 2u * i;
            let x0a = x[xi];
            let x0b = x[xi + 1u];
            let x1a = x[xi + x1_off];
            let x1b = x[xi + x1_off + 1u];
            let x2a = x[xi + x2_off];
            let x2b = x[xi + x2_off + 1u];

            let v0 = w[r0 + i];
            let lo0 = vec4<f32>(unpack2x16float(v0.x), unpack2x16float(v0.y));
            let hi0 = vec4<f32>(unpack2x16float(v0.z), unpack2x16float(v0.w));
            a0.x += dot(x0a, lo0) + dot(x0b, hi0);
            a0.y += dot(x1a, lo0) + dot(x1b, hi0);
            a0.z += dot(x2a, lo0) + dot(x2b, hi0);

            if (has1) {
                let v1 = w[r1 + i];
                let lo1 = vec4<f32>(unpack2x16float(v1.x), unpack2x16float(v1.y));
                let hi1 = vec4<f32>(unpack2x16float(v1.z), unpack2x16float(v1.w));
                a1.x += dot(x0a, lo1) + dot(x0b, hi1);
                a1.y += dot(x1a, lo1) + dot(x1b, hi1);
                a1.z += dot(x2a, lo1) + dot(x2b, hi1);
            }
        }
    }

    // Reduce the 32 partial sums.
    red0[tid] = a0;
    red1[tid] = a1;
    workgroupBarrier();
    if (split == 0u && has0) {
        for (var j = 1u; j < 32u; j++) {
            a0 += red0[tid + j];
            a1 += red1[tid + j];
        }
        let b0 = b[col0];
        for (var r = 0u; r < 3u; r++) {
            apply_ep(r * 2u * p.npad2 + col0, a0[r] + b0);
        }
        if (has1) {
            let b1 = b[col1];
            for (var r = 0u; r < 3u; r++) {
                apply_ep(r * 2u * p.npad2 + col1, a1[r] + b1);
            }
        }
    }
}
