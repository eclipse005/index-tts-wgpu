// Transposed f16 W[N,K], K divisible by 8. One 32-lane team per column.
// Dispatch ceil(N/4) groups. M = 1, last uniform word ignored.
// epilogue: 0 = store, 1 = gelu_new, 2 = add_residual (in-place onto y).
override epilogue: u32 = 0u;
struct P { n: u32, k: u32, npad2: u32, m: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 128>;

fn dot8(i: u32, lo: vec4<f32>, hi: vec4<f32>) -> f32 {
    return dot(x[i], lo) + dot(x[i + 1u], hi);
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let col = wg.x * 4u + tid / 32u;
    let split = tid % 32u;
    let stride = p.k / 8u;
    var a0 = f32(0.0);
    if (col < p.n) {
        for (var i = split; i < stride; i += 32u) {
            let v = w[col * stride + i];
            let lo = vec4<f32>(unpack2x16float(v.x), unpack2x16float(v.y));
            let hi = vec4<f32>(unpack2x16float(v.z), unpack2x16float(v.w));
            a0 += dot8(2u * i, lo, hi);
        }
    }

    // Reduce the 32 partial sums.
    red[0u + tid] = a0;
    workgroupBarrier();
    if (split == 0u && col < p.n) {
        for (var j = 1u; j < 32u; j++) {
            a0 += red[tid + j];
        }
        let v = a0 + b[col];
        if (epilogue == 1u) {
            let inner = 0.7978845608028654 * (v + 0.044715 * v * v * v);
            y[col] = 0.5 * v * (1.0 + tanh(inner));
        } else if (epilogue == 2u) {
            y[col] = y[col] + v;
        } else {
            y[col] = v;
        }
    }
}
