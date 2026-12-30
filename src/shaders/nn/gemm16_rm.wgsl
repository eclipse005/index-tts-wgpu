// Row-major packed f16 GEMM: y[m, npad] = x[m, k] @ w[n, k]^T + b[n].
// w is [npad, k/4] vec2<u32> (same buffer backing as vec4<u32> [npad, k/8]),
// k must be a multiple of 8. Dispatch (ceil(n/64), ceil(m/64), 1).
// Workgroup storage: a_tile (4 KiB) + w_tile (4 KiB) = 8 KiB.
override add_residual: bool = false;
struct LinParams { m: u32, n: u32, k: u32, npad2: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> p: LinParams;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

var<workgroup> a_tile: array<vec4<f32>, 256>;
var<workgroup> w_tile: array<vec4<f32>, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
) {
    let row0 = wg.y * 64u;
    let col0 = wg.x * 64u;
    let k4 = p.k / 4u;
    let out_stride = p.npad2 * 2u;

    let ar = li >> 2u;
    let ak = li & 3u;
    let x_row = row0 + ar;
    let w_col = col0 + ar;

    let ty = li >> 4u;
    let tx = li & 15u;

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);

    for (var k0 = 0u; k0 < p.k; k0 += 16u) {
        let kk = k0 / 4u + ak;
        var av = vec4<f32>(0.0);
        var wv = vec4<f32>(0.0);
        if (kk < k4) {
            if (x_row < p.m) {
                av = x[x_row * k4 + kk];
            }
            if (w_col < p.n) {
                let bits = w[w_col * k4 + kk];
                wv = vec4<f32>(unpack2x16float(bits.x), unpack2x16float(bits.y));
            }
        }
        a_tile[li] = av;
        w_tile[li] = wv;
        workgroupBarrier();

        for (var q = 0u; q < 4u; q++) {
            let a0 = a_tile[(ty * 4u + 0u) * 4u + q];
            let a1 = a_tile[(ty * 4u + 1u) * 4u + q];
            let a2 = a_tile[(ty * 4u + 2u) * 4u + q];
            let a3 = a_tile[(ty * 4u + 3u) * 4u + q];
            let w0 = w_tile[(tx * 4u + 0u) * 4u + q];
            let w1 = w_tile[(tx * 4u + 1u) * 4u + q];
            let w2 = w_tile[(tx * 4u + 2u) * 4u + q];
            let w3 = w_tile[(tx * 4u + 3u) * 4u + q];
            acc0 += vec4<f32>(dot(a0, w0), dot(a0, w1), dot(a0, w2), dot(a0, w3));
            acc1 += vec4<f32>(dot(a1, w0), dot(a1, w1), dot(a1, w2), dot(a1, w3));
            acc2 += vec4<f32>(dot(a2, w0), dot(a2, w1), dot(a2, w2), dot(a2, w3));
            acc3 += vec4<f32>(dot(a3, w0), dot(a3, w1), dot(a3, w2), dot(a3, w3));
        }
        workgroupBarrier();
    }

    let c0 = col0 + tx * 4u;
    let r0 = row0 + ty * 4u;
    let accs = array<vec4<f32>, 4>(acc0, acc1, acc2, acc3);
    for (var dr = 0u; dr < 4u; dr++) {
        let r = r0 + dr;
        if (r >= p.m) { continue; }
        let row_acc = accs[dr];
        let row_base = r * out_stride;
        for (var dc = 0u; dc < 4u; dc++) {
            let c = c0 + dc;
            if (c < p.n) {
                let idx = row_base + c;
                let v = row_acc[dc] + b[c];
                if (add_residual) {
                    y[idx] = y[idx] + v;
                } else {
                    y[idx] = v;
                }
            }
        }
    }
}
