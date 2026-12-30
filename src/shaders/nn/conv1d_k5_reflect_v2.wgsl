// Dispatch (ceil(n/128), ceil(m/64), batch). k,n divisible by four.
// BK16, reuse a 4-row halo over all five taps, prefetch next tap.
override add_residual: bool = false;
struct LinParams { m: u32, n: u32, k: u32, ks: u32, dilation: u32, pad_override: u32 }
@group(0) @binding(0) var<uniform> p: LinParams;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> b: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> y: array<vec4<f32>>;
var<workgroup> a_tile: array<vec4<f32>, 272>;
var<workgroup> w_tile: array<vec4<f32>, 512>;

fn weight(tap: u32, k: u32, col: u32) -> vec4<f32> {
    if k >= p.k || col >= p.n / 4u { return vec4<f32>(0); }
    let bits = w[(tap * p.k + k) * (p.n / 4u) + col];
    return vec4<f32>(unpack2x16float(bits.x), unpack2x16float(bits.y));
}

fn activation(row: u32, c: u32, base: u32) -> vec4<f32> {
    if row >= p.m || c >= p.k / 4u { return vec4<f32>(0); }
    return x[(base + row) * (p.k / 4u) + c];
}

fn mirror(i: i32) -> u32 {
    let last = i32(p.m) - 1;
    return u32(clamp(select(abs(i), 2 * last - i, i > last), 0, last));
}
fn store_row(base: u32, row: u32, col: u32, v: vec4<f32>) {
    if row < p.m {
        let idx = (base + row) * (p.n / 4u) + col;
        var value = v;
        if add_residual { value += y[idx]; }
        y[idx] = value;
    }
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let base = wg.z * p.m;
    let row = wg.y * 64u;
    let tx = li % 32u;
    let lane = li / 32u;
    let col = wg.x * 32u + tx;
    var acc0: vec4<f32>;
    var acc1: vec4<f32>;
    var acc2: vec4<f32>;
    var acc3: vec4<f32>;
    var acc4: vec4<f32>;
    var acc5: vec4<f32>;
    var acc6: vec4<f32>;
    var acc7: vec4<f32>;

    let r = mirror(i32(row + li / 4u) - 2);
    let halo = mirror(i32(row + li / 4u) + 62);
    for (var k = 0u; k < p.k; k += 16u) {
        let ch = k / 4u + li % 4u;
        a_tile[li] = activation(r, ch, base);
        if li < 16u { a_tile[256u + li] = activation(halo, ch, base); }
        var w0 = weight(0u, k + lane, col);
        var w1 = weight(0u, k + lane + 8u, col);
        for (var tap = 0u; tap < 5u; tap++) {
            w_tile[li] = w0;
            w_tile[li + 256u] = w1;
            workgroupBarrier();
            if tap < 4u {
                w0 = weight(tap + 1u, k + lane, col);
                w1 = weight(tap + 1u, k + lane + 8u, col);
            }
            let ar = (lane + tap) * 4u;
            {
                let a0 = a_tile[ar + 0u];
                let a1 = a_tile[ar + 32u];
                let a2 = a_tile[ar + 64u];
                let a3 = a_tile[ar + 96u];
                let a4 = a_tile[ar + 128u];
                let a5 = a_tile[ar + 160u];
                let a6 = a_tile[ar + 192u];
                let a7 = a_tile[ar + 224u];
                let b00 = vec4<f32>(w_tile[tx + 0u]);
                acc0 += a0.x * b00;
                acc1 += a1.x * b00;
                acc2 += a2.x * b00;
                acc3 += a3.x * b00;
                acc4 += a4.x * b00;
                acc5 += a5.x * b00;
                acc6 += a6.x * b00;
                acc7 += a7.x * b00;
                let b10 = vec4<f32>(w_tile[tx + 32u]);
                acc0 += a0.y * b10;
                acc1 += a1.y * b10;
                acc2 += a2.y * b10;
                acc3 += a3.y * b10;
                acc4 += a4.y * b10;
                acc5 += a5.y * b10;
                acc6 += a6.y * b10;
                acc7 += a7.y * b10;
                let b20 = vec4<f32>(w_tile[tx + 64u]);
                acc0 += a0.z * b20;
                acc1 += a1.z * b20;
                acc2 += a2.z * b20;
                acc3 += a3.z * b20;
                acc4 += a4.z * b20;
                acc5 += a5.z * b20;
                acc6 += a6.z * b20;
                acc7 += a7.z * b20;
                let b30 = vec4<f32>(w_tile[tx + 96u]);
                acc0 += a0.w * b30;
                acc1 += a1.w * b30;
                acc2 += a2.w * b30;
                acc3 += a3.w * b30;
                acc4 += a4.w * b30;
                acc5 += a5.w * b30;
                acc6 += a6.w * b30;
                acc7 += a7.w * b30;
            }
            {
                let a0 = a_tile[ar + 1u];
                let a1 = a_tile[ar + 33u];
                let a2 = a_tile[ar + 65u];
                let a3 = a_tile[ar + 97u];
                let a4 = a_tile[ar + 129u];
                let a5 = a_tile[ar + 161u];
                let a6 = a_tile[ar + 193u];
                let a7 = a_tile[ar + 225u];
                let b00 = vec4<f32>(w_tile[tx + 128u]);
                acc0 += a0.x * b00;
                acc1 += a1.x * b00;
                acc2 += a2.x * b00;
                acc3 += a3.x * b00;
                acc4 += a4.x * b00;
                acc5 += a5.x * b00;
                acc6 += a6.x * b00;
                acc7 += a7.x * b00;
                let b10 = vec4<f32>(w_tile[tx + 160u]);
                acc0 += a0.y * b10;
                acc1 += a1.y * b10;
                acc2 += a2.y * b10;
                acc3 += a3.y * b10;
                acc4 += a4.y * b10;
                acc5 += a5.y * b10;
                acc6 += a6.y * b10;
                acc7 += a7.y * b10;
                let b20 = vec4<f32>(w_tile[tx + 192u]);
                acc0 += a0.z * b20;
                acc1 += a1.z * b20;
                acc2 += a2.z * b20;
                acc3 += a3.z * b20;
                acc4 += a4.z * b20;
                acc5 += a5.z * b20;
                acc6 += a6.z * b20;
                acc7 += a7.z * b20;
                let b30 = vec4<f32>(w_tile[tx + 224u]);
                acc0 += a0.w * b30;
                acc1 += a1.w * b30;
                acc2 += a2.w * b30;
                acc3 += a3.w * b30;
                acc4 += a4.w * b30;
                acc5 += a5.w * b30;
                acc6 += a6.w * b30;
                acc7 += a7.w * b30;
            }
            {
                let a0 = a_tile[ar + 2u];
                let a1 = a_tile[ar + 34u];
                let a2 = a_tile[ar + 66u];
                let a3 = a_tile[ar + 98u];
                let a4 = a_tile[ar + 130u];
                let a5 = a_tile[ar + 162u];
                let a6 = a_tile[ar + 194u];
                let a7 = a_tile[ar + 226u];
                let b00 = vec4<f32>(w_tile[tx + 256u]);
                acc0 += a0.x * b00;
                acc1 += a1.x * b00;
                acc2 += a2.x * b00;
                acc3 += a3.x * b00;
                acc4 += a4.x * b00;
                acc5 += a5.x * b00;
                acc6 += a6.x * b00;
                acc7 += a7.x * b00;
                let b10 = vec4<f32>(w_tile[tx + 288u]);
                acc0 += a0.y * b10;
                acc1 += a1.y * b10;
                acc2 += a2.y * b10;
                acc3 += a3.y * b10;
                acc4 += a4.y * b10;
                acc5 += a5.y * b10;
                acc6 += a6.y * b10;
                acc7 += a7.y * b10;
                let b20 = vec4<f32>(w_tile[tx + 320u]);
                acc0 += a0.z * b20;
                acc1 += a1.z * b20;
                acc2 += a2.z * b20;
                acc3 += a3.z * b20;
                acc4 += a4.z * b20;
                acc5 += a5.z * b20;
                acc6 += a6.z * b20;
                acc7 += a7.z * b20;
                let b30 = vec4<f32>(w_tile[tx + 352u]);
                acc0 += a0.w * b30;
                acc1 += a1.w * b30;
                acc2 += a2.w * b30;
                acc3 += a3.w * b30;
                acc4 += a4.w * b30;
                acc5 += a5.w * b30;
                acc6 += a6.w * b30;
                acc7 += a7.w * b30;
            }
            {
                let a0 = a_tile[ar + 3u];
                let a1 = a_tile[ar + 35u];
                let a2 = a_tile[ar + 67u];
                let a3 = a_tile[ar + 99u];
                let a4 = a_tile[ar + 131u];
                let a5 = a_tile[ar + 163u];
                let a6 = a_tile[ar + 195u];
                let a7 = a_tile[ar + 227u];
                let b00 = vec4<f32>(w_tile[tx + 384u]);
                acc0 += a0.x * b00;
                acc1 += a1.x * b00;
                acc2 += a2.x * b00;
                acc3 += a3.x * b00;
                acc4 += a4.x * b00;
                acc5 += a5.x * b00;
                acc6 += a6.x * b00;
                acc7 += a7.x * b00;
                let b10 = vec4<f32>(w_tile[tx + 416u]);
                acc0 += a0.y * b10;
                acc1 += a1.y * b10;
                acc2 += a2.y * b10;
                acc3 += a3.y * b10;
                acc4 += a4.y * b10;
                acc5 += a5.y * b10;
                acc6 += a6.y * b10;
                acc7 += a7.y * b10;
                let b20 = vec4<f32>(w_tile[tx + 448u]);
                acc0 += a0.z * b20;
                acc1 += a1.z * b20;
                acc2 += a2.z * b20;
                acc3 += a3.z * b20;
                acc4 += a4.z * b20;
                acc5 += a5.z * b20;
                acc6 += a6.z * b20;
                acc7 += a7.z * b20;
                let b30 = vec4<f32>(w_tile[tx + 480u]);
                acc0 += a0.w * b30;
                acc1 += a1.w * b30;
                acc2 += a2.w * b30;
                acc3 += a3.w * b30;
                acc4 += a4.w * b30;
                acc5 += a5.w * b30;
                acc6 += a6.w * b30;
                acc7 += a7.w * b30;
            }
            workgroupBarrier();
        }
    }
    if col + 0u < p.n / 4u {
        let out_col = col + 0u;
        let bias = b[out_col];
        store_row(base, row + lane + 0u, out_col, acc0 + bias);
        store_row(base, row + lane + 8u, out_col, acc1 + bias);
        store_row(base, row + lane + 16u, out_col, acc2 + bias);
        store_row(base, row + lane + 24u, out_col, acc3 + bias);
        store_row(base, row + lane + 32u, out_col, acc4 + bias);
        store_row(base, row + lane + 40u, out_col, acc5 + bias);
        store_row(base, row + lane + 48u, out_col, acc6 + bias);
        store_row(base, row + lane + 56u, out_col, acc7 + bias);
    }
}
