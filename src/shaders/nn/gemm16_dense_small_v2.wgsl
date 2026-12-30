// Dispatch (ceil(n/128), ceil(m/64), batch). k,n divisible by four.
// BK8, 8x8 register tile. Pad activation rows by one vector.
override add_residual: bool = false;
struct LinParams { m: u32, n: u32, k: u32, ks: u32, dilation: u32, pad_override: u32 }
@group(0) @binding(0) var<uniform> p: LinParams;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> b: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> y: array<vec4<f32>>;
var<workgroup> a_tile: array<vec4<f32>, 192>;
var<workgroup> w_tile: array<vec4<f32>, 256>;

fn weight(tap: u32, k: u32, col: u32) -> vec4<f32> {
    if k >= p.k || col >= p.n / 4u { return vec4<f32>(0); }
    let bits = w[(tap * p.k + k) * (p.n / 4u) + col];
    return vec4<f32>(unpack2x16float(bits.x), unpack2x16float(bits.y));
}

fn activation(row: u32, c: u32, base: u32) -> vec4<f32> {
    if row >= p.m || c >= p.k / 4u { return vec4<f32>(0); }
    return x[(base + row) * (p.k / 4u) + c];
}

fn store_row(base: u32, row: u32, col: u32, v: vec4<f32>) {
    if row < p.m {
        let idx = (base + row) * (p.n / 4u) + col;
        var value = v;
        if add_residual { value += y[idx]; }
        y[idx] = value;
    }
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let base = wg.z * p.m;
    let row = wg.y * 64u;
    let tx = li % 16u;
    let lane = li / 16u;
    let col = wg.x * 32u + tx;
    var acc0: vec4<f32>;
    var acc1: vec4<f32>;
    var acc2: vec4<f32>;
    var acc3: vec4<f32>;
    var acc4: vec4<f32>;
    var acc5: vec4<f32>;
    var acc6: vec4<f32>;
    var acc7: vec4<f32>;
    var acc8: vec4<f32>;
    var acc9: vec4<f32>;
    var acc10: vec4<f32>;
    var acc11: vec4<f32>;
    var acc12: vec4<f32>;
    var acc13: vec4<f32>;
    var acc14: vec4<f32>;
    var acc15: vec4<f32>;

    let r = row + li / 2u;
    let wc = wg.x * 32u + li % 32u;
    var xr = activation(r, li % 2u, base);
    var wr = weight(0u, li / 32u, wc);
    var wr2 = weight(0u, 4u + li / 32u, wc);
    for (var k = 0u; k < p.k; k += 8u) {
        a_tile[li + li / 2u] = xr;
        w_tile[li] = wr;
        w_tile[li + 128u] = wr2;
        workgroupBarrier();
        if k + 8u < p.k {
            xr = activation(r, k / 4u + 2u + li % 2u, base);
            wr = weight(0u, k + 8u + li / 32u, wc);
            wr2 = weight(0u, k + 12u + li / 32u, wc);
        }
        let ar = lane * 3u;
        {
            let a0 = a_tile[ar + 0u];
            let a1 = a_tile[ar + 24u];
            let a2 = a_tile[ar + 48u];
            let a3 = a_tile[ar + 72u];
            let a4 = a_tile[ar + 96u];
            let a5 = a_tile[ar + 120u];
            let a6 = a_tile[ar + 144u];
            let a7 = a_tile[ar + 168u];
            let b00 = vec4<f32>(w_tile[tx + 0u]);
            acc0 += a0.x * b00;
            acc1 += a1.x * b00;
            acc2 += a2.x * b00;
            acc3 += a3.x * b00;
            acc4 += a4.x * b00;
            acc5 += a5.x * b00;
            acc6 += a6.x * b00;
            acc7 += a7.x * b00;
            let b01 = vec4<f32>(w_tile[tx + 16u]);
            acc8 += a0.x * b01;
            acc9 += a1.x * b01;
            acc10 += a2.x * b01;
            acc11 += a3.x * b01;
            acc12 += a4.x * b01;
            acc13 += a5.x * b01;
            acc14 += a6.x * b01;
            acc15 += a7.x * b01;
            let b10 = vec4<f32>(w_tile[tx + 32u]);
            acc0 += a0.y * b10;
            acc1 += a1.y * b10;
            acc2 += a2.y * b10;
            acc3 += a3.y * b10;
            acc4 += a4.y * b10;
            acc5 += a5.y * b10;
            acc6 += a6.y * b10;
            acc7 += a7.y * b10;
            let b11 = vec4<f32>(w_tile[tx + 48u]);
            acc8 += a0.y * b11;
            acc9 += a1.y * b11;
            acc10 += a2.y * b11;
            acc11 += a3.y * b11;
            acc12 += a4.y * b11;
            acc13 += a5.y * b11;
            acc14 += a6.y * b11;
            acc15 += a7.y * b11;
            let b20 = vec4<f32>(w_tile[tx + 64u]);
            acc0 += a0.z * b20;
            acc1 += a1.z * b20;
            acc2 += a2.z * b20;
            acc3 += a3.z * b20;
            acc4 += a4.z * b20;
            acc5 += a5.z * b20;
            acc6 += a6.z * b20;
            acc7 += a7.z * b20;
            let b21 = vec4<f32>(w_tile[tx + 80u]);
            acc8 += a0.z * b21;
            acc9 += a1.z * b21;
            acc10 += a2.z * b21;
            acc11 += a3.z * b21;
            acc12 += a4.z * b21;
            acc13 += a5.z * b21;
            acc14 += a6.z * b21;
            acc15 += a7.z * b21;
            let b30 = vec4<f32>(w_tile[tx + 96u]);
            acc0 += a0.w * b30;
            acc1 += a1.w * b30;
            acc2 += a2.w * b30;
            acc3 += a3.w * b30;
            acc4 += a4.w * b30;
            acc5 += a5.w * b30;
            acc6 += a6.w * b30;
            acc7 += a7.w * b30;
            let b31 = vec4<f32>(w_tile[tx + 112u]);
            acc8 += a0.w * b31;
            acc9 += a1.w * b31;
            acc10 += a2.w * b31;
            acc11 += a3.w * b31;
            acc12 += a4.w * b31;
            acc13 += a5.w * b31;
            acc14 += a6.w * b31;
            acc15 += a7.w * b31;
        }
        {
            let a0 = a_tile[ar + 1u];
            let a1 = a_tile[ar + 25u];
            let a2 = a_tile[ar + 49u];
            let a3 = a_tile[ar + 73u];
            let a4 = a_tile[ar + 97u];
            let a5 = a_tile[ar + 121u];
            let a6 = a_tile[ar + 145u];
            let a7 = a_tile[ar + 169u];
            let b00 = vec4<f32>(w_tile[tx + 128u]);
            acc0 += a0.x * b00;
            acc1 += a1.x * b00;
            acc2 += a2.x * b00;
            acc3 += a3.x * b00;
            acc4 += a4.x * b00;
            acc5 += a5.x * b00;
            acc6 += a6.x * b00;
            acc7 += a7.x * b00;
            let b01 = vec4<f32>(w_tile[tx + 144u]);
            acc8 += a0.x * b01;
            acc9 += a1.x * b01;
            acc10 += a2.x * b01;
            acc11 += a3.x * b01;
            acc12 += a4.x * b01;
            acc13 += a5.x * b01;
            acc14 += a6.x * b01;
            acc15 += a7.x * b01;
            let b10 = vec4<f32>(w_tile[tx + 160u]);
            acc0 += a0.y * b10;
            acc1 += a1.y * b10;
            acc2 += a2.y * b10;
            acc3 += a3.y * b10;
            acc4 += a4.y * b10;
            acc5 += a5.y * b10;
            acc6 += a6.y * b10;
            acc7 += a7.y * b10;
            let b11 = vec4<f32>(w_tile[tx + 176u]);
            acc8 += a0.y * b11;
            acc9 += a1.y * b11;
            acc10 += a2.y * b11;
            acc11 += a3.y * b11;
            acc12 += a4.y * b11;
            acc13 += a5.y * b11;
            acc14 += a6.y * b11;
            acc15 += a7.y * b11;
            let b20 = vec4<f32>(w_tile[tx + 192u]);
            acc0 += a0.z * b20;
            acc1 += a1.z * b20;
            acc2 += a2.z * b20;
            acc3 += a3.z * b20;
            acc4 += a4.z * b20;
            acc5 += a5.z * b20;
            acc6 += a6.z * b20;
            acc7 += a7.z * b20;
            let b21 = vec4<f32>(w_tile[tx + 208u]);
            acc8 += a0.z * b21;
            acc9 += a1.z * b21;
            acc10 += a2.z * b21;
            acc11 += a3.z * b21;
            acc12 += a4.z * b21;
            acc13 += a5.z * b21;
            acc14 += a6.z * b21;
            acc15 += a7.z * b21;
            let b30 = vec4<f32>(w_tile[tx + 224u]);
            acc0 += a0.w * b30;
            acc1 += a1.w * b30;
            acc2 += a2.w * b30;
            acc3 += a3.w * b30;
            acc4 += a4.w * b30;
            acc5 += a5.w * b30;
            acc6 += a6.w * b30;
            acc7 += a7.w * b30;
            let b31 = vec4<f32>(w_tile[tx + 240u]);
            acc8 += a0.w * b31;
            acc9 += a1.w * b31;
            acc10 += a2.w * b31;
            acc11 += a3.w * b31;
            acc12 += a4.w * b31;
            acc13 += a5.w * b31;
            acc14 += a6.w * b31;
            acc15 += a7.w * b31;
        }
        workgroupBarrier();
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
    if col + 16u < p.n / 4u {
        let out_col = col + 16u;
        let bias = b[out_col];
        store_row(base, row + lane + 0u, out_col, acc8 + bias);
        store_row(base, row + lane + 8u, out_col, acc9 + bias);
        store_row(base, row + lane + 16u, out_col, acc10 + bias);
        store_row(base, row + lane + 24u, out_col, acc11 + bias);
        store_row(base, row + lane + 32u, out_col, acc12 + bias);
        store_row(base, row + lane + 40u, out_col, acc13 + bias);
        store_row(base, row + lane + 48u, out_col, acc14 + bias);
        store_row(base, row + lane + 56u, out_col, acc15 + bias);
    }
}
