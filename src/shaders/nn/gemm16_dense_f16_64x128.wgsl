enable f16;
// Keep shared weights in native half precision. Widen before FP32 arithmetic.
// Dense [batch,m,k] * packed w[k,n/4]. Last three uniform fields unused.
// Dispatch (ceil(n/128), ceil(m/64), batch).
// k and n must be multiples of four. Each lane computes eight interleaved rows.
override add_residual: bool = false;
struct LinParams { m: u32, n: u32, k: u32, ks: u32, dilation: u32, pad_override: u32 }
@group(0) @binding(0) var<uniform> p: LinParams;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read> b: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> y: array<vec4<f32>>;

// Pad each 16-channel row with one vec4 to shift successive bank indices.
var<workgroup> a_tile: array<vec4<f32>, 320>;
var<workgroup> w_tile: array<vec4<f16>, 512>;

fn weight(row: u32, col: u32) -> vec4<f16> {
    if row >= p.k || col >= p.n / 4u { return vec4<f16>(0.0h); }
    return w[row * (p.n / 4u) + col];
}

fn activation(row: u32, channel4: u32, base: u32) -> vec4<f32> {
    if row >= p.m || channel4 >= p.k / 4u { return vec4<f32>(0.0); }
    return x[(base + row) * (p.k / 4u) + channel4];
}

fn store_row(row: u32, col: u32, base: u32, value: vec4<f32>) {
    if row < p.m {
        let idx = (base + row) * (p.n / 4u) + col;
        var v = value;
        if add_residual { v += y[idx]; }
        y[idx] = v;
    }
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let base_row = wg.z * p.m;
    let row0 = wg.y * 64u;
    let tx = li % 32u;
    let lane = li / 32u;
    let col = wg.x * 32u + tx;
    let ch = li % 4u;
    let row1 = row0 + li / 4u + 0u;
    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);
    var acc4 = vec4<f32>(0.0);
    var acc5 = vec4<f32>(0.0);
    var acc6 = vec4<f32>(0.0);
    var acc7 = vec4<f32>(0.0);

    // Prefetch the next block into registers while consuming the shared tile.
    var xr0 = activation(row1, ch, base_row);
    var wr0 = weight(lane + 0u, col);
    var wr1 = weight(lane + 8u, col);
    for (var k = 0u; k < p.k; k += 16u) {
        a_tile[li + li / 4u] = xr0;
        w_tile[li + 0u] = wr0;
        w_tile[li + 256u] = wr1;
        workgroupBarrier();
        if k + 16u < p.k {
            xr0 = activation(row1, k / 4u + 4u + ch, base_row);
            wr0 = weight(k + 16u + lane, col);
            wr1 = weight(k + 24u + lane, col);
        }
        let ar = lane;
        {
            let a0 = a_tile[ar * 5u + 0u];
            let a1 = a_tile[ar * 5u + 40u];
            let a2 = a_tile[ar * 5u + 80u];
            let a3 = a_tile[ar * 5u + 120u];
            let a4 = a_tile[ar * 5u + 160u];
            let a5 = a_tile[ar * 5u + 200u];
            let a6 = a_tile[ar * 5u + 240u];
            let a7 = a_tile[ar * 5u + 280u];
            let w0 = vec4<f32>(w_tile[tx + 0u]);
            acc0 += a0.x * w0;
            acc1 += a1.x * w0;
            acc2 += a2.x * w0;
            acc3 += a3.x * w0;
            acc4 += a4.x * w0;
            acc5 += a5.x * w0;
            acc6 += a6.x * w0;
            acc7 += a7.x * w0;
            let w1 = vec4<f32>(w_tile[tx + 32u]);
            acc0 += a0.y * w1;
            acc1 += a1.y * w1;
            acc2 += a2.y * w1;
            acc3 += a3.y * w1;
            acc4 += a4.y * w1;
            acc5 += a5.y * w1;
            acc6 += a6.y * w1;
            acc7 += a7.y * w1;
            let w2 = vec4<f32>(w_tile[tx + 64u]);
            acc0 += a0.z * w2;
            acc1 += a1.z * w2;
            acc2 += a2.z * w2;
            acc3 += a3.z * w2;
            acc4 += a4.z * w2;
            acc5 += a5.z * w2;
            acc6 += a6.z * w2;
            acc7 += a7.z * w2;
            let w3 = vec4<f32>(w_tile[tx + 96u]);
            acc0 += a0.w * w3;
            acc1 += a1.w * w3;
            acc2 += a2.w * w3;
            acc3 += a3.w * w3;
            acc4 += a4.w * w3;
            acc5 += a5.w * w3;
            acc6 += a6.w * w3;
            acc7 += a7.w * w3;
        }
        {
            let a0 = a_tile[ar * 5u + 1u];
            let a1 = a_tile[ar * 5u + 41u];
            let a2 = a_tile[ar * 5u + 81u];
            let a3 = a_tile[ar * 5u + 121u];
            let a4 = a_tile[ar * 5u + 161u];
            let a5 = a_tile[ar * 5u + 201u];
            let a6 = a_tile[ar * 5u + 241u];
            let a7 = a_tile[ar * 5u + 281u];
            let w0 = vec4<f32>(w_tile[tx + 128u]);
            acc0 += a0.x * w0;
            acc1 += a1.x * w0;
            acc2 += a2.x * w0;
            acc3 += a3.x * w0;
            acc4 += a4.x * w0;
            acc5 += a5.x * w0;
            acc6 += a6.x * w0;
            acc7 += a7.x * w0;
            let w1 = vec4<f32>(w_tile[tx + 160u]);
            acc0 += a0.y * w1;
            acc1 += a1.y * w1;
            acc2 += a2.y * w1;
            acc3 += a3.y * w1;
            acc4 += a4.y * w1;
            acc5 += a5.y * w1;
            acc6 += a6.y * w1;
            acc7 += a7.y * w1;
            let w2 = vec4<f32>(w_tile[tx + 192u]);
            acc0 += a0.z * w2;
            acc1 += a1.z * w2;
            acc2 += a2.z * w2;
            acc3 += a3.z * w2;
            acc4 += a4.z * w2;
            acc5 += a5.z * w2;
            acc6 += a6.z * w2;
            acc7 += a7.z * w2;
            let w3 = vec4<f32>(w_tile[tx + 224u]);
            acc0 += a0.w * w3;
            acc1 += a1.w * w3;
            acc2 += a2.w * w3;
            acc3 += a3.w * w3;
            acc4 += a4.w * w3;
            acc5 += a5.w * w3;
            acc6 += a6.w * w3;
            acc7 += a7.w * w3;
        }
        {
            let a0 = a_tile[ar * 5u + 2u];
            let a1 = a_tile[ar * 5u + 42u];
            let a2 = a_tile[ar * 5u + 82u];
            let a3 = a_tile[ar * 5u + 122u];
            let a4 = a_tile[ar * 5u + 162u];
            let a5 = a_tile[ar * 5u + 202u];
            let a6 = a_tile[ar * 5u + 242u];
            let a7 = a_tile[ar * 5u + 282u];
            let w0 = vec4<f32>(w_tile[tx + 256u]);
            acc0 += a0.x * w0;
            acc1 += a1.x * w0;
            acc2 += a2.x * w0;
            acc3 += a3.x * w0;
            acc4 += a4.x * w0;
            acc5 += a5.x * w0;
            acc6 += a6.x * w0;
            acc7 += a7.x * w0;
            let w1 = vec4<f32>(w_tile[tx + 288u]);
            acc0 += a0.y * w1;
            acc1 += a1.y * w1;
            acc2 += a2.y * w1;
            acc3 += a3.y * w1;
            acc4 += a4.y * w1;
            acc5 += a5.y * w1;
            acc6 += a6.y * w1;
            acc7 += a7.y * w1;
            let w2 = vec4<f32>(w_tile[tx + 320u]);
            acc0 += a0.z * w2;
            acc1 += a1.z * w2;
            acc2 += a2.z * w2;
            acc3 += a3.z * w2;
            acc4 += a4.z * w2;
            acc5 += a5.z * w2;
            acc6 += a6.z * w2;
            acc7 += a7.z * w2;
            let w3 = vec4<f32>(w_tile[tx + 352u]);
            acc0 += a0.w * w3;
            acc1 += a1.w * w3;
            acc2 += a2.w * w3;
            acc3 += a3.w * w3;
            acc4 += a4.w * w3;
            acc5 += a5.w * w3;
            acc6 += a6.w * w3;
            acc7 += a7.w * w3;
        }
        {
            let a0 = a_tile[ar * 5u + 3u];
            let a1 = a_tile[ar * 5u + 43u];
            let a2 = a_tile[ar * 5u + 83u];
            let a3 = a_tile[ar * 5u + 123u];
            let a4 = a_tile[ar * 5u + 163u];
            let a5 = a_tile[ar * 5u + 203u];
            let a6 = a_tile[ar * 5u + 243u];
            let a7 = a_tile[ar * 5u + 283u];
            let w0 = vec4<f32>(w_tile[tx + 384u]);
            acc0 += a0.x * w0;
            acc1 += a1.x * w0;
            acc2 += a2.x * w0;
            acc3 += a3.x * w0;
            acc4 += a4.x * w0;
            acc5 += a5.x * w0;
            acc6 += a6.x * w0;
            acc7 += a7.x * w0;
            let w1 = vec4<f32>(w_tile[tx + 416u]);
            acc0 += a0.y * w1;
            acc1 += a1.y * w1;
            acc2 += a2.y * w1;
            acc3 += a3.y * w1;
            acc4 += a4.y * w1;
            acc5 += a5.y * w1;
            acc6 += a6.y * w1;
            acc7 += a7.y * w1;
            let w2 = vec4<f32>(w_tile[tx + 448u]);
            acc0 += a0.z * w2;
            acc1 += a1.z * w2;
            acc2 += a2.z * w2;
            acc3 += a3.z * w2;
            acc4 += a4.z * w2;
            acc5 += a5.z * w2;
            acc6 += a6.z * w2;
            acc7 += a7.z * w2;
            let w3 = vec4<f32>(w_tile[tx + 480u]);
            acc0 += a0.w * w3;
            acc1 += a1.w * w3;
            acc2 += a2.w * w3;
            acc3 += a3.w * w3;
            acc4 += a4.w * w3;
            acc5 += a5.w * w3;
            acc6 += a6.w * w3;
            acc7 += a7.w * w3;
        }
        workgroupBarrier();
    }
    if col < p.n / 4u {
        let bias = b[col];
        store_row(row0 + lane + 0u, col, base_row, acc0 + bias);
        store_row(row0 + lane + 8u, col, base_row, acc1 + bias);
        store_row(row0 + lane + 16u, col, base_row, acc2 + bias);
        store_row(row0 + lane + 24u, col, base_row, acc3 + bias);
        store_row(row0 + lane + 32u, col, base_row, acc4 + bias);
        store_row(row0 + lane + 40u, col, base_row, acc5 + bias);
        store_row(row0 + lane + 48u, col, base_row, acc6 + bias);
        store_row(row0 + lane + 56u, col, base_row, acc7 + bias);
    }
}
