// y[r, c] = mod_w[c] * (rmsnorm(x[r], norm_w)[c]) + mod_b[c]
// mod buffer holds [batch, 2*dim]; mod_row selects the batch entry.
struct P { rows: u32, dim: u32, eps_bits: u32, mod_row: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> norm_w: array<f32>;
@group(0) @binding(3) var<storage, read> modbuf: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let row = wg.x;
    if (row >= p.rows) { return; }
    let eps = bitcast<f32>(p.eps_bits);
    let base = row * p.dim;
    var sumsq = 0.0;
    var i = li;
    loop {
        if (i >= p.dim) { break; }
        let v = x[base + i];
        sumsq = sumsq + v * v;
        i = i + 256u;
    }
    red[li] = sumsq;
    workgroupBarrier();
    var stride = 128u;
    loop {
        if (stride == 0u) { break; }
        if (li < stride) { red[li] = red[li] + red[li + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let inv = inverseSqrt(red[0] / f32(p.dim) + eps);
    let mbase = p.mod_row * 2u * p.dim;
    var j = li;
    loop {
        if (j >= p.dim) { break; }
        let n = x[base + j] * inv * norm_w[j];
        y[base + j] = modbuf[mbase + j] * n + modbuf[mbase + p.dim + j];
        j = j + 256u;
    }
}
