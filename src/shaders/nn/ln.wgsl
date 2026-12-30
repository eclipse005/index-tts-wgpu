struct P { rows: u32, dim: u32, eps: f32, pad: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<vec2<f32>, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let row = wg.x;
    if (row >= p.rows) { return; }
    let base = row * p.dim;
    var sum = 0.0;
    var sumsq = 0.0;
    var i = li;
    loop {
        if (i >= p.dim) { break; }
        let v = x[base + i];
        sum = sum + v;
        sumsq = sumsq + v * v;
        i = i + 256u;
    }
    red[li] = vec2<f32>(sum, sumsq);
    workgroupBarrier();
    var stride = 128u;
    loop {
        if (stride == 0u) { break; }
        if (li < stride) { red[li] = red[li] + red[li + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let mean = red[0].x / f32(p.dim);
    let variance = red[0].y / f32(p.dim) - mean * mean;
    let inv = inverseSqrt(max(variance, 0.0) + p.eps);
    var j = li;
    loop {
        if (j >= p.dim) { break; }
        let v = (x[base + j] - mean) * inv;
        y[base + j] = v * w[j] + b[j];
        j = j + 256u;
    }
}
