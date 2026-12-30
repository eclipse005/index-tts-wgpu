struct P { len: u32, eps_bits: u32, pad: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> stats: array<f32>;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
    var s = 0.0;
    var sq = 0.0;
    var i = li;
    loop {
        if (i >= p.len) { break; }
        let v = x[i];
        s = s + v;
        sq = sq + v * v;
        i = i + 256u;
    }
    red[li] = s;
    workgroupBarrier();
    var stride = 128u;
    loop {
        if (stride == 0u) { break; }
        if (li < stride) { red[li] = red[li] + red[li + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let mean = red[0] / f32(p.len);
    workgroupBarrier();
    red[li] = sq;
    workgroupBarrier();
    stride = 128u;
    loop {
        if (stride == 0u) { break; }
        if (li < stride) { red[li] = red[li] + red[li + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let variance = red[0] / f32(p.len) - mean * mean;
    if (li == 0u) {
        stats[0] = mean;
        stats[1] = inverseSqrt(max(variance, 0.0) + bitcast<f32>(p.eps_bits));
    }
}
