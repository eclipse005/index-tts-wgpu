// Conformer relative-position attention without rel_shift:
// score(q,k) = ((q + bias_u) . k + (q + bias_v) . p) / sqrt(hd)
struct P { t: u32, heads: u32, hd: u32, scale: f32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> qu: array<f32>;
@group(0) @binding(2) var<storage, read> qv: array<f32>;
@group(0) @binding(3) var<storage, read> k: array<f32>;
@group(0) @binding(4) var<storage, read> pos: array<f32>;
@group(0) @binding(5) var<storage, read> v: array<f32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;
var<workgroup> scores: array<f32, 1024>;
var<workgroup> red: array<f32, 128>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let head = wg.x;
    let row = wg.y;
    if (head >= p.heads || row >= p.t) { return; }
    let qbase = (row * p.heads + head) * p.hd;
    var key = li;
    loop {
        if (key >= p.t) { break; }
        let kbase = (key * p.heads + head) * p.hd;
        var s = 0.0;
        var d = 0u;
        loop {
            if (d >= p.hd) { break; }
            s = s + qu[qbase + d] * k[kbase + d] + qv[qbase + d] * pos[kbase + d];
            d = d + 1u;
        }
        scores[key] = s * p.scale;
        key = key + 128u;
    }
    workgroupBarrier();
    var m = -1.0e30;
    var i = li;
    loop {
        if (i >= p.t) { break; }
        m = max(m, scores[i]);
        i = i + 128u;
    }
    red[li] = m;
    workgroupBarrier();
    var stride = 64u;
    loop {
        if (stride == 0u) { break; }
        if (li < stride) { red[li] = max(red[li], red[li + stride]); }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let mx = red[0];
    workgroupBarrier();
    var sum = 0.0;
    i = li;
    loop {
        if (i >= p.t) { break; }
        let e = exp(scores[i] - mx);
        scores[i] = e;
        sum = sum + e;
        i = i + 128u;
    }
    red[li] = sum;
    workgroupBarrier();
    stride = 64u;
    loop {
        if (stride == 0u) { break; }
        if (li < stride) { red[li] = red[li] + red[li + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let inv = 1.0 / red[0];
    if (li < p.hd) {
        var acc = 0.0;
        var key2 = 0u;
        loop {
            if (key2 >= p.t) { break; }
            let w = scores[key2] * inv;
            acc = acc + w * v[(key2 * p.heads + head) * p.hd + li];
            key2 = key2 + 1u;
        }
        out[qbase + li] = acc;
    }
}
