// Depthwise Conv1d, symmetric padding, no dilation. x/y [t, c], w [c, ks], b [c].
struct P { t: u32, c: u32, ks: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(64, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ch = gid.x;
    let tt = gid.y;
    if (ch >= p.c || tt >= p.t) { return; }
    var acc = b[ch];
    var k = 0u;
    loop {
        if (k >= p.ks) { break; }
        let src = i32(tt) + i32(k) - i32(p.pad);
        if (src >= 0 && src < i32(p.t)) {
            acc = acc + x[u32(src) * p.c + ch] * w[ch * p.ks + k];
        }
        k = k + 1u;
    }
    y[tt * p.c + ch] = acc;
}
