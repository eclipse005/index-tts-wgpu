// Conformer Conv2dSubsampling2 tail: y [h*w, c] -> out [h, c*w] with bias + ReLU.
// 2D dispatch (ceil(w*c/256), h, 1) avoids the 65535 1D workgroup limit on long prompts.
struct P { h: u32, w: u32, c: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> y: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let wc = p.w * p.c;
    let fc = gid.x;
    let t = gid.y;
    if (fc >= wc || t >= p.h) { return; }
    let f = fc % p.w;
    let c = fc / p.w;
    let src = (t * p.w + f) * p.c + c;
    let v = y[src] + bias[c];
    out[t * wc + fc] = max(v, 0.0);
}
