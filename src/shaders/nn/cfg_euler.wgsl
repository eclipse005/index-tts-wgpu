// In-place CFM Euler (+ optional CFG) update reading suffix-pruned estimator output:
//   x[i] = 0                                                              if i < prompt_elems
//   x[i] = x[i] + dt * ((1 + cfg) * out[i - off] - cfg * out[n + i - off]) if cfg > 0
//   x[i] = x[i] + dt * out[i - off]                                       otherwise
// Where `off = wn_start * 80`, `n = (t - wn_start) * 80`. When `wn_start == 0`, matches full Euler.
struct P { total: u32, prompt_elems: u32, dt: f32, cfg_rate: f32, out_off: u32, out_stride: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> out_cat: array<f32>;
@group(0) @binding(2) var<storage, read_write> x: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.total) { return; }
    if (i < p.prompt_elems) {
        x[i] = 0.0;
        return;
    }
    let oi = i - p.out_off;
    var v = out_cat[oi];
    if (p.cfg_rate > 0.0) {
        v = (1.0 + p.cfg_rate) * v - p.cfg_rate * out_cat[p.out_stride + oi];
    }
    x[i] = x[i] + p.dt * v;
}
