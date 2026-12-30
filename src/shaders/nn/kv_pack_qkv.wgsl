// Fused split_qkv + f16-pair pack append for K and V caches.
// Reads packed qkv [rows, 3*dim], writes q [rows, dim] (f32), and packs k/v
// into u32 f16-pair rows row_base..row_base+rows of k_cache/v_cache.
// dim must be even (dim2 = dim / 2).
struct P { rows: u32, dim: u32, dim2: u32, row_base: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;
@group(0) @binding(2) var<storage, read_write> q_out: array<f32>;
@group(0) @binding(3) var<storage, read_write> k_cache: array<u32>;
@group(0) @binding(4) var<storage, read_write> v_cache: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = p.rows * p.dim2;
    let i = gid.x;
    if (i >= total) { return; }
    let r = i / p.dim2;
    let c2 = i % p.dim2;
    let c = c2 * 2u;
    let src_row = r * 3u * p.dim;
    let q_idx = r * p.dim + c;
    q_out[q_idx] = qkv[src_row + c];
    q_out[q_idx + 1u] = qkv[src_row + c + 1u];
    let dst_idx = (p.row_base + r) * p.dim2 + c2;
    let k_base = src_row + p.dim + c;
    let v_base = src_row + 2u * p.dim + c;
    k_cache[dst_idx] = pack2x16float(vec2<f32>(qkv[k_base], qkv[k_base + 1u]));
    v_cache[dst_idx] = pack2x16float(vec2<f32>(qkv[v_base], qkv[v_base + 1u]));
}
