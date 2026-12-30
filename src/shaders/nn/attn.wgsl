// Tiled online-softmax multi-head attention (HD <= 64, arbitrary sequence length).
// Supports GQA (kv_heads <= heads), causal masking, key_start, and batch via wg.z.
// Tile: BQ=8, BK=16, HD_MAX=64 -> 10.6 KiB workgroup storage (<= 16 KiB WebGPU limit).
struct P { tq: u32, tk: u32, heads: u32, kv_heads: u32, hd: u32, causal: u32, scale: f32, key_start: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

const BQ: u32 = 8u;
const BK: u32 = 16u;
const HD_MAX: u32 = 64u;
const NEG_INF: f32 = -1.0e30;

var<workgroup> q_tile: array<f32, 512>;  // 8 * 64
var<workgroup> k_tile: array<f32, 1024>; // 16 * 64
var<workgroup> v_tile: array<f32, 1024>; // 16 * 64
var<workgroup> scores: array<f32, 128>;  // 8 * 16
var<workgroup> row_m: array<f32, 8>;
var<workgroup> row_l: array<f32, 8>;
var<workgroup> row_a: array<f32, 8>;

@compute @workgroup_size(128)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
) {
    let head = wg.x;
    let q_start = wg.y * BQ;
    let batch = wg.z;
    if (head >= p.heads || q_start >= p.tq) { return; }

    let group = p.heads / p.kv_heads;
    let kvh = head / group;
    let q_batch_off = batch * p.tq * p.heads * p.hd;
    let kv_batch_off = batch * p.tk * p.kv_heads * p.hd;

    // Load Q[BQ, hd] (512 / 128 = 4 elements per thread).
    var idx = li;
    loop {
        if (idx >= BQ * HD_MAX) { break; }
        let qr = idx / HD_MAX;
        let d = idx % HD_MAX;
        let gr = q_start + qr;
        var val = 0.0;
        if (gr < p.tq && d < p.hd) {
            val = q[q_batch_off + (gr * p.heads + head) * p.hd + d];
        }
        q_tile[idx] = val;
        idx = idx + 128u;
    }
    if (li < BQ) {
        row_m[li] = NEG_INF;
        row_l[li] = 0.0;
        row_a[li] = 0.0;
    }
    workgroupBarrier();

    let q_loc = li / BK; // 0..8
    let lane = li % BK;  // 0..16
    let q_row = q_start + q_loc;
    let d0 = lane * 4u;  // 0, 4, ..., 60
    var o0 = 0.0;
    var o1 = 0.0;
    var o2 = 0.0;
    var o3 = 0.0;

    var k_tile_start = 0u;
    loop {
        if (k_tile_start >= p.tk) { break; }
        if (p.causal != 0u && k_tile_start >= q_start + BQ) { break; }
        if (k_tile_start + BK <= p.key_start) {
            k_tile_start = k_tile_start + BK;
            continue;
        }
        let tile_k = min(BK, p.tk - k_tile_start);

        // Load K and V tiles [BK, HD_MAX] (1024 / 128 = 8 elements per thread).
        var kv_idx = li;
        loop {
            if (kv_idx >= BK * HD_MAX) { break; }
            let kr = kv_idx / HD_MAX;
            let d = kv_idx % HD_MAX;
            let gk = k_tile_start + kr;
            var kv_val = 0.0;
            var vv_val = 0.0;
            if (kr < tile_k && d < p.hd) {
                let base = kv_batch_off + (gk * p.kv_heads + kvh) * p.hd + d;
                kv_val = k[base];
                vv_val = v[base];
            }
            k_tile[kv_idx] = kv_val;
            v_tile[kv_idx] = vv_val;
            kv_idx = kv_idx + 128u;
        }
        workgroupBarrier();

        // One thread computes one (q_loc, lane) score.
        let k_row = k_tile_start + lane;
        var s = NEG_INF;
        if (q_row < p.tq && lane < tile_k && k_row >= p.key_start && (p.causal == 0u || k_row <= q_row)) {
            var dot = 0.0;
            let qb = q_loc * HD_MAX;
            let kb = lane * HD_MAX;
            var d = 0u;
            loop {
                if (d >= p.hd) { break; }
                dot = fma(q_tile[qb + d], k_tile[kb + d], dot);
                d = d + 1u;
            }
            s = dot * p.scale;
        }
        scores[li] = s;
        workgroupBarrier();

        if (lane == 0u) {
            var tmax = NEG_INF;
            let sb = q_loc * BK;
            for (var j = 0u; j < BK; j = j + 1u) {
                tmax = max(tmax, scores[sb + j]);
            }
            if (tmax <= -1.0e29) {
                row_a[q_loc] = 1.0;
            } else {
                let m_prev = row_m[q_loc];
                let m_new = max(m_prev, tmax);
                row_a[q_loc] = select(exp(m_prev - m_new), 0.0, m_prev <= -1.0e29);
                row_m[q_loc] = m_new;
            }
        }
        workgroupBarrier();

        let m_cur = row_m[q_loc];
        let p_ij = select(exp(scores[li] - m_cur), 0.0, scores[li] <= -1.0e29);
        scores[li] = p_ij;
        workgroupBarrier();

        if (lane == 0u) {
            var tsum = 0.0;
            let sb = q_loc * BK;
            for (var j = 0u; j < BK; j = j + 1u) {
                tsum = tsum + scores[sb + j];
            }
            row_l[q_loc] = fma(row_a[q_loc], row_l[q_loc], tsum);
        }

        let a = row_a[q_loc];
        o0 = o0 * a;
        o1 = o1 * a;
        o2 = o2 * a;
        o3 = o3 * a;
        if (d0 < p.hd) {
            let sb = q_loc * BK;
            for (var j = 0u; j < tile_k; j = j + 1u) {
                let w = scores[sb + j];
                let vb = j * HD_MAX + d0;
                o0 = fma(w, v_tile[vb], o0);
                if (d0 + 1u < p.hd) { o1 = fma(w, v_tile[vb + 1u], o1); }
                if (d0 + 2u < p.hd) { o2 = fma(w, v_tile[vb + 2u], o2); }
                if (d0 + 3u < p.hd) { o3 = fma(w, v_tile[vb + 3u], o3); }
            }
        }
        workgroupBarrier();
        k_tile_start = k_tile_start + BK;
    }

    if (q_row < p.tq && d0 < p.hd) {
        let l = row_l[q_loc];
        let inv = select(1.0 / l, 0.0, l == 0.0);
        let ob = q_batch_off + (q_row * p.heads + head) * p.hd + d0;
        out[ob] = o0 * inv;
        if (d0 + 1u < p.hd) { out[ob + 1u] = o1 * inv; }
        if (d0 + 2u < p.hd) { out[ob + 2u] = o2 * inv; }
        if (d0 + 3u < p.hd) { out[ob + 3u] = o3 * inv; }
    }
}
