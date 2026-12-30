// Single-query online-softmax attention over a KV cache:
// q [heads*hd], k/v cache [max_len, kv_heads*hd], HD <= 128, arbitrary sequence length.
// Uses only 1.5 KiB workgroup storage (down from 12 KiB) with no key-length ceiling.
struct P { max_len: u32, len: u32, heads: u32, hd: u32, scale: f32, key_start: u32, kv_heads: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

const NEG_INF: f32 = -1.0e30;
var<workgroup> qs: array<f32, 128>;
var<workgroup> scores: array<f32, 128>;
var<workgroup> red_max: array<f32, 128>;
var<workgroup> red_sum: array<f32, 128>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let head = wg.x;
    if (head >= p.heads) { return; }
    let kv_heads = select(p.kv_heads, p.heads, p.kv_heads == 0u);
    let kvh = head / (p.heads / kv_heads);
    let qbase = head * p.hd;
    let kv_stride = kv_heads * p.hd;
    let kv_off = kvh * p.hd;

    if (li < p.hd) {
        qs[li] = q[qbase + li];
    }
    workgroupBarrier();

    var m_prev = NEG_INF;
    var l_acc = 0.0;
    var o_acc = 0.0;

    var base_key = p.key_start;
    loop {
        if (base_key >= p.len) { break; }
        let tile_len = min(128u, p.len - base_key);
        let key = base_key + li;
        var s = NEG_INF;
        if (li < tile_len) {
            let kbase = key * kv_stride + kv_off;
            var dot = 0.0;
            var d = 0u;
            loop {
                if (d >= p.hd) { break; }
                dot = fma(qs[d], k[kbase + d], dot);
                d = d + 1u;
            }
            s = dot * p.scale;
        }
        scores[li] = s;
        red_max[li] = s;
        workgroupBarrier();

        var stride = 64u;
        loop {
            if (stride == 0u) { break; }
            if (li < stride) { red_max[li] = max(red_max[li], red_max[li + stride]); }
            workgroupBarrier();
            stride = stride >> 1u;
        }
        let tmax = red_max[0];
        let m_new = max(m_prev, tmax);
        let alpha = select(exp(m_prev - m_new), 0.0, m_prev <= -1.0e29);
        let w = select(exp(scores[li] - m_new), 0.0, li >= tile_len || scores[li] <= -1.0e29);
        scores[li] = w;
        red_sum[li] = w;
        workgroupBarrier();

        stride = 64u;
        loop {
            if (stride == 0u) { break; }
            if (li < stride) { red_sum[li] = red_sum[li] + red_sum[li + stride]; }
            workgroupBarrier();
            stride = stride >> 1u;
        }
        l_acc = fma(alpha, l_acc, red_sum[0]);
        m_prev = m_new;

        if (li < p.hd) {
            o_acc = o_acc * alpha;
            for (var j = 0u; j < tile_len; j = j + 1u) {
                let vbase = (base_key + j) * kv_stride + kv_off + li;
                o_acc = fma(scores[j], v[vbase], o_acc);
            }
        }
        workgroupBarrier();
        base_key = base_key + 128u;
    }

    if (li < p.hd) {
        out[qbase + li] = select(o_acc / l_acc, 0.0, l_acc == 0.0);
    }
}
