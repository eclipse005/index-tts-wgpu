// Batched online-softmax KV attention with f16-packed u32 KV cache and token-level
// beam ancestry indirection (zero KV reorder copies, shared prefill prefix across beams).
//
// Dispatch: (heads, beams, 1), workgroup_size(128).
// Shared storage: 1.5 KiB (no key-length cap, HD <= 128, HD even).
struct P {
    prefix_len: u32,
    gen_len: u32,
    beams: u32,
    max_new: u32,
    heads: u32,
    hd: u32,
    scale: f32,
    key_start: u32,
}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k_cache: array<u32>;
@group(0) @binding(3) var<storage, read> v_cache: array<u32>;
@group(0) @binding(4) var<storage, read> ancestry: array<u32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;

const NEG_INF: f32 = -1.0e30;
var<workgroup> qs: array<f32, 128>;
var<workgroup> scores: array<f32, 128>;
var<workgroup> red_max: array<f32, 128>;
var<workgroup> red_sum: array<f32, 128>;
var<workgroup> phys_rows: array<u32, 128>;

fn phys_row(beam: u32, key: u32) -> u32 {
    if (key < p.prefix_len) {
        return key;
    }
    let g = key - p.prefix_len;
    let src_b = ancestry[beam * p.max_new + g];
    return p.prefix_len + g * p.beams + src_b;
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let head = wg.x;
    let beam = wg.y;
    if (head >= p.heads || beam >= p.beams) { return; }

    let total_len = p.prefix_len + p.gen_len;
    let hd2 = p.hd / 2u;
    let dim2 = p.heads * hd2;
    let qbase = (beam * p.heads + head) * p.hd;
    let h_off2 = head * hd2;

    if (li < p.hd) {
        qs[li] = q[qbase + li];
    }
    workgroupBarrier();

    var m_prev = NEG_INF;
    var l_acc = 0.0;
    var o_acc = vec2<f32>(0.0, 0.0);

    var base_key = p.key_start;
    loop {
        if (base_key >= total_len) { break; }
        let tile_len = min(128u, total_len - base_key);
        let key = base_key + li;
        var s = NEG_INF;
        var krow = 0u;
        if (li < tile_len) {
            krow = phys_row(beam, key);
            phys_rows[li] = krow;
            let kbase2 = krow * dim2 + h_off2;
            var dot = 0.0;
            var d2 = 0u;
            loop {
                if (d2 >= hd2) { break; }
                let kv = unpack2x16float(k_cache[kbase2 + d2]);
                let di = d2 * 2u;
                dot = fma(qs[di], kv.x, dot);
                dot = fma(qs[di + 1u], kv.y, dot);
                d2 = d2 + 1u;
            }
            s = dot * p.scale;
        }
        scores[li] = s;
        // Reduce tile max.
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
        // End reduce tile max.
        let m_new = max(m_prev, tmax);
        let alpha = select(exp(m_prev - m_new), 0.0, m_prev <= -1.0e29);
        let w = select(exp(scores[li] - m_new), 0.0, li >= tile_len || scores[li] <= -1.0e29);
        scores[li] = w;
        // Reduce tile sum.
        red_sum[li] = w;
        workgroupBarrier();

        stride = 64u;
        loop {
            if (stride == 0u) { break; }
            if (li < stride) { red_sum[li] = red_sum[li] + red_sum[li + stride]; }
            workgroupBarrier();
            stride = stride >> 1u;
        }
        let tsum = red_sum[0];
        // End reduce tile sum.
        l_acc = fma(alpha, l_acc, tsum);
        m_prev = m_new;

        // Read each packed f16 pair from v_cache once (halves memory reads & unpacks vs scalar).
        if (li < hd2) {
            o_acc = o_acc * alpha;
            let v_off2 = h_off2 + li;
            var j = 0u;
            loop {
                if (j + 4u > tile_len) { break; }
                let v0 = unpack2x16float(v_cache[phys_rows[j] * dim2 + v_off2]);
                let v1 = unpack2x16float(v_cache[phys_rows[j + 1u] * dim2 + v_off2]);
                let v2 = unpack2x16float(v_cache[phys_rows[j + 2u] * dim2 + v_off2]);
                let v3 = unpack2x16float(v_cache[phys_rows[j + 3u] * dim2 + v_off2]);
                o_acc = fma(vec2<f32>(scores[j]), v0, o_acc);
                o_acc = fma(vec2<f32>(scores[j + 1u]), v1, o_acc);
                o_acc = fma(vec2<f32>(scores[j + 2u]), v2, o_acc);
                o_acc = fma(vec2<f32>(scores[j + 3u]), v3, o_acc);
                j = j + 4u;
            }
            loop {
                if (j >= tile_len) { break; }
                let vv = unpack2x16float(v_cache[phys_rows[j] * dim2 + v_off2]);
                o_acc = fma(vec2<f32>(scores[j]), vv, o_acc);
                j = j + 1u;
            }
        }
        workgroupBarrier();
        base_key = base_key + 128u;
    }

    if (li < hd2) {
        let di = qbase + li * 2u;
        let qv = select(o_acc / vec2<f32>(l_acc), vec2<f32>(0.0), l_acc == 0.0);
        out[di] = qv.x;
        out[di + 1u] = qv.y;
    }
}
