// 16 queries x 64 keys. Dispatch (ceil(rows/16), 8, batch).
// Each lane owns a key for QK and a channel for PV. Four independent
// groups of eight lanes reduce the four query vectors in parallel.
struct Params { rows: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> qkv: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
var<workgroup> q: array<vec4<f32>, 256>;
var<workgroup> scratch: array<vec4<f32>, 256>;

fn reduce_max(i: u32, s: u32) -> vec4<f32> {
    let a = max(scratch[i], scratch[i + s]);
    let b = max(scratch[i + 2u*s], scratch[i + 3u*s]);
    let c = max(scratch[i + 4u*s], scratch[i + 5u*s]);
    let d = max(scratch[i + 6u*s], scratch[i + 7u*s]);
    return max(max(a,b), max(c,d));
}

fn reduce_sum(i: u32, s: u32) -> vec4<f32> {
    let a = scratch[i] + scratch[i + 4u*s];
    let b = scratch[i + 2u*s] + scratch[i + 6u*s];
    let c = scratch[i + s] + scratch[i + 5u*s];
    let d = scratch[i + 3u*s] + scratch[i + 7u*s];
    return (a + b) + (c + d);
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) d: u32) {
    let row = wg.x * 16u;
    let base = wg.z * p.rows;
    let head = wg.y * 16u;
    for (var g = 0u; g < 4u; g++) {
        var v: vec4<f32>;
        for (var i = 0u; i < 4u; i++) {
            let r = min(row + 4u*g + i, p.rows - 1u);
            v[i] = qkv[(base + r)*384u + head + d/4u][d%4u];
        }
        q[g*64u + d] = vec4<f32>(v);
    }
    workgroupBarrier();
    var m0 = vec4<f32>(-1e30);
    var l0: vec4<f32>;
    var acc0: vec4<f32>;
    var m1 = vec4<f32>(-1e30);
    var l1: vec4<f32>;
    var acc1: vec4<f32>;
    var m2 = vec4<f32>(-1e30);
    var l2: vec4<f32>;
    var acc2: vec4<f32>;
    var m3 = vec4<f32>(-1e30);
    var l3: vec4<f32>;
    var acc3: vec4<f32>;
    for (var start = 0u; start < p.rows; start += 64u) {
        let key = start + d;
        var s0: vec4<f32>;
        var s1: vec4<f32>;
        var s2: vec4<f32>;
        var s3: vec4<f32>;
        if key < p.rows {
            let k = (base + key)*384u + 128u + head;
            for (var c = 0u; c < 16u; c += 2u) {
                let v0 = qkv[k + c + 0u];
                s0 += vec4<f32>(q[c*4u + 0u]) * v0.x;
                s1 += vec4<f32>(q[c*4u + 64u]) * v0.x;
                s2 += vec4<f32>(q[c*4u + 128u]) * v0.x;
                s3 += vec4<f32>(q[c*4u + 192u]) * v0.x;
                s0 += vec4<f32>(q[c*4u + 1u]) * v0.y;
                s1 += vec4<f32>(q[c*4u + 65u]) * v0.y;
                s2 += vec4<f32>(q[c*4u + 129u]) * v0.y;
                s3 += vec4<f32>(q[c*4u + 193u]) * v0.y;
                s0 += vec4<f32>(q[c*4u + 2u]) * v0.z;
                s1 += vec4<f32>(q[c*4u + 66u]) * v0.z;
                s2 += vec4<f32>(q[c*4u + 130u]) * v0.z;
                s3 += vec4<f32>(q[c*4u + 194u]) * v0.z;
                s0 += vec4<f32>(q[c*4u + 3u]) * v0.w;
                s1 += vec4<f32>(q[c*4u + 67u]) * v0.w;
                s2 += vec4<f32>(q[c*4u + 131u]) * v0.w;
                s3 += vec4<f32>(q[c*4u + 195u]) * v0.w;
                let v1 = qkv[k + c + 1u];
                s0 += vec4<f32>(q[c*4u + 4u]) * v1.x;
                s1 += vec4<f32>(q[c*4u + 68u]) * v1.x;
                s2 += vec4<f32>(q[c*4u + 132u]) * v1.x;
                s3 += vec4<f32>(q[c*4u + 196u]) * v1.x;
                s0 += vec4<f32>(q[c*4u + 5u]) * v1.y;
                s1 += vec4<f32>(q[c*4u + 69u]) * v1.y;
                s2 += vec4<f32>(q[c*4u + 133u]) * v1.y;
                s3 += vec4<f32>(q[c*4u + 197u]) * v1.y;
                s0 += vec4<f32>(q[c*4u + 6u]) * v1.z;
                s1 += vec4<f32>(q[c*4u + 70u]) * v1.z;
                s2 += vec4<f32>(q[c*4u + 134u]) * v1.z;
                s3 += vec4<f32>(q[c*4u + 198u]) * v1.z;
                s0 += vec4<f32>(q[c*4u + 7u]) * v1.w;
                s1 += vec4<f32>(q[c*4u + 71u]) * v1.w;
                s2 += vec4<f32>(q[c*4u + 135u]) * v1.w;
                s3 += vec4<f32>(q[c*4u + 199u]) * v1.w;
            }
        }
        s0 = select(vec4<f32>(-1e30), s0 * 0.125, key < p.rows);
        scratch[0u + d] = s0;
        s1 = select(vec4<f32>(-1e30), s1 * 0.125, key < p.rows);
        scratch[64u + d] = s1;
        s2 = select(vec4<f32>(-1e30), s2 * 0.125, key < p.rows);
        scratch[128u + d] = s2;
        s3 = select(vec4<f32>(-1e30), s3 * 0.125, key < p.rows);
        scratch[192u + d] = s3;
        workgroupBarrier();
        if d < 32u {
            let idx = (d/8u)*64u + d%8u;
            scratch[idx] = reduce_max(idx, 8u);
        }
        workgroupBarrier();
        if d < 4u { scratch[d*64u] = reduce_max(d*64u, 1u); }
        workgroupBarrier();
        let next0 = max(m0, scratch[0]);
        let scale0 = exp(m0 - next0);
        m0 = next0;
        acc0 *= scale0;
        l0 *= scale0;
        let next1 = max(m1, scratch[64]);
        let scale1 = exp(m1 - next1);
        m1 = next1;
        acc1 *= scale1;
        l1 *= scale1;
        let next2 = max(m2, scratch[128]);
        let scale2 = exp(m2 - next2);
        m2 = next2;
        acc2 *= scale2;
        l2 *= scale2;
        let next3 = max(m3, scratch[192]);
        let scale3 = exp(m3 - next3);
        m3 = next3;
        acc3 *= scale3;
        l3 *= scale3;
        workgroupBarrier();
        scratch[0u + d] = exp(s0 - m0);
        scratch[64u + d] = exp(s1 - m1);
        scratch[128u + d] = exp(s2 - m2);
        scratch[192u + d] = exp(s3 - m3);
        workgroupBarrier();
        // Reduce denominators across keys after the PV reads finish.
        let count = min(64u, p.rows - start);
        let vbase = (base + start)*384u + 256u + head + d/4u;
        for (var j = 0u; j < count; j += 4u) {
            let v0 = qkv[vbase + min(j + 0u, count - 1u)*384u][d%4u];
            let e00 = scratch[j + 0u];
            acc0 += e00 * v0;
            let e01 = scratch[j + 64u];
            acc1 += e01 * v0;
            let e02 = scratch[j + 128u];
            acc2 += e02 * v0;
            let e03 = scratch[j + 192u];
            acc3 += e03 * v0;
            let v1 = qkv[vbase + min(j + 1u, count - 1u)*384u][d%4u];
            let e10 = scratch[j + 1u];
            acc0 += e10 * v1;
            let e11 = scratch[j + 65u];
            acc1 += e11 * v1;
            let e12 = scratch[j + 129u];
            acc2 += e12 * v1;
            let e13 = scratch[j + 193u];
            acc3 += e13 * v1;
            let v2 = qkv[vbase + min(j + 2u, count - 1u)*384u][d%4u];
            let e20 = scratch[j + 2u];
            acc0 += e20 * v2;
            let e21 = scratch[j + 66u];
            acc1 += e21 * v2;
            let e22 = scratch[j + 130u];
            acc2 += e22 * v2;
            let e23 = scratch[j + 194u];
            acc3 += e23 * v2;
            let v3 = qkv[vbase + min(j + 3u, count - 1u)*384u][d%4u];
            let e30 = scratch[j + 3u];
            acc0 += e30 * v3;
            let e31 = scratch[j + 67u];
            acc1 += e31 * v3;
            let e32 = scratch[j + 131u];
            acc2 += e32 * v3;
            let e33 = scratch[j + 195u];
            acc3 += e33 * v3;
        }
        workgroupBarrier();
        if d < 32u {
            let idx = (d/8u)*64u + d%8u;
            scratch[idx] = reduce_sum(idx, 8u);
        }
        workgroupBarrier();
        if d < 4u { scratch[d*64u] = reduce_sum(d*64u, 1u); }
        workgroupBarrier();
        l0 += scratch[0];
        l1 += scratch[64];
        l2 += scratch[128];
        l3 += scratch[192];
        workgroupBarrier();
    }
    let out_base = (base + row)*512u + head*4u + d;
    let result0 = acc0 / l0;
    for (var i = 0u; i < 4u; i++) {
        let offset = i + 0u;
        if row + offset < p.rows { y[out_base + offset*512u] = result0[i]; }
    }
    let result1 = acc1 / l1;
    for (var i = 0u; i < 4u; i++) {
        let offset = i + 4u;
        if row + offset < p.rows { y[out_base + offset*512u] = result1[i]; }
    }
    let result2 = acc2 / l2;
    for (var i = 0u; i < 4u; i++) {
        let offset = i + 8u;
        if row + offset < p.rows { y[out_base + offset*512u] = result2[i]; }
    }
    let result3 = acc3 / l3;
    for (var i = 0u; i < 4u; i++) {
        let offset = i + 12u;
        if row + offset < p.rows { y[out_base + offset*512u] = result3[i]; }
    }
}
