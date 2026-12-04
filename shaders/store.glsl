#if KV8
#extension GL_KHR_shader_subgroup_clustered : require
#endif
// RoPE + KV cache write. One workgroup per (head, token).
// The input is the projection's output, or its unreduced column slices
// (n_slices > 1: summed here, plus the bias when has_bias), so the reduce
// and bias passes need no dispatch or barrier of their own.
//  mode 0: rotate Q in place (dst aliases src)
//  mode 1: rotate K, pack into the tiled K cache
//  mode 2: pack V into the V cache
// A token's cache position is where flash maps its own (last visible)
// logical position through the token's gaps: pos0 + t unless the gaps place
// it elsewhere (branches, or a sequence's slot when several are batched).
// f16 cache: K [kv head][pos/64][hd/8][pos%64][8 halves], V [kv head][pos][hd halves].
// KV8: the same tiling with signed bytes (K [..][pos%64][8 bytes], V
// [kv head][pos][hd bytes]), then f32 scales [kv head][pos][hd/32] after all
// the data: x = byte * scale, scale = max|x| / 127 over each 32 values.
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) buffer S { float src[]; };     // [slice][tok][rows] from float `off`
layout(set = 0, binding = 1) readonly buffer T { vec2 cs[]; }; // [tok][n_rot] (cos, sin)
layout(set = 0, binding = 2) buffer D { uint dst[]; };
layout(set = 0, binding = 3) readonly buffer B { float bias[]; };
layout(set = 0, binding = 4) readonly buffer G { uvec4 gap[]; };
layout(push_constant) uniform P { uint mode; uint n_heads; uint hd; uint pos0; uint n_ctx; uint n_rot; uint n_slices; uint off; uint n_tok; uint has_bias; };

float srcv(uint t, uint row) {
    uint rows = n_heads * hd;
    float s = has_bias != 0u ? bias[row] : 0.0;
    for (uint k = 0; k < n_slices; k++) s += src[off + (k * n_tok + t) * rows + row];
    return s;
}

// dims 2p, 2p+1 of head h, token t, rotated
vec2 rotated(uint t, uint i, uint p) {
    uint row = i - t * n_heads * hd; // i indexes [tok][heads][hd]
    vec2 v = vec2(srcv(t, row), srcv(t, row + 1u));
    if (mode != 2u && p < n_rot) { // partial RoPE leaves the rest as is
        vec2 r = cs[t * n_rot + p];
        v = vec2(v.x * r.x - v.y * r.y, v.x * r.y + v.y * r.x);
    }
    return v;
}


void main() {
    uint h = gl_WorkGroupID.x;
    uint t = gl_WorkGroupID.y;
    uvec4 g = gap[t];
    uint pos = pos0 + t - g.y - g.w; // logical position (wrapping arithmetic)
    pos += pos >= g.x ? g.y : 0u;
    pos += pos >= g.z ? g.w : 0u;
    uint half_d = hd / 2u;
    uint lane = gl_LocalInvocationID.x;
    uint row = (t * n_heads + h) * hd;
#if KV8
    if (mode != 0u) {
        // one lane per 4 dims (two pairs), so each writes whole words; 8
        // neighbouring lanes (32 dims) share a scale. hd <= 256: one pass.
        uint qd = lane;
        bool on = qd < hd / 4u;
        vec2 a = on ? rotated(t, row + 4u * qd, 2u * qd) : vec2(0.0);
        vec2 b = on ? rotated(t, row + 4u * qd + 2u, 2u * qd + 1u) : vec2(0.0);
        float m = subgroupClusteredMax(max(max(abs(a.x), abs(a.y)), max(abs(b.x), abs(b.y))), 8u);
        float scale = m / 127.0;
        float inv = scale > 0.0 ? 1.0 / scale : 0.0;
        if (on) {
            ivec4 iq = clamp(ivec4(round(vec4(a, b) * inv)), ivec4(-127), ivec4(127));
            uint w = uint(iq.x & 255) | (uint(iq.y & 255) << 8u) | (uint(iq.z & 255) << 16u) | (uint(iq.w & 255) << 24u);
            if (mode == 1u) {
                uint tiles = n_ctx / 64u;
                uint g = (h * tiles + pos / 64u) * (hd / 8u) + qd / 2u;
                dst[2u * (g * 64u + pos % 64u) + qd % 2u] = w;
            } else {
                dst[(h * n_ctx + pos) * (hd / 4u) + qd] = w;
            }
        }
        if (on && qd % 8u == 0u) dst[n_heads * n_ctx * (hd / 4u) + (h * n_ctx + pos) * (hd / 32u) + qd / 8u] = floatBitsToUint(scale);
        return;
    }
#endif
    for (uint p = lane; p < half_d; p += 64u) {
        uint i = row + 2u * p;
        vec2 v = rotated(t, i, p);
        if (mode == 0u) {
            dst[i] = floatBitsToUint(v.x);
            dst[i + 1u] = floatBitsToUint(v.y);
        } else if (mode == 1u) {
            // [kv head][pos/64][uvec4 index][pos%64][4 words]
            uint tiles = n_ctx / 64u;
            uint q = (h * tiles + pos / 64u) * (hd / 8u) + p / 4u;
            dst[(q * 64u + pos % 64u) * 4u + p % 4u] = packHalf2x16(v);
        } else {
            dst[(h * n_ctx + pos) * half_d + p] = packHalf2x16(v);
        }
    }
}
