#extension GL_KHR_shader_subgroup_arithmetic : require
// Flash-decode attention: scores, online softmax and the weighted sum of V in
// one pass over the cache. One wave per (position split, head group, token);
// the wave serves R query heads of one GQA group, and GS waves share a group
// (R * GS = query heads per kv head). GS = 1 reads each K/V row once per group
// (prefill, bandwidth bound); decode is latency bound and runs GS > 1 so more
// waves are in flight. Nothing goes through a score buffer.
//
// Per 64-position tile:  lane = position  for Q.K (tiled K cache, coalesced),
//                        lane = dim pair  for P.V (row-major V cache, coalesced),
// with the probabilities handed over through LDS.
//
// n_splits == 1: writes the normalised output to O[t][h][HD].
// otherwise:     writes unnormalised partials to O[split][t][h][HD] and (max, sum)
//                to ML[split][t][h][2] for flash_combine.comp.
//
// Branches: G[t] = (start1, len1, start2, len2) hides two ranges of cache
// positions from token t. Continuations of one prefix (a tree: stems, then
// branches of each stem) are packed one after another in the cache; each
// token skips what is not on its own path. Logical position i (= its RoPE
// position) is cache position i, plus len1 from start1 on, plus len2 from
// start2 on (start2 counted in cache positions). Splits and the window run
// over logical positions.
layout(local_size_x = 64) in;
layout(constant_id = 0) const uint R = 1;    // query heads per wave
layout(constant_id = 2) const uint GS = 1;   // waves per GQA group (query heads per kv head = R * GS)
layout(constant_id = 1) const uint HD = 128; // head dimension (multiple of 8, <= 256)
const uint PPL = (HD / 2u + 63u) / 64u;      // dimension pairs per lane
const float NEG = -1.0e30;
const uint U = 8;                            // V rows loaded per batch (divides 64)

layout(set = 0, binding = 0) readonly restrict buffer Q { vec4 q[]; };
#if KV8
// 8-bit cache: K [kv head][pos/64][HD/8][pos%64] as uvec2 (8 signed bytes),
// V [kv head][pos][HD/4] words; then f32 scales [kv head][pos][HD/32]
// after all the data (see store.glsl).
layout(set = 0, binding = 1) readonly restrict buffer K { uint k[]; };
#else
layout(set = 0, binding = 1) readonly restrict buffer K { uvec4 k[]; };
#endif
layout(set = 0, binding = 2) readonly restrict buffer V { uint v[]; };
layout(set = 0, binding = 3) writeonly restrict buffer O { vec2 o_out[]; };
layout(set = 0, binding = 4) writeonly restrict buffer ML { vec2 ml_out[]; };
layout(set = 0, binding = 5) readonly restrict buffer G { uvec4 gap[]; };
layout(push_constant) uniform P { uint n_head; uint pos0; uint n_ctx; uint n_splits; uint n_tok; uint window; float scale; };

shared float p_sh[R][64];
#if KV8
vec4 i8x4(uint w) { return vec4(bitfieldExtract(int(w), 0, 8), bitfieldExtract(int(w), 8, 8), bitfieldExtract(int(w), 16, 8), bitfieldExtract(int(w), 24, 8)); }
#endif

void main() {
    uint split = gl_WorkGroupID.x;
    uint grp = gl_WorkGroupID.y;                 // heads grp*R .. grp*R + R - 1
    uint kvh = grp / GS;
    uint t = gl_WorkGroupID.z;
    uint lane = gl_LocalInvocationID.x;

    // visible logical positions of token t: [lo, n), causal and optionally
    // windowed, mapped to cache positions past the gaps
    uvec4 g = gap[t];
    uint n = pos0 + t + 1u - g.y - g.w;
    uint lo = n > window ? n - window : 0u;
    uint len = (n - lo + n_splits - 1u) / n_splits;
    uint start = min(lo + split * len, n);
    uint end = min(start + len, n);

    uint q0 = (t * n_head + grp * R) * (HD / 4u);
    uint tiles = n_ctx / 64u;
    uint vbase = kvh * n_ctx;
#if KV8
    uint soff = (n_head / (R * GS)) * n_ctx * (HD / 4u); // scales follow the data
#endif

    float m[R], l[R];
    vec2 o[R][PPL];
    for (uint r = 0; r < R; r++) {
        m[r] = NEG;
        l[r] = 0.0;
        for (uint c = 0; c < PPL; c++) o[r][c] = vec2(0.0);
    }

    for (uint p0 = start; p0 < end; p0 += 64u) {
        uint pos = p0 + lane;
        bool valid = pos < end;
        pos += pos >= g.x ? g.y : 0u;
        pos += pos >= g.z ? g.w : 0u;
        float acc[R];
        for (uint r = 0; r < R; r++) acc[r] = 0.0;
        if (valid) {
            // K cache: [kv head][pos/64][uvec4 v][pos%64]
            uint base = (kvh * tiles + pos / 64u) * (HD / 8u) * 64u + pos % 64u;
            for (uint vi = 0; vi < HD / 8u; vi++) {
#if KV8
                uint w = 2u * (base + vi * 64u);
                float ks = uintBitsToFloat(k[soff + (vbase + pos) * (HD / 32u) + vi / 4u]);
                vec4 a = i8x4(k[w]) * ks;
                vec4 b = i8x4(k[w + 1u]) * ks;
#else
                uvec4 u = k[base + vi * 64u];
                vec4 a = vec4(unpackHalf2x16(u.x), unpackHalf2x16(u.y));
                vec4 b = vec4(unpackHalf2x16(u.z), unpackHalf2x16(u.w));
#endif
                for (uint r = 0; r < R; r++) {
                    uint i = q0 + r * (HD / 4u) + 2u * vi;
                    acc[r] += dot(a, q[i]) + dot(b, q[i + 1u]);
                }
            }
        }
        for (uint r = 0; r < R; r++) {
            float s = valid ? acc[r] * scale : NEG;
            float mn = max(m[r], subgroupMax(s));
            float corr = exp(m[r] - mn);
            float p = valid ? exp(s - mn) : 0.0;
            l[r] = l[r] * corr + subgroupAdd(p);
            m[r] = mn;
            p_sh[r][lane] = p;
            for (uint c = 0; c < PPL; c++) o[r][c] *= corr;
        }
        barrier();
        // U rows at a time, loads first: one V row per step is latency bound.
        // Past the end, rows clamp to the last valid one and p is 0 there.
        uint cnt = min(64u, end - p0);
        for (uint j0 = 0; j0 < cnt; j0 += U) {
            for (uint c = 0; c < PPL; c++) {
                uint pair = lane + 64u * c;
                if (pair < HD / 2u) {
                    uint vu[U];
#if KV8
                    float vs[U];
#endif
                    for (uint u = 0; u < U; u++) {
                        uint cp = p0 + min(j0 + u, cnt - 1u);
                        cp += cp >= g.x ? g.y : 0u;
                        cp += cp >= g.z ? g.w : 0u;
#if KV8
                        vu[u] = v[(vbase + cp) * (HD / 4u) + pair / 2u];
                        vs[u] = uintBitsToFloat(v[soff + (vbase + cp) * (HD / 32u) + pair / 16u]);
#else
                        vu[u] = v[(vbase + cp) * (HD / 2u) + pair];
#endif
                    }
                    for (uint u = 0; u < U; u++) {
#if KV8
                        uint sh = (pair % 2u) * 16u;
                        vec2 vv = vec2(bitfieldExtract(int(vu[u]), int(sh), 8), bitfieldExtract(int(vu[u]), int(sh) + 8, 8)) * vs[u];
#else
                        vec2 vv = unpackHalf2x16(vu[u]);
#endif
                        for (uint r = 0; r < R; r++) o[r][c] += p_sh[r][j0 + u] * vv;
                    }
                }
            }
        }
        barrier();
    }

    for (uint r = 0; r < R; r++) {
        uint h = grp * R + r;
        uint slot = (split * n_tok + t) * n_head + h;
        // n_splits == 1 always has positions, so l > 0 there
        float inv = n_splits == 1u ? 1.0 / l[r] : 1.0;
        for (uint c = 0; c < PPL; c++) {
            uint pair = lane + 64u * c;
            if (pair < HD / 2u) o_out[slot * (HD / 2u) + pair] = o[r][c] * inv;
        }
        if (n_splits > 1u && lane == 0u) ml_out[slot] = vec2(m[r], l[r]);
    }
}
