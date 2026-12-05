// Decoding of the block records written by repack.rs, shared by the matmul
// kernels. The including shader declares:
//   FMT (0 = Q4_K, 1 = Q6_K, 2 = Q4_0, 3 = Q8_0, 4 = F16, 5 = F32), buffer `uvec4 WBUF[]`, and a macro
//   EMIT(col, a0..a7) that consumes 32 dequantized weights starting at vec4
//   column `col` of the block.

// WBUF names the weight buffer read by BLOCK_DOT (default `w`).
#ifndef WBUF
#define WBUF w
#endif

const uint M4 = 0x0F0F0F0Fu;

// Four consecutive weights from the bytes of one word.
vec4 bytes4(uint v) {
    return vec4(float(v & 255u), float((v >> 8) & 255u), float((v >> 16) & 255u), float(v >> 24));
}

// Dequantize 32 weights once (w = byte * scale + offset). `lo`/`hi` hold
// weights 0..15 / 16..31, one per byte.
#ifdef EMIT16
#define EMIT32(col, a0, a1, a2, a3, a4, a5, a6, a7) { EMIT16(col, a0, a1, a2, a3) EMIT16(col + 4u, a4, a5, a6, a7) }
#else
#define EMIT32(col, a0, a1, a2, a3, a4, a5, a6, a7) EMIT(col, a0, a1, a2, a3, a4, a5, a6, a7)
#endif

#ifdef EMIT16
// Two halves of 16 weights, each consumed before the next is dequantized:
// fewer live registers, so more waves per SIMD to hide activation loads.
#define DOT32(lo, hi, sl, ol, sh_, oh, col) { \
    uvec4 l_ = lo, h_ = hi; \
    { vec4 a0 = bytes4(l_.x) * sl + ol, a1 = bytes4(l_.y) * sl + ol; \
      vec4 a2 = bytes4(l_.z) * sl + ol, a3 = bytes4(l_.w) * sl + ol; \
      EMIT16(col, a0, a1, a2, a3) } \
    { vec4 a4 = bytes4(h_.x) * sh_ + oh, a5 = bytes4(h_.y) * sh_ + oh; \
      vec4 a6 = bytes4(h_.z) * sh_ + oh, a7 = bytes4(h_.w) * sh_ + oh; \
      EMIT16(col + 4u, a4, a5, a6, a7) } \
}
#else
#define DOT32(lo, hi, sl, ol, sh_, oh, col) { \
    uvec4 l_ = lo, h_ = hi; \
    vec4 a0 = bytes4(l_.x) * sl + ol, a1 = bytes4(l_.y) * sl + ol; \
    vec4 a2 = bytes4(l_.z) * sl + ol, a3 = bytes4(l_.w) * sl + ol; \
    vec4 a4 = bytes4(h_.x) * sh_ + oh, a5 = bytes4(h_.y) * sh_ + oh; \
    vec4 a6 = bytes4(h_.z) * sh_ + oh, a7 = bytes4(h_.w) * sh_ + oh; \
    EMIT(col, a0, a1, a2, a3, a4, a5, a6, a7) \
}
#endif

uint record_size() { return FMT == 1u ? 14u : (FMT == 3u ? 17u : (FMT == 4u ? 32u : (FMT == 5u ? 64u : 9u))); }

// `base`: uvec4 index of this lane's record; `b`: block (256 columns) index.
#define BLOCK_DOT(base, b) BLOCK_DOT_N(base, b, 8u)

// Only the first `nsub` 32-column groups of the block: a row's partial last
// block (Q4_0 and Q8_0 only; K-quant rows are whole blocks).
#define BLOCK_DOT_N(base, b, nsub) { \
    if (FMT == 0u) { \
        uvec4 h = WBUF[base]; \
        vec2 dm = unpackHalf2x16(h.x); \
        /* 8 six-bit scales and mins, spread to one byte each */ \
        uint s0 = h.y & 0x3F3F3F3Fu; \
        uint m0 = h.z & 0x3F3F3F3Fu; \
        uint s1 = (h.w & M4) | ((h.y >> 2) & 0x30303030u); \
        uint m1 = ((h.w >> 4) & M4) | ((h.z >> 2) & 0x30303030u); \
        for (uint j = 0; j < 8u; j++) { \
            uvec4 n = WBUF[base + (1u + j) * 64u]; \
            uint sh = 8u * (j & 3u); \
            float sc = float(((j < 4u ? s0 : s1) >> sh) & 255u) * dm.x; \
            float mn = -float(((j < 4u ? m0 : m1) >> sh) & 255u) * dm.y; \
            DOT32(n & M4, (n >> 4) & M4, sc, mn, sc, mn, b * 64u + j * 8u) \
        } \
    } else if (FMT == 1u) { \
        uvec4 scales = WBUF[base]; \
        float scale = uintBitsToFloat(WBUF[base + 64u].x); \
        for (uint p = 0; p < 8u; p++) { \
            uvec4 n = WBUF[base + (2u + p) * 64u]; \
            uvec4 hq = WBUF[base + (10u + p / 2u) * 64u]; \
            uvec2 hh = (p & 1u) == 0u ? hq.xy : hq.zw; \
            const uvec4 sh = uvec4(0, 2, 4, 6); \
            uvec4 lo = (n & M4) | (((uvec4(hh.x) >> sh) & 0x03030303u) << 4); \
            uvec4 hi = ((n >> 4) & M4) | (((uvec4(hh.y) >> sh) & 0x03030303u) << 4); \
            uint word = scales[p / 2u]; \
            int bit = int(16u * (p & 1u)); \
            float sa = float(bitfieldExtract(int(word), bit, 8)) * scale; \
            float sb = float(bitfieldExtract(int(word), bit + 8, 8)) * scale; \
            DOT32(lo, hi, sa, -32.0 * sa, sb, -32.0 * sb, b * 64u + p * 8u) \
        } \
    } else if (FMT == 2u) { \
        uvec4 h = WBUF[base]; \
        for (uint j = 0; j < nsub; j++) { \
            uvec4 n = WBUF[base + (1u + j) * 64u]; \
            vec2 pair = unpackHalf2x16(h[j / 2u]); \
            float d = (j & 1u) == 0u ? pair.x : pair.y; \
            DOT32(n & M4, (n >> 4) & M4, d, -8.0 * d, d, -8.0 * d, b * 64u + j * 8u) \
        } \
    } else if (FMT == 4u) { \
        for (uint j = 0; j < 8u; j++) { \
            uvec4 r0 = WBUF[base + (4u * j) * 64u], r1 = WBUF[base + (4u * j + 1u) * 64u]; \
            uvec4 r2 = WBUF[base + (4u * j + 2u) * 64u], r3 = WBUF[base + (4u * j + 3u) * 64u]; \
            EMIT32(b * 64u + j * 8u, \
                vec4(unpackHalf2x16(r0.x), unpackHalf2x16(r0.y)), vec4(unpackHalf2x16(r0.z), unpackHalf2x16(r0.w)), \
                vec4(unpackHalf2x16(r1.x), unpackHalf2x16(r1.y)), vec4(unpackHalf2x16(r1.z), unpackHalf2x16(r1.w)), \
                vec4(unpackHalf2x16(r2.x), unpackHalf2x16(r2.y)), vec4(unpackHalf2x16(r2.z), unpackHalf2x16(r2.w)), \
                vec4(unpackHalf2x16(r3.x), unpackHalf2x16(r3.y)), vec4(unpackHalf2x16(r3.z), unpackHalf2x16(r3.w))) \
        } \
    } else if (FMT == 5u) { \
        for (uint j = 0; j < 8u; j++) { \
            uint o_ = base + (8u * j) * 64u; \
            EMIT32(b * 64u + j * 8u, \
                uintBitsToFloat(WBUF[o_]), uintBitsToFloat(WBUF[o_ + 64u]), \
                uintBitsToFloat(WBUF[o_ + 128u]), uintBitsToFloat(WBUF[o_ + 192u]), \
                uintBitsToFloat(WBUF[o_ + 256u]), uintBitsToFloat(WBUF[o_ + 320u]), \
                uintBitsToFloat(WBUF[o_ + 384u]), uintBitsToFloat(WBUF[o_ + 448u])) \
        } \
    } else { \
        uvec4 h = WBUF[base]; \
        for (uint j = 0; j < nsub; j++) { \
            uvec4 n0 = WBUF[base + (1u + 2u * j) * 64u]; \
            uvec4 n1 = WBUF[base + (2u + 2u * j) * 64u]; \
            vec2 pair = unpackHalf2x16(h[j / 2u]); \
            float d = (j & 1u) == 0u ? pair.x : pair.y; \
            DOT32(n0, n1, d, -128.0 * d, d, -128.0 * d, b * 64u + j * 8u) \
        } \
    } \
}
