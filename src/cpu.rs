//! CPU matrix-vector products over the *GPU-repacked* weight layout
//! (repack.rs), so a matrix that did not fit in VRAM lives once, in cached
//! system RAM, and is read by the GPU for prompt batches (where 32 tokens share
//! each PCIe read) and by the CPU for single-token generation (where DDR4 is
//! ~3x faster than the GPU pulling it over PCIe).
//!
//! Layout reminder: a 64-row tile is a run of uvec4 records interleaved across
//! the 64 rows, `[(block * REC + v) * 64 + lane]`, so walking v then lane
//! streams the tile's memory in order. Each 32-weight slice of x is loaded into
//! registers once and reused for all 64 rows; partial sums stay 8-wide per row
//! until the end of the tile.
//!
//! Requires AVX2 + FMA (Zen 2 here); `available()` reports it.

// The kernels are unsafe fns made of intrinsics; wrapping each in its own block adds nothing.
#![allow(unsafe_op_in_unsafe_fn)]

use crate::repack::{Fmt, BLOCK, TILE};
use half::f16;
use rayon::prelude::*;
use std::arch::x86_64::*;

pub fn available() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

/// y = W x for one packed matrix (`data` is `repack::packed_bytes` long).
pub fn matvec(fmt: Fmt, data: &[u8], rows: usize, cols: usize, x: &[f32], y: &mut [f32]) {
    assert!(available(), "CPU matmul needs AVX2 and FMA");
    assert_eq!(x.len(), cols);
    assert_eq!(y.len(), rows);
    assert!(cols.is_multiple_of(BLOCK), "the CPU kernel has no partial-block path");
    let tile_bytes = (cols / BLOCK) * fmt.rec() * TILE * 16;
    y.par_chunks_mut(TILE).enumerate().for_each(|(t, out)| {
        let tile = &data[t * tile_bytes..(t + 1) * tile_bytes];
        let mut acc = [0f32; TILE];
        // SAFETY: AVX2/FMA checked above; the kernel reads only within `tile` and `x`.
        unsafe { tile_dot(fmt, tile, cols / BLOCK, x, &mut acc) };
        out.copy_from_slice(&acc[..out.len()]);
    });
}

/// Most tokens `matmat` takes at once.
pub const MAX_TOKENS: usize = 16;

/// Y = W X for `n` tokens (`x`: n rows of `cols`, `y`: n rows of `rows`),
/// reading each weight once for all of them. Every token's result is computed
/// exactly as `matvec` computes it, operation for operation.
pub fn matmat(fmt: Fmt, data: &[u8], rows: usize, cols: usize, n: usize, x: &[f32], y: &mut [f32]) {
    assert!(available(), "CPU matmul needs AVX2 and FMA");
    assert!((1..=MAX_TOKENS).contains(&n));
    assert_eq!(x.len(), n * cols);
    assert_eq!(y.len(), n * rows);
    let tile_bytes = (cols / BLOCK) * fmt.rec() * TILE * 16;
    let tiles: Vec<Vec<[f32; TILE]>> = (0..rows.div_ceil(TILE))
        .into_par_iter()
        .map(|t| {
            let tile = &data[t * tile_bytes..(t + 1) * tile_bytes];
            let mut acc = vec![[0f32; TILE]; n];
            // SAFETY: AVX2/FMA checked above; the kernel reads only within `tile` and `x`.
            unsafe { tile_dot_n(fmt, tile, cols / BLOCK, cols, n, x, &mut acc) };
            acc
        })
        .collect();
    for (t, acc) in tiles.iter().enumerate() {
        let r0 = t * TILE;
        let len = TILE.min(rows - r0);
        for (k, a) in acc.iter().enumerate() {
            y[k * rows + r0..k * rows + r0 + len].copy_from_slice(&a[..len]);
        }
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum(v: __m256) -> f32 {
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    _mm_cvtss_f32(s)
}

/// 16 bytes (one weight each, 0..255) -> two vectors of 8 floats.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn widen(q: __m128i) -> (__m256, __m256) {
    let a = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q));
    let b = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q, 8)));
    (a, b)
}

/// Dot of weights 0..15 (`lo`) and 16..31 (`hi`) with x[0..32], kept 8-wide.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot32(lo: __m128i, hi: __m128i, xv: &[__m256; 4]) -> (__m256, __m256) {
    let (a, b) = widen(lo);
    let (c, d) = widen(hi);
    let l = _mm256_fmadd_ps(b, xv[1], _mm256_mul_ps(a, xv[0]));
    let h = _mm256_fmadd_ps(d, xv[3], _mm256_mul_ps(c, xv[2]));
    (l, h)
}

#[inline]
fn word(r: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(r[4 * i..4 * i + 4].try_into().unwrap())
}

#[target_feature(enable = "avx2,fma")]
unsafe fn tile_dot(fmt: Fmt, tile: &[u8], n_blocks: usize, x: &[f32], out: &mut [f32; TILE]) {
    let rec = fmt.rec();
    let m4 = _mm_set1_epi8(0x0F);
    // per row: 8-wide running sum, and the scalar sum of the offset terms
    let mut accv = [_mm256_setzero_ps(); TILE];
    let mut offs = [0f32; TILE];
    // per row, per 32-weight slice of the current block: (scale for 0..15, scale for 16..31, offset)
    let mut sc = [[(0f32, 0f32, 0f32); 8]; TILE];
    let at = |b: usize, v: usize, lane: usize| ((b * rec + v) * TILE + lane) * 16;
    for b in 0..n_blocks {
        let xb = &x[b * BLOCK..(b + 1) * BLOCK];
        // Σx of each 32-weight slice, for the offset (min / -32 / -8) terms
        let mut sx = [0f32; 8];
        for (j, s) in sx.iter_mut().enumerate() {
            *s = xb[j * 32..j * 32 + 32].iter().sum();
        }
        // headers: per-row scales for this block
        for lane in 0..TILE {
            let r = &tile[at(b, 0, lane)..at(b, 0, lane) + 16];
            match fmt {
                Fmt::Q4K => {
                    let dm = word(r, 0);
                    let d = f16::from_bits(dm as u16).to_f32();
                    let dmin = f16::from_bits((dm >> 16) as u16).to_f32();
                    let (y, z, w) = (word(r, 1), word(r, 2), word(r, 3));
                    let s0 = y & 0x3F3F3F3F;
                    let m0 = z & 0x3F3F3F3F;
                    let s1 = (w & 0x0F0F0F0F) | ((y >> 2) & 0x30303030);
                    let m1 = ((w >> 4) & 0x0F0F0F0F) | ((z >> 2) & 0x30303030);
                    for j in 0..8 {
                        let sh = 8 * (j & 3);
                        let s = ((if j < 4 { s0 } else { s1 }) >> sh) & 255;
                        let m = ((if j < 4 { m0 } else { m1 }) >> sh) & 255;
                        let scale = s as f32 * d;
                        sc[lane][j] = (scale, scale, -(m as f32) * dmin);
                    }
                }
                Fmt::Q6K => {
                    let d = f32::from_bits(word(&tile[at(b, 1, lane)..], 0));
                    for p in 0..8 {
                        let wd = word(r, p / 2);
                        let bit = 16 * (p & 1);
                        let sa = ((wd >> bit) as u8 as i8) as f32 * d;
                        let sb = ((wd >> (bit + 8)) as u8 as i8) as f32 * d;
                        sc[lane][p] = (sa, sb, 0.0);
                    }
                }
                Fmt::Q80 | Fmt::F16 | Fmt::F32 => unreachable!("Q8_0 and float matrices are never offloaded to the CPU"),
                Fmt::Q40 => {
                    for j in 0..8 {
                        let d = f16::from_bits((word(r, j / 2) >> (16 * (j & 1))) as u16).to_f32();
                        sc[lane][j] = (d, d, -8.0 * d);
                    }
                }
            }
        }
        // Q6_K: the -32 offset needs Σx split by half-slice (two scales per slice)
        let mut sx_half = [(0f32, 0f32); 8];
        if fmt == Fmt::Q6K {
            for (p, s) in sx_half.iter_mut().enumerate() {
                *s = (xb[p * 32..p * 32 + 16].iter().sum(), xb[p * 32 + 16..p * 32 + 32].iter().sum());
            }
        }
        for j in 0..8 {
            let xp = xb.as_ptr().add(j * 32);
            let xv = [_mm256_loadu_ps(xp), _mm256_loadu_ps(xp.add(8)), _mm256_loadu_ps(xp.add(16)), _mm256_loadu_ps(xp.add(24))];
            let v = if fmt == Fmt::Q6K { 2 + j } else { 1 + j };
            for lane in 0..TILE {
                let n = _mm_loadu_si128(tile.as_ptr().add(at(b, v, lane)) as *const __m128i);
                let (lo, hi) = if fmt == Fmt::Q6K {
                    // two high bits per weight, from record 10 + j/2
                    let hrec = tile.as_ptr().add(at(b, 10 + j / 2, lane)) as *const u32;
                    let w0 = *hrec.add((j % 2) * 2);
                    let w1 = *hrec.add((j % 2) * 2 + 1);
                    let shifts = _mm_setr_epi32(0, 2, 4, 6);
                    let three = _mm_set1_epi8(3);
                    let h0 = _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32(w0 as i32), shifts), three);
                    let h1 = _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32(w1 as i32), shifts), three);
                    let lo = _mm_or_si128(_mm_and_si128(n, m4), _mm_slli_epi16(h0, 4));
                    let hi = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(n, 4), m4), _mm_slli_epi16(h1, 4));
                    (lo, hi)
                } else {
                    (_mm_and_si128(n, m4), _mm_and_si128(_mm_srli_epi16(n, 4), m4))
                };
                let (dl, dh) = dot32(lo, hi, &xv);
                let (sa, sb, off) = sc[lane][j];
                accv[lane] = _mm256_fmadd_ps(dl, _mm256_set1_ps(sa), accv[lane]);
                accv[lane] = _mm256_fmadd_ps(dh, _mm256_set1_ps(sb), accv[lane]);
                offs[lane] += if fmt == Fmt::Q6K {
                    -32.0 * (sa * sx_half[j].0 + sb * sx_half[j].1)
                } else {
                    off * sx[j]
                };
            }
        }
    }
    for lane in 0..TILE {
        out[lane] = hsum(accv[lane]) + offs[lane];
    }
}

/// `tile_dot` for `n` tokens (`x`: n rows of `cols`): the weights are decoded
/// once and each token's sums follow `tile_dot`'s order exactly.
#[target_feature(enable = "avx2,fma")]
unsafe fn tile_dot_n(fmt: Fmt, tile: &[u8], n_blocks: usize, cols: usize, n: usize, x: &[f32], out: &mut [[f32; TILE]]) {
    let rec = fmt.rec();
    let m4 = _mm_set1_epi8(0x0F);
    let mut accv = [[_mm256_setzero_ps(); TILE]; MAX_TOKENS];
    let mut offs = [[0f32; TILE]; MAX_TOKENS];
    let mut sc = [[(0f32, 0f32, 0f32); 8]; TILE];
    let at = |b: usize, v: usize, lane: usize| ((b * rec + v) * TILE + lane) * 16;
    let mut sx = [[0f32; 8]; MAX_TOKENS];
    let mut sx_half = [[(0f32, 0f32); 8]; MAX_TOKENS];
    let mut xv = [[_mm256_setzero_ps(); 4]; MAX_TOKENS];
    for b in 0..n_blocks {
        for k in 0..n {
            let xb = &x[k * cols + b * BLOCK..k * cols + (b + 1) * BLOCK];
            for (j, s) in sx[k].iter_mut().enumerate() {
                *s = xb[j * 32..j * 32 + 32].iter().sum();
            }
            if fmt == Fmt::Q6K {
                for (p, s) in sx_half[k].iter_mut().enumerate() {
                    *s = (xb[p * 32..p * 32 + 16].iter().sum(), xb[p * 32 + 16..p * 32 + 32].iter().sum());
                }
            }
        }
        for lane in 0..TILE {
            let r = &tile[at(b, 0, lane)..at(b, 0, lane) + 16];
            match fmt {
                Fmt::Q4K => {
                    let dm = word(r, 0);
                    let d = f16::from_bits(dm as u16).to_f32();
                    let dmin = f16::from_bits((dm >> 16) as u16).to_f32();
                    let (y, z, w) = (word(r, 1), word(r, 2), word(r, 3));
                    let s0 = y & 0x3F3F3F3F;
                    let m0 = z & 0x3F3F3F3F;
                    let s1 = (w & 0x0F0F0F0F) | ((y >> 2) & 0x30303030);
                    let m1 = ((w >> 4) & 0x0F0F0F0F) | ((z >> 2) & 0x30303030);
                    for j in 0..8 {
                        let sh = 8 * (j & 3);
                        let s = ((if j < 4 { s0 } else { s1 }) >> sh) & 255;
                        let m = ((if j < 4 { m0 } else { m1 }) >> sh) & 255;
                        let scale = s as f32 * d;
                        sc[lane][j] = (scale, scale, -(m as f32) * dmin);
                    }
                }
                Fmt::Q6K => {
                    let d = f32::from_bits(word(&tile[at(b, 1, lane)..], 0));
                    for p in 0..8 {
                        let wd = word(r, p / 2);
                        let bit = 16 * (p & 1);
                        let sa = ((wd >> bit) as u8 as i8) as f32 * d;
                        let sb = ((wd >> (bit + 8)) as u8 as i8) as f32 * d;
                        sc[lane][p] = (sa, sb, 0.0);
                    }
                }
                Fmt::Q80 | Fmt::F16 | Fmt::F32 => unreachable!("Q8_0 and float matrices are never offloaded to the CPU"),
                Fmt::Q40 => {
                    for j in 0..8 {
                        let d = f16::from_bits((word(r, j / 2) >> (16 * (j & 1))) as u16).to_f32();
                        sc[lane][j] = (d, d, -8.0 * d);
                    }
                }
            }
        }
        for j in 0..8 {
            for (k, v) in xv.iter_mut().enumerate().take(n) {
                let xp = x.as_ptr().add(k * cols + b * BLOCK + j * 32);
                *v = [_mm256_loadu_ps(xp), _mm256_loadu_ps(xp.add(8)), _mm256_loadu_ps(xp.add(16)), _mm256_loadu_ps(xp.add(24))];
            }
            let v = if fmt == Fmt::Q6K { 2 + j } else { 1 + j };
            for lane in 0..TILE {
                let q = _mm_loadu_si128(tile.as_ptr().add(at(b, v, lane)) as *const __m128i);
                let (lo, hi) = if fmt == Fmt::Q6K {
                    let hrec = tile.as_ptr().add(at(b, 10 + j / 2, lane)) as *const u32;
                    let w0 = *hrec.add((j % 2) * 2);
                    let w1 = *hrec.add((j % 2) * 2 + 1);
                    let shifts = _mm_setr_epi32(0, 2, 4, 6);
                    let three = _mm_set1_epi8(3);
                    let h0 = _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32(w0 as i32), shifts), three);
                    let h1 = _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32(w1 as i32), shifts), three);
                    let lo = _mm_or_si128(_mm_and_si128(q, m4), _mm_slli_epi16(h0, 4));
                    let hi = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q, 4), m4), _mm_slli_epi16(h1, 4));
                    (lo, hi)
                } else {
                    (_mm_and_si128(q, m4), _mm_and_si128(_mm_srli_epi16(q, 4), m4))
                };
                let (a, bb) = widen(lo);
                let (c, d) = widen(hi);
                let (sa, sb, off) = sc[lane][j];
                let (va, vb) = (_mm256_set1_ps(sa), _mm256_set1_ps(sb));
                for k in 0..n {
                    // dot32's operations, in its order
                    let xk = &xv[k];
                    let dl = _mm256_fmadd_ps(bb, xk[1], _mm256_mul_ps(a, xk[0]));
                    let dh = _mm256_fmadd_ps(d, xk[3], _mm256_mul_ps(c, xk[2]));
                    let acc = &mut accv[k][lane];
                    *acc = _mm256_fmadd_ps(dl, va, *acc);
                    *acc = _mm256_fmadd_ps(dh, vb, *acc);
                    offs[k][lane] += if fmt == Fmt::Q6K {
                        -32.0 * (sa * sx_half[k][j].0 + sb * sx_half[k][j].1)
                    } else {
                        off * sx[k][j]
                    };
                }
            }
        }
    }
    for (k, o) in out.iter_mut().enumerate() {
        for lane in 0..TILE {
            o[lane] = hsum(accv[k][lane]) + offs[k][lane];
        }
    }
}
