//! Rewrites ggml quantized matrices into the layout shaders/weights.glsl reads:
//! rows are grouped in tiles of 64 (one GCN wave) and each block record is a
//! sequence of uvec4s interleaved across the 64 lanes:
//!   word[((tile * n_blocks + block) * REC + v) * 64 + lane]   (in uvec4s)
//! Nothing is re-quantized; the integers and scales are only moved.
//!
//! A Q4_0/Q8_0 row whose width is not a multiple of 256 (Qwen2.5 0.5B: 896)
//! ends in a partial block. Those blocks are stored after all the full ones,
//! one record per tile (`[((n_tiles * n_full + tile) * REC + v) * 64 + lane]`),
//! zero-padded, and read by the shader's tail path (TAIL in matmul.comp), so
//! the layout and kernels of full-block matrices are unchanged.

use crate::gguf::GgmlType;
use anyhow::{bail, Result};
use half::f16;

pub const TILE: usize = 64;
pub const BLOCK: usize = 256;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Fmt {
    Q4K = 0,
    Q6K = 1,
    Q40 = 2,
    Q80 = 3,
    /// unquantized, for small matrices stored as F16 / BF16 / F32 (converted to f16)
    F16 = 4,
    F32 = 5,
}

impl Fmt {
    pub fn from_type(t: GgmlType) -> Result<Self> {
        Ok(match t {
            GgmlType::Q4_K => Fmt::Q4K,
            GgmlType::Q6_K => Fmt::Q6K,
            GgmlType::Q4_0 => Fmt::Q40,
            // Q5_0 is converted at load, exactly: see `q5_0_to_q8_0`
            GgmlType::Q8_0 | GgmlType::Q5_0 => Fmt::Q80,
            GgmlType::F16 | GgmlType::BF16 => Fmt::F16,
            GgmlType::F32 => Fmt::F32,
            o => bail!("no matmul kernel for tensor type {o:?} (supported: Q4_K, Q6_K, Q4_0, Q5_0, Q8_0, F16, BF16, F32)"),
        })
    }
    /// uvec4s per block record.
    pub fn rec(self) -> usize {
        match self {
            Fmt::Q4K | Fmt::Q40 => 9,
            Fmt::Q6K => 14,
            Fmt::Q80 => 17,
            Fmt::F16 => 32,
            Fmt::F32 => 64,
        }
    }
    pub fn src_block_bytes(self) -> usize {
        match self {
            Fmt::Q4K => 144,
            Fmt::Q6K => 210,
            Fmt::Q40 => 8 * 18,
            Fmt::Q80 => 8 * 34,
            // the loader hands these over already converted
            Fmt::F16 => 512,
            Fmt::F32 => 1024,
        }
    }
}

/// Blocks per row, counting a partial last one.
pub fn n_blocks(cols: usize) -> usize {
    cols.div_ceil(BLOCK)
}

/// 32-column groups in the partial last block of a row (0: none).
pub fn tail(cols: usize) -> usize {
    cols % BLOCK / 32
}

pub fn packed_bytes(fmt: Fmt, rows: usize, cols: usize) -> usize {
    rows.div_ceil(TILE) * TILE * n_blocks(cols) * fmt.rec() * 16
}

/// Q5_0 blocks rewritten as Q8_0 with the same scale. Every Q5_0 weight is
/// d * (q - 16) with q in 0..32, so the int8 q - 16 holds it exactly.
pub fn q5_0_to_q8_0(src: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() / 22 * 34);
    for b in src.chunks_exact(22) {
        let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
        out.extend_from_slice(&b[0..2]);
        for half in 0..2 {
            for i in 0..16 {
                let nib = if half == 0 { b[6 + i] & 15 } else { b[6 + i] >> 4 };
                let q = nib | (((qh >> (16 * half + i)) & 1) << 4) as u8;
                out.push((q as i8 - 16) as u8);
            }
        }
    }
    out
}

fn put_nibble(w: &mut [u32; 4], i: usize, v: u8) {
    // weight i of 32: word (i%16)/4, byte i%4, low nibble for i<16
    w[(i % 16) / 4] |= (v as u32) << (8 * (i % 4) + 4 * (i / 16));
}

fn block_record(fmt: Fmt, src: &[u8], out: &mut [[u32; 4]]) {
    let le = |o: usize| u32::from_le_bytes(src[o..o + 4].try_into().unwrap());
    match fmt {
        // record v holds values 4v..4v+3 (F32) or 8v..8v+7 (F16), in order
        Fmt::F16 | Fmt::F32 => {
            for (v, r) in out.iter_mut().enumerate() {
                *r = [le(16 * v), le(16 * v + 4), le(16 * v + 8), le(16 * v + 12)];
            }
        }
        Fmt::Q40 => {
            // 8 x [d][16 nibble bytes: weight i low, weight i+16 high]
            out[0] = [0; 4];
            for j in 0..8 {
                let b = &src[j * 18..(j + 1) * 18];
                out[0][j / 2] |= (u16::from_le_bytes([b[0], b[1]]) as u32) << (16 * (j % 2));
                let mut w = [0u32; 4];
                for i in 0..32 {
                    let byte = b[2 + i % 16];
                    put_nibble(&mut w, i, if i < 16 { byte & 15 } else { byte >> 4 });
                }
                out[1 + j] = w;
            }
        }
        Fmt::Q80 => {
            // 8 x [d: f16][32 int8]; stored as [8 scales][8 x (weights 0..15, 16..31)],
            // each weight as q + 128 so the shader can read unsigned bytes
            out[0] = [0; 4];
            for j in 0..8 {
                let b = &src[j * 34..(j + 1) * 34];
                out[0][j / 2] |= (u16::from_le_bytes([b[0], b[1]]) as u32) << (16 * (j % 2));
                for half in 0..2 {
                    let mut w = [0u32; 4];
                    for i in 0..16 {
                        let q = (b[2 + half * 16 + i] as i8 as i32 + 128) as u32;
                        w[i / 4] |= q << (8 * (i % 4));
                    }
                    out[1 + 2 * j + half] = w;
                }
            }
        }
        Fmt::Q4K => {
            // [d, dmin][12 scale bytes][128 nibble bytes]
            out[0] = [le(0), le(4), le(8), le(12)];
            let q = &src[16..144];
            for j in 0..8 {
                let mut w = [0u32; 4];
                for i in 0..32 {
                    let byte = q[(j / 2) * 32 + i];
                    put_nibble(&mut w, i, if j % 2 == 0 { byte & 15 } else { byte >> 4 });
                }
                out[1 + j] = w;
            }
        }
        Fmt::Q6K => {
            // [128 low-nibble bytes][64 high-bit bytes][16 int8 scales][d]
            let (ql, qh, sc) = (&src[0..128], &src[128..192], &src[192..208]);
            let d = f16::from_le_bytes([src[208], src[209]]).to_f32();
            for k in 0..4 {
                out[0][k] = u32::from_le_bytes(sc[4 * k..4 * k + 4].try_into().unwrap());
            }
            out[1] = [d.to_bits(), 0, 0, 0];
            for r in out[10..14].iter_mut() {
                *r = [0; 4];
            }
            for p in 0..8 {
                let (chunk, half) = (p / 4, p % 4);
                let mut w = [0u32; 4];
                for i in 0..32 {
                    let pos = half * 32 + i; // within the 128-weight chunk
                    let l = pos % 32;
                    let col = pos / 32; // 0..4
                    let byte = ql[chunk * 64 + l + 32 * (col % 2)];
                    let lo = if col < 2 { byte & 15 } else { byte >> 4 };
                    let hi = (qh[chunk * 32 + l] >> (2 * col)) & 3;
                    put_nibble(&mut w, i, lo);
                    // high bits: word (i/16) of this pair, byte i%4, 2-bit slot (i%16)/4
                    let word = (p % 2) * 2 + i / 16;
                    out[10 + p / 2][word] |= (hi as u32) << (8 * (i % 4) + 2 * ((i % 16) / 4));
                }
                out[2 + p] = w;
            }
        }
    }
}

/// Repack a whole `rows x cols` matrix into `out` (`packed_bytes` long), in parallel.
pub fn repack(fmt: Fmt, rows: usize, cols: usize, src: &[u8], out: &mut [u8]) {
    repack_on(std::thread::available_parallelism().map_or(4, |n| n.get()), fmt, rows, cols, src, out)
}

/// `repack` on one thread (many small matrices at once, Qwen 4's expert cache).
pub fn repack_serial(fmt: Fmt, rows: usize, cols: usize, src: &[u8], out: &mut [u8]) {
    repack_on(1, fmt, rows, cols, src, out)
}

fn repack_on(threads: usize, fmt: Fmt, rows: usize, cols: usize, src: &[u8], out: &mut [u8]) {
    let (full, tail) = (cols / BLOCK, tail(cols));
    assert!(tail == 0 || matches!(fmt, Fmt::Q40 | Fmt::Q80), "{fmt:?} rows must be whole 256-column blocks");
    let sbb = fmt.src_block_bytes();
    let sub = sbb / 8; // source bytes per 32 columns (Q4_0/Q8_0)
    let row_bytes = full * sbb + tail * sub;
    assert!(src.len() >= rows * row_bytes);
    let rec = fmt.rec();
    let rec_bytes = TILE * rec * 16; // one block of one tile
    assert_eq!(out.len(), packed_bytes(fmt, rows, cols));
    let n_tiles = rows.div_ceil(TILE);
    let per = n_tiles.div_ceil(threads).max(1);
    let write = |dst: &mut [u8], words: &[[u32; 4]], lane: usize| {
        for (v, w4) in words.iter().enumerate() {
            let at = (v * TILE + lane) * 16;
            for (k, w) in w4.iter().enumerate() {
                dst[at + 4 * k..at + 4 * k + 4].copy_from_slice(&w.to_le_bytes());
            }
        }
    };
    std::thread::scope(|s| {
        // full blocks of every tile, then the partial blocks of every tile
        let (mut main, mut ends) = out.split_at_mut(n_tiles * full * rec_bytes);
        let mut t0 = 0;
        while t0 < n_tiles {
            let n = per.min(n_tiles - t0);
            let (m, m_rest) = std::mem::take(&mut main).split_at_mut(n * full * rec_bytes);
            let (e, e_rest) = std::mem::take(&mut ends).split_at_mut(if tail > 0 { n * rec_bytes } else { 0 });
            (main, ends) = (m_rest, e_rest);
            s.spawn(move || {
                let mut recbuf = vec![[0u32; 4]; rec];
                let mut padded = vec![0u8; sbb];
                for ti in 0..n {
                    for lane in 0..TILE {
                        let row = (t0 + ti) * TILE + lane;
                        if row >= rows {
                            continue;
                        }
                        let r = &src[row * row_bytes..(row + 1) * row_bytes];
                        for b in 0..full {
                            block_record(fmt, &r[b * sbb..(b + 1) * sbb], &mut recbuf);
                            write(&mut m[(ti * full + b) * rec_bytes..], &recbuf, lane);
                        }
                        if tail > 0 {
                            // zero scales and weights past the row's end (never read)
                            padded[..tail * sub].copy_from_slice(&r[full * sbb..]);
                            block_record(fmt, &padded, &mut recbuf);
                            write(&mut e[ti * rec_bytes..], &recbuf, lane);
                        }
                    }
                }
            });
            t0 += n;
        }
    });
}

/// Unquantized source data in the byte form `repack` expects for `Fmt::F16` /
/// `Fmt::F32`: F32 stays F32 (or becomes f16), F16 and BF16 become f16.
pub fn float_source(ty: GgmlType, src: &[u8], to: Fmt) -> Result<Vec<u8>> {
    let n = src.len() / ty.block().1;
    let mut f = vec![0f32; n];
    dequantize_row(ty, src, &mut f)?;
    Ok(match to {
        Fmt::F32 => f.iter().flat_map(|v| v.to_le_bytes()).collect(),
        Fmt::F16 => f.iter().flat_map(|v| f16::from_f32(*v).to_le_bytes()).collect(),
        o => bail!("{o:?} is not a float format"),
    })
}

/// Reference decoder for the *original* ggml layout: used for token embeddings
/// on the CPU and as ground truth in `selftest`.
pub fn dequantize_row(ty: GgmlType, src: &[u8], out: &mut [f32]) -> Result<()> {
    let h = |b: &[u8], o: usize| f16::from_le_bytes([b[o], b[o + 1]]).to_f32();
    match ty {
        GgmlType::F32 => {
            for (o, c) in out.iter_mut().zip(src.chunks_exact(4)) {
                *o = f32::from_le_bytes(c.try_into()?);
            }
        }
        GgmlType::Q4_0 => {
            for (b, y) in src.chunks_exact(18).zip(out.chunks_exact_mut(32)) {
                let d = h(b, 0);
                for i in 0..16 {
                    y[i] = d * ((b[2 + i] & 15) as i32 - 8) as f32;
                    y[i + 16] = d * ((b[2 + i] >> 4) as i32 - 8) as f32;
                }
            }
        }
        GgmlType::Q5_0 => {
            for (b, y) in src.chunks_exact(22).zip(out.chunks_exact_mut(32)) {
                let d = h(b, 0);
                let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
                for i in 0..16 {
                    let lo = (b[6 + i] & 15) as u32 | ((qh >> i) & 1) << 4;
                    let hi = (b[6 + i] >> 4) as u32 | ((qh >> (i + 16)) & 1) << 4;
                    y[i] = d * (lo as i32 - 16) as f32;
                    y[i + 16] = d * (hi as i32 - 16) as f32;
                }
            }
        }
        GgmlType::Q8_0 => {
            for (b, y) in src.chunks_exact(34).zip(out.chunks_exact_mut(32)) {
                let d = h(b, 0);
                for i in 0..32 {
                    y[i] = d * (b[2 + i] as i8) as f32;
                }
            }
        }
        GgmlType::Q4_K => {
            for (b, y) in src.chunks_exact(144).zip(out.chunks_exact_mut(BLOCK)) {
                let (d, dmin) = (h(b, 0), h(b, 2));
                let sc = &b[4..16];
                let q = &b[16..];
                for j in 0..8 {
                    let (s, m) = if j < 4 {
                        (sc[j] & 63, sc[j + 4] & 63)
                    } else {
                        ((sc[j + 4] & 15) | ((sc[j - 4] >> 6) << 4), (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4))
                    };
                    for i in 0..32 {
                        let byte = q[(j / 2) * 32 + i];
                        let v = if j % 2 == 0 { byte & 15 } else { byte >> 4 };
                        y[j * 32 + i] = d * s as f32 * v as f32 - dmin * m as f32;
                    }
                }
            }
        }
        GgmlType::Q6_K => {
            for (b, y) in src.chunks_exact(210).zip(out.chunks_exact_mut(BLOCK)) {
                let d = h(b, 208);
                for pos in 0..BLOCK {
                    let (chunk, p) = (pos / 128, pos % 128);
                    let (l, col) = (p % 32, p / 32);
                    let byte = b[chunk * 64 + l + 32 * (col % 2)];
                    let lo = if col < 2 { byte & 15 } else { byte >> 4 };
                    let hi = (b[128 + chunk * 32 + l] >> (2 * col)) & 3;
                    let q = (lo | (hi << 4)) as i32 - 32;
                    y[pos] = d * (b[192 + pos / 16] as i8) as f32 * q as f32;
                }
            }
        }
        GgmlType::IQ4_NL => {
            // like Q4_0, but the nibble indexes a non-linear table
            const K: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
            for (b, y) in src.chunks_exact(18).zip(out.chunks_exact_mut(32)) {
                let d = h(b, 0);
                for i in 0..16 {
                    y[i] = d * K[(b[2 + i] & 15) as usize] as f32;
                    y[i + 16] = d * K[(b[2 + i] >> 4) as usize] as f32;
                }
            }
        }
        GgmlType::F16 => {
            for (o, c) in out.iter_mut().zip(src.chunks_exact(2)) {
                *o = f16::from_le_bytes([c[0], c[1]]).to_f32();
            }
        }
        GgmlType::BF16 => {
            for (o, c) in out.iter_mut().zip(src.chunks_exact(2)) {
                *o = f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16);
            }
        }
        o => bail!("cannot dequantize {o:?}"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic bytes for `n` 32-weight blocks of `sub` bytes, with a
    /// finite f16 scale in the first two bytes of each.
    fn blocks(n: usize, sub: usize, seed: u32) -> Vec<u8> {
        let mut s = seed;
        let mut v: Vec<u8> = (0..n * sub)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 24) as u8
            })
            .collect();
        for (i, b) in v.chunks_exact_mut(sub).enumerate() {
            b[..2].copy_from_slice(&f16::from_f32(0.01 + i as f32 * 1e-4).to_le_bytes());
        }
        v
    }

    /// Weight (row, col) read back from the packed layout (Q4_0 / Q8_0).
    fn packed_weight(fmt: Fmt, packed: &[u8], rows: usize, cols: usize, row: usize, col: usize) -> f32 {
        let (full, rec) = (cols / BLOCK, fmt.rec());
        let (tile, lane, b, j, i) = (row / TILE, row % TILE, col / BLOCK, col % BLOCK / 32, col % 32);
        let rec0 = if b < full { tile * full + b } else { rows.div_ceil(TILE) * full + tile };
        let word = |v: usize, k: usize| {
            let at = ((rec0 * rec + v) * TILE + lane) * 16 + 4 * k;
            u32::from_le_bytes(packed[at..at + 4].try_into().unwrap())
        };
        let d = f16::from_bits((word(0, j / 2) >> (16 * (j % 2))) as u16).to_f32();
        match fmt {
            Fmt::Q40 => {
                let nib = (word(1 + j, (i % 16) / 4) >> (8 * (i % 4) + 4 * (i / 16))) & 15;
                d * (nib as f32 - 8.0)
            }
            Fmt::Q80 => {
                let q = (word(1 + 2 * j + i / 16, (i % 16) / 4) >> (8 * (i % 4))) & 255;
                d * (q as f32 - 128.0)
            }
            _ => unreachable!(),
        }
    }

    #[test]
    fn q5_0_converts_exactly() {
        let src = blocks(28, 22, 7);
        let (mut a, mut b) = (vec![0f32; 28 * 32], vec![0f32; 28 * 32]);
        dequantize_row(GgmlType::Q5_0, &src, &mut a).unwrap();
        dequantize_row(GgmlType::Q8_0, &q5_0_to_q8_0(&src), &mut b).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn partial_blocks_round_trip() {
        for (fmt, ty, sub) in [(Fmt::Q40, GgmlType::Q4_0, 18), (Fmt::Q80, GgmlType::Q8_0, 34)] {
            for (rows, cols) in [(70, 896), (64, 128), (3, 512), (130, 1056)] {
                let src = blocks(rows * cols / 32, sub, cols as u32);
                let mut packed = vec![0u8; packed_bytes(fmt, rows, cols)];
                repack(fmt, rows, cols, &src, &mut packed);
                let rb = src.len() / rows;
                let mut want = vec![0f32; cols];
                for row in 0..rows {
                    dequantize_row(ty, &src[row * rb..(row + 1) * rb], &mut want).unwrap();
                    for (col, &w) in want.iter().enumerate() {
                        assert_eq!(packed_weight(fmt, &packed, rows, cols, row, col), w, "{fmt:?} {rows}x{cols} ({row}, {col})");
                    }
                }
            }
        }
    }
}
