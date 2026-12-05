//! Rewrites ggml quantized matrices into the layout shaders/weights.glsl reads:
//! rows are grouped in tiles of 64 (one GCN wave) and each block record is a
//! sequence of uvec4s interleaved across the 64 lanes:
//!   word[((tile * n_blocks + block) * REC + v) * 64 + lane]   (in uvec4s)
//! Nothing is re-quantized; the integers and scales are only moved.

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
            GgmlType::Q8_0 => Fmt::Q80,
            GgmlType::F16 | GgmlType::BF16 => Fmt::F16,
            GgmlType::F32 => Fmt::F32,
            o => bail!("no matmul kernel for tensor type {o:?} (supported: Q4_K, Q6_K, Q4_0, Q8_0)"),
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

pub fn packed_bytes(fmt: Fmt, rows: usize, cols: usize) -> usize {
    rows.div_ceil(TILE) * TILE * (cols / BLOCK) * fmt.rec() * 16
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
    let n_blocks = cols / BLOCK;
    let tile_bytes = TILE * n_blocks * fmt.rec() * 16;
    assert_eq!(out.len(), packed_bytes(fmt, rows, cols));
    let n_tiles = rows.div_ceil(TILE);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let per = n_tiles.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (c, chunk) in out.chunks_mut(per * tile_bytes).enumerate() {
            s.spawn(move || repack_tiles(fmt, rows, n_blocks, src, chunk, c * per));
        }
    });
}

/// `repack` on the calling thread (for many small matrices at once).
pub fn repack_serial(fmt: Fmt, rows: usize, cols: usize, src: &[u8], out: &mut [u8]) {
    assert_eq!(out.len(), packed_bytes(fmt, rows, cols));
    repack_tiles(fmt, rows, cols / BLOCK, src, out, 0);
}

/// Fill `out` with the tiles from `first_tile` on.
fn repack_tiles(fmt: Fmt, rows: usize, n_blocks: usize, src: &[u8], out: &mut [u8], first_tile: usize) {
    let sbb = fmt.src_block_bytes();
    let rec = fmt.rec();
    let tile_bytes = TILE * n_blocks * rec * 16;
    let mut recbuf = vec![[0u32; 4]; rec];
    for (ti, tile) in out.chunks_mut(tile_bytes).enumerate() {
        let t = first_tile + ti;
        for lane in 0..TILE {
            let row = t * TILE + lane;
            if row >= rows {
                continue;
            }
            for b in 0..n_blocks {
                let off = (row * n_blocks + b) * sbb;
                block_record(fmt, &src[off..off + sbb], &mut recbuf);
                for (v, words) in recbuf.iter().enumerate() {
                    let at = ((b * rec + v) * TILE + lane) * 16;
                    for (k, w) in words.iter().enumerate() {
                        tile[at + 4 * k..at + 4 * k + 4].copy_from_slice(&w.to_le_bytes());
                    }
                }
            }
        }
    }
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
