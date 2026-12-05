//! Routed experts on the CPU, read in place from the mmap'd GGUF (Qwen 4's
//! experts are ~20 GB, far beyond VRAM, and repacking them would double their
//! RAM footprint). Weights stay in ggml's own Q4_K / Q6_K blocks; activations
//! are quantized to Q8_K (int8 + one f32 scale per 256, plus 16-value sums)
//! and the dot products use AVX2 integer multiply-adds, as llama.cpp's CPU
//! backend does.

#![allow(unsafe_op_in_unsafe_fn)]

use crate::gguf::GgmlType;
use anyhow::{bail, Result};
use half::f16;
use rayon::prelude::*;
use std::arch::x86_64::*;

const QK: usize = 256;

/// One activation vector quantized in blocks of 256.
#[derive(Clone)]
pub struct Q8K {
    pub d: Vec<f32>,
    pub qs: Vec<i8>,
    /// sums of each 16 values
    pub bsums: Vec<i16>,
}

impl Q8K {
    pub fn new(x: &[f32]) -> Self {
        let nb = x.len() / QK;
        let mut q = Q8K { d: vec![0.0; nb], qs: vec![0; nb * QK], bsums: vec![0; nb * 16] };
        q.set(x);
        q
    }

    /// Requantize in place (same length).
    pub fn set(&mut self, x: &[f32]) {
        for (b, xb) in x.chunks_exact(QK).enumerate() {
            let (mut amax, mut max) = (0f32, 0f32);
            for &v in xb {
                if v.abs() > amax {
                    amax = v.abs();
                    max = v;
                }
            }
            let qs = &mut self.qs[b * QK..(b + 1) * QK];
            if amax == 0.0 {
                self.d[b] = 0.0;
                qs.fill(0);
                self.bsums[b * 16..(b + 1) * 16].fill(0);
                continue;
            }
            let iscale = -127.0 / max;
            for (q, &v) in qs.iter_mut().zip(xb) {
                *q = ((iscale * v).round() as i32).min(127) as i8;
            }
            for j in 0..16 {
                self.bsums[b * 16 + j] = qs[j * 16..j * 16 + 16].iter().map(|&v| v as i16).sum();
            }
            self.d[b] = 1.0 / iscale;
        }
    }
}

/// A stack of experts in one ggml tensor: [n][rows][cols].
#[derive(Clone, Copy)]
pub struct ExpertMat<'a> {
    pub ty: GgmlType,
    pub data: &'a [u8],
    pub rows: usize,
    pub cols: usize,
}

impl<'a> ExpertMat<'a> {
    pub fn new(ty: GgmlType, data: &'a [u8], rows: usize, cols: usize, n: usize) -> Result<Self> {
        if !matches!(ty, GgmlType::Q4_K | GgmlType::Q6_K) {
            bail!("CPU experts support Q4_K and Q6_K, not {ty:?}");
        }
        let m = Self { ty, data, rows, cols };
        anyhow::ensure!(cols % QK == 0 && data.len() == m.row_bytes() * rows * n, "expert tensor size mismatch");
        Ok(m)
    }
    fn row_bytes(&self) -> usize {
        self.cols / QK * if self.ty == GgmlType::Q4_K { 144 } else { 210 }
    }
    fn row(&self, expert: usize, r: usize) -> &'a [u8] {
        let rb = self.row_bytes();
        let at = (expert * self.rows + r) * rb;
        &self.data[at..at + rb]
    }
    #[inline]
    fn dot(&self, expert: usize, r: usize, x: &Q8K) -> f32 {
        let row = self.row(expert, r);
        // SAFETY: AVX2 is checked by `available` before any expert work.
        unsafe {
            if self.ty == GgmlType::Q4_K {
                dot_q4k(row, x)
            } else {
                dot_q6k(row, x)
            }
        }
    }
}

pub fn available() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum8(v: __m256) -> f32 {
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    _mm_cvtss_f32(s)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4k(row: &[u8], x: &Q8K) -> f32 {
    let m4 = _mm256_set1_epi8(0x0F);
    let mut acc = _mm256_setzero_ps();
    let mut acc_m = 0f32;
    for (b, blk) in row.chunks_exact(144).enumerate() {
        let yd = x.d[b];
        let d = yd * f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let dmin = yd * f16::from_le_bytes([blk[2], blk[3]]).to_f32();
        let s = &blk[4..16];
        let mut sc = [0i16; 8];
        let mut mn = [0i32; 8];
        for j in 0..8 {
            let (a, m) = if j < 4 {
                (s[j] & 63, s[j + 4] & 63)
            } else {
                ((s[j + 4] & 15) | ((s[j - 4] >> 6) << 4), (s[j + 4] >> 4) | ((s[j] >> 6) << 4))
            };
            sc[j] = a as i16;
            mn[j] = m as i32;
        }
        let bs = &x.bsums[b * 16..b * 16 + 16];
        let mut msum = 0i32;
        for j in 0..8 {
            msum += mn[j] * (bs[2 * j] as i32 + bs[2 * j + 1] as i32);
        }
        acc_m -= dmin * msum as f32;
        let q4 = blk.as_ptr().add(16);
        let q8 = x.qs.as_ptr().add(b * QK);
        let mut sumi = _mm256_setzero_si256();
        for j in 0..4 {
            let bits = _mm256_loadu_si256(q4.add(32 * j) as *const __m256i);
            let lo = _mm256_and_si256(bits, m4);
            let hi = _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4);
            let y_lo = _mm256_loadu_si256(q8.add(64 * j) as *const __m256i);
            let y_hi = _mm256_loadu_si256(q8.add(64 * j + 32) as *const __m256i);
            let p_lo = _mm256_madd_epi16(_mm256_set1_epi16(sc[2 * j]), _mm256_maddubs_epi16(lo, y_lo));
            let p_hi = _mm256_madd_epi16(_mm256_set1_epi16(sc[2 * j + 1]), _mm256_maddubs_epi16(hi, y_hi));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p_lo, p_hi));
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    hsum8(acc) + acc_m
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q6k(row: &[u8], x: &Q8K) -> f32 {
    let m4 = _mm256_set1_epi8(0x0F);
    let m2 = _mm256_set1_epi8(3);
    let m32 = _mm256_set1_epi8(32);
    let mut acc = _mm256_setzero_ps();
    for (b, blk) in row.chunks_exact(210).enumerate() {
        let d = x.d[b] * f16::from_le_bytes([blk[208], blk[209]]).to_f32();
        let scales = &blk[192..208];
        let mut q4 = blk.as_ptr();
        let mut qh = blk.as_ptr().add(128);
        let mut q8 = x.qs.as_ptr().add(b * QK);
        let mut sumi = _mm256_setzero_si256();
        for chunk in 0..2 {
            let b1 = _mm256_loadu_si256(q4 as *const __m256i);
            let b2 = _mm256_loadu_si256(q4.add(32) as *const __m256i);
            let bh = _mm256_loadu_si256(qh as *const __m256i);
            q4 = q4.add(64);
            qh = qh.add(32);
            let h = |sh: i32| -> __m256i {
                let v = match sh {
                    0 => bh,
                    2 => _mm256_srli_epi16(bh, 2),
                    4 => _mm256_srli_epi16(bh, 4),
                    _ => _mm256_srli_epi16(bh, 6),
                };
                _mm256_slli_epi16(_mm256_and_si256(v, m2), 4)
            };
            let w = [
                _mm256_or_si256(_mm256_and_si256(b1, m4), h(0)),
                _mm256_or_si256(_mm256_and_si256(b2, m4), h(2)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b1, 4), m4), h(4)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b2, 4), m4), h(6)),
            ];
            for (k, wk) in w.iter().enumerate() {
                let y = _mm256_loadu_si256(q8 as *const __m256i);
                q8 = q8.add(32);
                let p = _mm256_sub_epi16(_mm256_maddubs_epi16(*wk, y), _mm256_maddubs_epi16(m32, y));
                // 16 values per scale: the low 128 bits use one, the high another
                let si = chunk * 8 + k * 2;
                let s = _mm256_set_m128i(_mm_set1_epi16(scales[si + 1] as i8 as i16), _mm_set1_epi16(scales[si] as i8 as i16));
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(s, p));
            }
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    hsum8(acc)
}

/// One layer's routed experts: gate and up are [n][ff][e], down is [n][e][ff].
pub struct Experts<'a> {
    pub gate: ExpertMat<'a>,
    pub up: ExpertMat<'a>,
    pub down: ExpertMat<'a>,
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

/// A pointer that rayon tasks may share; each task writes disjoint elements.
#[derive(Clone, Copy)]
struct Shared(*mut f32);
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

/// Row ranges of about `want` tasks over `rows` rows, in multiples of 8.
fn chunk_rows(rows: usize, want: usize) -> usize {
    (rows.div_ceil(want.max(1)).div_ceil(8) * 8).clamp(8, rows.max(8))
}

impl Experts<'_> {
    /// out[t] = Σ_k w[t][k] · down_e(silu(gate_e(x_t)) * up_e(x_t)) for the
    /// experts `sel[t]` = [(expert, weight)] of each token. Each expert's
    /// weights are read once for all the tokens that chose it. Two parallel
    /// passes (gate/up, then down) with no per-task allocation: for one
    /// token the fork/join overhead, not DRAM, was most of the time.
    pub fn forward(&self, xs: &[&[f32]], sel: &[Vec<(usize, f32)>], out: &mut [Vec<f32>]) {
        let (ff, e) = (self.gate.rows, self.down.rows);
        let n_tok = xs.len();
        let qx: Vec<Q8K> = if n_tok == 1 { vec![Q8K::new(xs[0])] } else { xs.par_iter().map(|x| Q8K::new(x)).collect() };
        // (expert, token, weight) slots sorted by expert; groups are runs of one expert
        let mut slots: Vec<(usize, usize, f32)> = sel.iter().enumerate().flat_map(|(t, s)| s.iter().map(move |&(ex, w)| (ex, t, w))).collect();
        slots.sort_by_key(|s| s.0);
        let mut groups: Vec<(usize, std::ops::Range<usize>)> = vec![];
        for (i, s) in slots.iter().enumerate() {
            match groups.last_mut() {
                Some((ex, r)) if *ex == s.0 => r.end = i + 1,
                _ => groups.push((s.0, i..i + 1)),
            }
        }
        let threads = rayon::current_num_threads();

        // gate and up: [slot][ff]
        let mut hidden = vec![0f32; slots.len() * ff];
        let hp = Shared(hidden.as_mut_ptr());
        let rows = chunk_rows(ff, (3 * threads).div_ceil(groups.len().max(1)));
        let tasks: Vec<(usize, usize)> = (0..groups.len()).flat_map(|g| (0..ff).step_by(rows).map(move |r| (g, r))).collect();
        tasks.par_iter().for_each(|&(g, r0)| {
            let hp = hp;
            let (ex, range) = (groups[g].0, groups[g].1.clone());
            for r in r0..(r0 + rows).min(ff) {
                for si in range.clone() {
                    let q = &qx[slots[si].1];
                    let v = silu(self.gate.dot(ex, r, q)) * self.up.dot(ex, r, q);
                    // SAFETY: (si, r) belongs to this task alone
                    unsafe { *hp.0.add(si * ff + r) = v };
                }
            }
        });
        let qh: Vec<Q8K> = if slots.len() <= 16 {
            hidden.chunks_exact(ff).map(Q8K::new).collect()
        } else {
            hidden.par_chunks_exact(ff).map(Q8K::new).collect()
        };

        // down: tasks of output rows over every slot, written straight to `out`
        let outs: Vec<Shared> = out.iter_mut().map(|o| {
            o.fill(0.0);
            Shared(o.as_mut_ptr())
        }).collect();
        let rows = chunk_rows(e, 3 * threads);
        (0..e).step_by(rows).collect::<Vec<_>>().par_iter().for_each(|&r0| {
            let outs = &outs;
            for (si, &(ex, t, w)) in slots.iter().enumerate() {
                let o = outs[t];
                for r in r0..(r0 + rows).min(e) {
                    // SAFETY: rows r0.. of every token belong to this task alone
                    unsafe { *o.0.add(r) += w * self.down.dot(ex, r, &qh[si]) };
                }
            }
        });
    }
}

/// `vulcan exp-bench`: time `Experts::forward` over every layer's routed
/// experts with random routes and inputs, as decode (tokens = 1) or a batch.
pub fn bench(g: &crate::gguf::Gguf, tokens: usize, iters: usize, hot: usize) -> Result<()> {
    anyhow::ensure!(available(), "needs AVX2");
    let mut layers = vec![];
    for il in 0.. {
        let t = |n: &str| g.tensor(&format!("blk.{il}.ffn_{n}_exps.weight"));
        let (Some(gt), Some(ut), Some(dt)) = (t("gate"), t("up"), t("down")) else {
            if il < 200 { continue; } else { break; }
        };
        let (e, ff, n) = (gt.dims[0] as usize, gt.dims[1] as usize, gt.dims[2] as usize);
        let mat = |t: &crate::gguf::TensorInfo, r, c| ExpertMat::new(t.ty, g.data(t), r, c, n);
        layers.push((Experts { gate: mat(gt, ff, e)?, up: mat(ut, ff, e)?, down: mat(dt, e, ff)? }, n));
    }
    anyhow::ensure!(!layers.is_empty(), "no expert tensors");
    if let Some(n) = std::env::var("VULCAN_EXPBENCH_LAYERS").ok().and_then(|v| v.parse().ok()) {
        layers.truncate(n);
    }
    let e = layers[0].0.down.rows;
    let k = g.u(&format!("{}.expert_used_count", g.s("general.architecture").unwrap_or("")))? as usize;
    let mut seed = 1u64;
    let xs: Vec<Vec<f32>> = (0..tokens).map(|_| (0..e).map(|_| lcg(&mut seed)).collect()).collect();
    let xr: Vec<&[f32]> = xs.iter().map(|x| &x[..]).collect();
    let mut out = vec![vec![0f32; e]; tokens];
    let bytes: usize = layers.iter().map(|(l, _)| (l.gate.row_bytes() * l.gate.rows * 2 + l.down.row_bytes() * l.down.rows) * k).sum();
    for it in 0..iters + 2 {
        let t0 = std::time::Instant::now();
        for (l, n) in &layers {
            let sel: Vec<Vec<(usize, f32)>> = (0..tokens)
                .map(|_| {
                    let mut v: Vec<usize> = vec![];
                    while v.len() < k {
                        let x = ((lcg(&mut seed) + 0.5) * hot.min(*n) as f32) as usize % hot.min(*n);
                        if !v.contains(&x) { v.push(x); }
                    }
                    v.into_iter().map(|x| (x, 1.0 / k as f32)).collect()
                })
                .collect();
            l.forward(&xr, &sel, &mut out);
        }
        let dt = t0.elapsed().as_secs_f64();
        if it >= 2 {
            println!("{} layers x {tokens} tok: {:.2} ms ({:.1} GB/s at one read per expert slot)", layers.len(), dt * 1e3, bytes as f64 * tokens as f64 / dt / 1e9);
        }
    }
    Ok(())
}

fn lcg(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5
}

/// Softmax over the router logits, the top `k`, renormalised to sum to 1.
pub fn route(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let p: Vec<f32> = logits.iter().map(|&l| (l - max).exp()).collect();
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.select_nth_unstable_by(k - 1, |&a, &b| p[b].partial_cmp(&p[a]).unwrap().then(a.cmp(&b)));
    let mut top: Vec<(usize, f32)> = idx[..k].iter().map(|&i| (i, p[i])).collect();
    top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let s: f32 = top.iter().map(|t| t.1).sum();
    top.iter_mut().for_each(|t| t.1 /= s);
    top
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::repack::dequantize_row;

    #[test]
    fn dots_match_dequantized() {
        if !available() {
            return;
        }
        let mut seed = 7u64;
        let x: Vec<f32> = (0..512).map(|_| lcg(&mut seed)).collect();
        let q = Q8K::new(&x);
        for (ty, bb) in [(GgmlType::Q4_K, 144usize), (GgmlType::Q6_K, 210)] {
            // random bytes with sane f16 scales
            let mut row = vec![0u8; 2 * bb];
            for b in row.iter_mut() {
                *b = (lcg(&mut seed).abs() * 512.0) as u8;
            }
            for blk in row.chunks_exact_mut(bb) {
                let d = f16::from_f32(0.01).to_le_bytes();
                if ty == GgmlType::Q4_K {
                    blk[0..2].copy_from_slice(&d);
                    blk[2..4].copy_from_slice(&f16::from_f32(0.005).to_le_bytes());
                } else {
                    blk[208..210].copy_from_slice(&d);
                }
            }
            let mut w = vec![0f32; 512];
            dequantize_row(ty, &row, &mut w).unwrap();
            let want: f32 = w.iter().zip(&x).map(|(a, b)| a * b).sum();
            let m = ExpertMat { ty, data: &row, rows: 1, cols: 512 };
            let got = m.dot(0, 0, &q);
            let scale: f32 = w.iter().zip(&x).map(|(a, b)| (a * b).abs()).sum();
            assert!((got - want).abs() < 0.02 * scale, "{ty:?}: {got} vs {want} (scale {scale})");
        }
    }
}
