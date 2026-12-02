//! Liquid AI's LFM2 / LFM2.5 on the CPU: a reference decoder for the text path
//! of the Ollama `d1` (causal LM, answers read from next-token logits) and
//! `d1-omni` (bidirectional trunk + decision head over `<|mask|>` markers)
//! decision models. See `docs/lfm2-notes.md` for the file layout.
//!
//! Everything is f32 and straightforward on purpose: this is the ground truth
//! a GPU port is checked against. Weights stay in the mmap'd GGUF (Q8_0, F16,
//! F32 or BF16) and rows are dequantized on the fly.
//!
//! The decision readout is behind [`Readout`]: a state plus one typed question
//! in, one logit per option out (softmax them for probabilities).

use crate::gguf::{GgmlType, Gguf, TensorInfo};
use crate::tokenizer::Tokenizer;
use anyhow::{bail, ensure, Context, Result};
use half::{bf16, f16};
use rayon::prelude::*;
use serde_json::Value;
use std::path::{Path, PathBuf};

// ---------------------------------------------------------------- weights

/// A row-major weight matrix inside the GGUF map: `rows` outputs of `cols` inputs.
struct Mat<'g> {
    ty: GgmlType,
    rows: usize,
    cols: usize,
    data: &'g [u8],
}

impl<'g> Mat<'g> {
    fn new(g: &'g Gguf, name: &str) -> Result<Self> {
        let t = g.tensor(name).with_context(|| format!("missing tensor {name}"))?;
        ensure!(t.dims.len() == 2, "{name}: expected a matrix, got dims {:?}", t.dims);
        Self::check(t)?;
        let (cols, rows) = (t.dims[0] as usize, t.dims[1] as usize);
        let (be, _) = t.ty.block();
        ensure!(cols % be == 0, "{name}: {cols} columns not a multiple of the block size");
        Ok(Self { ty: t.ty, rows, cols, data: g.data(t) })
    }

    fn check(t: &TensorInfo) -> Result<()> {
        ensure!(
            matches!(t.ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 | GgmlType::Q8_0),
            "{}: quantization {:?} is not supported by the LFM2 reference (F32, F16, BF16, Q8_0 only)",
            t.name,
            t.ty
        );
        Ok(())
    }

    fn row_bytes(&self) -> usize {
        let (be, bb) = self.ty.block();
        self.cols / be * bb
    }

    fn dequant_row(&self, r: usize, out: &mut [f32]) {
        let rb = self.row_bytes();
        dequant(self.ty, &self.data[r * rb..(r + 1) * rb], out);
    }

    /// `x` is n × cols; returns n × rows.
    fn matmul(&self, x: &[f32], n: usize) -> Vec<f32> {
        debug_assert_eq!(x.len(), n * self.cols);
        let mut t = vec![0f32; self.rows * n];
        t.par_chunks_mut(n).enumerate().for_each_init(
            || vec![0f32; self.cols],
            |buf, (r, out)| {
                self.dequant_row(r, buf);
                for (i, o) in out.iter_mut().enumerate() {
                    *o = dot(buf, &x[i * self.cols..(i + 1) * self.cols]);
                }
            },
        );
        if n == 1 {
            return t;
        }
        let mut y = vec![0f32; n * self.rows];
        for r in 0..self.rows {
            for i in 0..n {
                y[i * self.rows + r] = t[r * n + i];
            }
        }
        y
    }
}

fn dequant(ty: GgmlType, src: &[u8], out: &mut [f32]) {
    match ty {
        GgmlType::F32 => {
            for (o, c) in out.iter_mut().zip(src.chunks_exact(4)) {
                *o = f32::from_le_bytes(c.try_into().unwrap());
            }
        }
        GgmlType::F16 => {
            for (o, c) in out.iter_mut().zip(src.chunks_exact(2)) {
                *o = f16::from_le_bytes([c[0], c[1]]).to_f32();
            }
        }
        GgmlType::BF16 => {
            for (o, c) in out.iter_mut().zip(src.chunks_exact(2)) {
                *o = bf16::from_le_bytes([c[0], c[1]]).to_f32();
            }
        }
        GgmlType::Q8_0 => {
            // 34 bytes: f16 scale, 32 × i8
            for (o, b) in out.chunks_exact_mut(32).zip(src.chunks_exact(34)) {
                let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
                for (v, &q) in o.iter_mut().zip(&b[2..]) {
                    *v = d * (q as i8) as f32;
                }
            }
        }
        _ => unreachable!("checked at load"),
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum::<f32>() + tail
}

/// A whole small tensor as f32.
fn vec_of(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensor(name).with_context(|| format!("missing tensor {name}"))?;
    Mat::check(t)?;
    let mut v = vec![0f32; t.n_elems() as usize];
    dequant(t.ty, g.data(t), &mut v);
    Ok(v)
}

// ---------------------------------------------------------------- math

fn rms_norm(x: &mut [f32], w: &[f32], eps: f32) {
    let ss = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1.0 / (ss + eps).sqrt();
    for (v, w) in x.iter_mut().zip(w) {
        *v = *v * s * w;
    }
}

fn layer_norm(x: &mut [f32], w: &[f32], b: &[f32], eps: f32) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let s = 1.0 / (var + eps).sqrt();
    for ((v, w), b) in x.iter_mut().zip(w).zip(b) {
        *v = (*v - mean) * s * w + b;
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// erf, Abramowitz & Stegun 7.1.26 refined by one Newton-free rational step is
/// overkill here; the plain form is good to 1.5e-7.
fn erf(x: f32) -> f32 {
    let s = x.signum();
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * (-x * x).exp();
    s * y
}

fn gelu_erf(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2))
}

fn softmax(v: &mut [f32]) {
    let m = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut s = 0.0;
    for x in v.iter_mut() {
        *x = (*x - m).exp();
        s += *x;
    }
    for x in v.iter_mut() {
        *x /= s;
    }
}

fn add_bias(y: &mut [f32], b: &[f32]) {
    for row in y.chunks_exact_mut(b.len()) {
        for (v, b) in row.iter_mut().zip(b) {
            *v += b;
        }
    }
}

/// Attention over `nk` cached keys for `nq` queries whose first position is
/// `pos0`. q: nq × h·hd, k and v: nk × kvh·hd. Causal queries see keys 0..=pos.
#[allow(clippy::too_many_arguments)]
fn attend(q: &[f32], k: &[f32], v: &[f32], nq: usize, nk: usize, h: usize, kvh: usize, hd: usize, pos0: usize, causal: bool) -> Vec<f32> {
    let mut out = vec![0f32; nq * h * hd];
    let group = h / kvh;
    let scale = 1.0 / (hd as f32).sqrt();
    out.par_chunks_mut(hd).enumerate().for_each(|(idx, o)| {
        let (i, head) = (idx / h, idx % h);
        let kv = head / group;
        let limit = if causal { pos0 + i + 1 } else { nk };
        let qr = &q[(i * h + head) * hd..][..hd];
        let mut s: Vec<f32> = (0..limit).map(|j| dot(qr, &k[(j * kvh + kv) * hd..][..hd]) * scale).collect();
        softmax(&mut s);
        for (j, p) in s.iter().enumerate() {
            let vr = &v[(j * kvh + kv) * hd..][..hd];
            for (a, b) in o.iter_mut().zip(vr) {
                *a += p * b;
            }
        }
    });
    out
}

// ---------------------------------------------------------------- the LFM2 stack

#[derive(Debug, Clone)]
pub struct Config {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    /// per layer; 0 marks a short-convolution layer
    pub n_kv: Vec<usize>,
    #[allow(dead_code)]
    pub n_ff: Vec<usize>,
    pub head_dim: usize,
    pub rope_base: f32,
    pub eps: f32,
    pub n_vocab: usize,
    pub l_cache: usize,
    /// false for d1-omni's encoder trunk
    pub causal: bool,
    /// trailing blocks that belong to the decision head (d1-omni: 2)
    pub head_blocks: usize,
}

impl Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch = g.s("general.architecture").unwrap_or("?");
        ensure!(arch == "lfm2", "architecture {arch}, not lfm2");
        let u = |k: &str| g.u(&format!("lfm2.{k}")).map(|v| v as usize);
        let n_layer = u("block_count")?;
        let n_embd = u("embedding_length")?;
        let n_head = u("attention.head_count")?;
        let per_layer = |k: &str| -> Result<Vec<usize>> {
            let v = g.get(&format!("lfm2.{k}")).with_context(|| format!("missing lfm2.{k}"))?;
            Ok(match v.as_arr() {
                Some(a) => a.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect(),
                None => vec![v.as_u64().unwrap_or(0) as usize; n_layer],
            })
        };
        let n_kv = per_layer("attention.head_count_kv")?;
        let n_ff = per_layer("feed_forward_length")?;
        ensure!(n_kv.len() == n_layer && n_ff.len() == n_layer, "per-layer arrays do not match block_count");
        let head_dim = u("attention.key_length").unwrap_or(n_embd / n_head);
        Ok(Self {
            n_layer,
            n_embd,
            n_head,
            n_kv,
            n_ff,
            head_dim,
            rope_base: g.f("lfm2.rope.freq_base").unwrap_or(1e6),
            eps: g.f("lfm2.attention.layer_norm_rms_epsilon").unwrap_or(1e-5),
            n_vocab: g.tensor("token_embd.weight").context("no token_embd.weight")?.dims[1] as usize,
            l_cache: u("shortconv.l_cache").unwrap_or(3),
            causal: g.get("lfm2.attention.causal").and_then(|v| v.as_u64()).map(|v| v != 0).unwrap_or(true),
            head_blocks: u("decision.block_count").unwrap_or(0),
        })
    }

    pub fn trunk_layers(&self) -> usize {
        self.n_layer - self.head_blocks
    }
}

enum Op<'g> {
    Conv { in_proj: Mat<'g>, out_proj: Mat<'g>, /* d × 3, tap-minor */ taps: Vec<f32> },
    Attn { q: Mat<'g>, k: Mat<'g>, v: Mat<'g>, o: Mat<'g>, q_norm: Vec<f32>, k_norm: Vec<f32>, n_kv: usize },
}

struct Block<'g> {
    op: Op<'g>,
    op_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    gate: Mat<'g>,
    up: Mat<'g>,
    down: Mat<'g>,
}

/// What a layer carries from one chunk of tokens to the next.
pub enum LayerState {
    /// the last two inputs of the convolution (2 × d), oldest first
    Conv(Vec<f32>),
    Attn { k: Vec<f32>, v: Vec<f32> },
}

pub struct State {
    layers: Vec<LayerState>,
    pub len: usize,
}

pub struct Lfm2<'g> {
    pub cfg: Config,
    embd: Mat<'g>,
    out_norm: Vec<f32>,
    blocks: Vec<Block<'g>>,
}

impl<'g> Lfm2<'g> {
    pub fn load(g: &'g Gguf) -> Result<Self> {
        let cfg = Config::from_gguf(g)?;
        let mut blocks = Vec::new();
        for il in 0..cfg.trunk_layers() {
            let n = |s: &str| format!("blk.{il}.{s}");
            let op = if cfg.n_kv[il] > 0 {
                Op::Attn {
                    q: Mat::new(g, &n("attn_q.weight"))?,
                    k: Mat::new(g, &n("attn_k.weight"))?,
                    v: Mat::new(g, &n("attn_v.weight"))?,
                    o: Mat::new(g, &n("attn_output.weight"))?,
                    q_norm: vec_of(g, &n("attn_q_norm.weight"))?,
                    k_norm: vec_of(g, &n("attn_k_norm.weight"))?,
                    n_kv: cfg.n_kv[il],
                }
            } else {
                let taps = vec_of(g, &n("shortconv.conv.weight"))?;
                ensure!(taps.len() == cfg.n_embd * cfg.l_cache && cfg.l_cache == 3, "unexpected short-conv shape");
                Op::Conv { in_proj: Mat::new(g, &n("shortconv.in_proj.weight"))?, out_proj: Mat::new(g, &n("shortconv.out_proj.weight"))?, taps }
            };
            blocks.push(Block {
                op,
                op_norm: vec_of(g, &n("attn_norm.weight"))?,
                ffn_norm: vec_of(g, &n("ffn_norm.weight"))?,
                gate: Mat::new(g, &n("ffn_gate.weight"))?,
                up: Mat::new(g, &n("ffn_up.weight"))?,
                down: Mat::new(g, &n("ffn_down.weight"))?,
            });
        }
        Ok(Self { embd: Mat::new(g, "token_embd.weight")?, out_norm: vec_of(g, "token_embd_norm.weight")?, blocks, cfg })
    }

    pub fn new_state(&self) -> State {
        let d = self.cfg.n_embd;
        let layers = self
            .blocks
            .iter()
            .map(|b| match b.op {
                Op::Conv { .. } => LayerState::Conv(vec![0.0; 2 * d]),
                Op::Attn { .. } => LayerState::Attn { k: Vec::new(), v: Vec::new() },
            })
            .collect();
        State { layers, len: 0 }
    }

    fn embed(&self, ids: &[u32]) -> Vec<f32> {
        let d = self.cfg.n_embd;
        let mut x = vec![0f32; ids.len() * d];
        for (row, &id) in x.chunks_exact_mut(d).zip(ids) {
            self.embd.dequant_row(id as usize, row);
        }
        x
    }

    /// Run `ids` through the trunk, continuing `st`. Returns the final-normed
    /// hidden state of each token (n × d). Causal models only.
    pub fn forward(&self, st: &mut State, ids: &[u32]) -> Vec<f32> {
        self.run(ids, Some(st))
    }

    /// d1-omni's trunk: the whole sequence at once, no mask, centred conv.
    pub fn encode(&self, ids: &[u32]) -> Vec<f32> {
        self.run(ids, None)
    }

    fn run(&self, ids: &[u32], mut st: Option<&mut State>) -> Vec<f32> {
        let (d, n) = (self.cfg.n_embd, ids.len());
        let causal = st.is_some();
        let pos0 = st.as_ref().map_or(0, |s| s.len);
        let mut scratch = self.new_state();
        let mut x = self.embed(ids);
        for (il, b) in self.blocks.iter().enumerate() {
            let ls = match st.as_deref_mut() {
                Some(s) => &mut s.layers[il],
                None => &mut scratch.layers[il],
            };
            let mut h = x.clone();
            h.chunks_exact_mut(d).for_each(|r| rms_norm(r, &b.op_norm, self.cfg.eps));
            let h = match (&b.op, &mut *ls) {
                (Op::Conv { in_proj, out_proj, taps }, LayerState::Conv(last)) => {
                    let bcu = in_proj.matmul(&h, n);
                    // ext: [2 history rows] + n rows of b·u, row length d
                    let mut ext = Vec::with_capacity((n + 2) * d);
                    if causal {
                        ext.extend_from_slice(last);
                    } else {
                        ext.extend(std::iter::repeat_n(0.0, d));
                    }
                    for r in bcu.chunks_exact(3 * d) {
                        ext.extend((0..d).map(|c| r[c] * r[2 * d + c]));
                    }
                    if causal {
                        last.copy_from_slice(&ext[n * d..(n + 2) * d]);
                    } else {
                        ext.extend(std::iter::repeat_n(0.0, d));
                    }
                    // causal: y[t] = Σ w[k]·bu[t-2+k]; centred: Σ w[k]·bu[t-1+k]; both are ext[t+k]
                    let mut y = vec![0f32; n * d];
                    y.par_chunks_mut(d).enumerate().for_each(|(t, row)| {
                        let c = &bcu[t * 3 * d + d..t * 3 * d + 2 * d];
                        for ch in 0..d {
                            let w = &taps[ch * 3..ch * 3 + 3];
                            let z = w[0] * ext[t * d + ch] + w[1] * ext[(t + 1) * d + ch] + w[2] * ext[(t + 2) * d + ch];
                            row[ch] = c[ch] * z;
                        }
                    });
                    out_proj.matmul(&y, n)
                }
                (Op::Attn { q, k, v, o, q_norm, k_norm, n_kv }, LayerState::Attn { k: ck, v: cv }) => {
                    let (hd, nh) = (self.cfg.head_dim, self.cfg.n_head);
                    let mut qv = q.matmul(&h, n);
                    let mut kv = k.matmul(&h, n);
                    let vv = v.matmul(&h, n);
                    for (i, row) in qv.chunks_exact_mut(nh * hd).enumerate() {
                        for hh in row.chunks_exact_mut(hd) {
                            rms_norm(hh, q_norm, self.cfg.eps);
                            rope(hh, pos0 + i, self.cfg.rope_base);
                        }
                    }
                    for (i, row) in kv.chunks_exact_mut(n_kv * hd).enumerate() {
                        for hh in row.chunks_exact_mut(hd) {
                            rms_norm(hh, k_norm, self.cfg.eps);
                            rope(hh, pos0 + i, self.cfg.rope_base);
                        }
                    }
                    ck.extend_from_slice(&kv);
                    cv.extend_from_slice(&vv);
                    let nk = ck.len() / (n_kv * hd);
                    let ctx = attend(&qv, ck, cv, n, nk, nh, *n_kv, hd, pos0, causal);
                    if !causal {
                        // nothing is reused across calls
                        ck.clear();
                        cv.clear();
                    }
                    o.matmul(&ctx, n)
                }
                _ => unreachable!(),
            };
            for (a, b) in x.iter_mut().zip(&h) {
                *a += b;
            }
            let mut h = x.clone();
            h.chunks_exact_mut(d).for_each(|r| rms_norm(r, &b.ffn_norm, self.cfg.eps));
            let mut gate = b.gate.matmul(&h, n);
            let up = b.up.matmul(&h, n);
            for (g, u) in gate.iter_mut().zip(&up) {
                *g = silu(*g) * u;
            }
            let f = b.down.matmul(&gate, n);
            for (a, b) in x.iter_mut().zip(&f) {
                *a += b;
            }
        }
        x.chunks_exact_mut(d).for_each(|r| rms_norm(r, &self.out_norm, self.cfg.eps));
        if let Some(s) = st {
            s.len += n;
        }
        x
    }

    /// Tied LM head on one hidden row.
    pub fn logits(&self, hidden: &[f32]) -> Vec<f32> {
        self.embd.matmul(hidden, 1)
    }
}

/// Rotate one head in place, pairing dimension i with i + hd/2 (HF `rotate_half`).
fn rope(x: &mut [f32], pos: usize, base: f32) {
    let hd = x.len();
    let half = hd / 2;
    for i in 0..half {
        let f = base.powf(-2.0 * i as f32 / hd as f32);
        let (s, c) = (pos as f32 * f).sin_cos();
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * c - b * s;
        x[i + half] = b * c + a * s;
    }
}

// ---------------------------------------------------------------- d1-omni decision head

struct HeadLayer<'g> {
    n1: (Vec<f32>, Vec<f32>),
    qkv: Mat<'g>,
    qkv_b: Vec<f32>,
    out: Mat<'g>,
    out_b: Vec<f32>,
    n2: (Vec<f32>, Vec<f32>),
    up: Mat<'g>,
    up_b: Vec<f32>,
    down: Mat<'g>,
    down_b: Vec<f32>,
}

/// Two pre-norm transformer-encoder layers (ReLU MLP, 64-wide heads, no
/// positions) over the trunk's hidden states plus a per-question-type
/// embedding, then a scorer MLP read at each option's marker.
pub struct DecisionHead<'g> {
    type_emb: Vec<f32>,
    layers: Vec<HeadLayer<'g>>,
    cls_norm: (Vec<f32>, Vec<f32>),
    cls: Mat<'g>,
    cls_b: Vec<f32>,
    cls_out: Vec<f32>,
    cls_out_b: f32,
    d: usize,
    eps: f32,
}

impl<'g> DecisionHead<'g> {
    fn load(g: &'g Gguf, cfg: &Config) -> Result<Self> {
        let d = cfg.n_embd;
        let first = cfg.trunk_layers();
        let layers = (first..cfg.n_layer)
            .map(|il| {
                let n = |s: &str| format!("blk.{il}.{s}");
                Ok(HeadLayer {
                    n1: (vec_of(g, &n("attn_norm.weight"))?, vec_of(g, &n("attn_norm.bias"))?),
                    qkv: Mat::new(g, &n("attn_qkv.weight"))?,
                    qkv_b: vec_of(g, &n("attn_qkv.bias"))?,
                    out: Mat::new(g, &n("attn_output.weight"))?,
                    out_b: vec_of(g, &n("attn_output.bias"))?,
                    n2: (vec_of(g, &n("ffn_norm.weight"))?, vec_of(g, &n("ffn_norm.bias"))?),
                    up: Mat::new(g, &n("ffn_up.weight"))?,
                    up_b: vec_of(g, &n("ffn_up.bias"))?,
                    down: Mat::new(g, &n("ffn_down.weight"))?,
                    down_b: vec_of(g, &n("ffn_down.bias"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            type_emb: vec_of(g, "token_types.weight")?,
            layers,
            cls_norm: (vec_of(g, "cls.norm.weight")?, vec_of(g, "cls.norm.bias")?),
            cls: Mat::new(g, "cls.weight")?,
            cls_b: vec_of(g, "cls.bias")?,
            cls_out: vec_of(g, "cls.output.weight")?,
            cls_out_b: vec_of(g, "cls.output.bias")?[0],
            d,
            eps: g.f("lfm2.attention.layer_norm_epsilon").unwrap_or(1e-5),
        })
    }

    /// `hidden`: n × d trunk output. `qtype`: 0 choice, 1 score, 2 noul.
    /// Returns one raw logit per marker position.
    pub fn scores(&self, hidden: &[f32], markers: &[usize], qtype: usize) -> Vec<f32> {
        let (d, n) = (self.d, hidden.len() / self.d);
        let mut x = hidden.to_vec();
        let te = &self.type_emb[qtype * d..(qtype + 1) * d];
        for row in x.chunks_exact_mut(d) {
            for (v, t) in row.iter_mut().zip(te) {
                *v += t;
            }
        }
        for l in &self.layers {
            let mut h = x.clone();
            h.chunks_exact_mut(d).for_each(|r| layer_norm(r, &l.n1.0, &l.n1.1, self.eps));
            let mut qkv = l.qkv.matmul(&h, n);
            add_bias(&mut qkv, &l.qkv_b);
            let (mut q, mut k, mut v) = (vec![0f32; n * d], vec![0f32; n * d], vec![0f32; n * d]);
            for i in 0..n {
                q[i * d..(i + 1) * d].copy_from_slice(&qkv[i * 3 * d..i * 3 * d + d]);
                k[i * d..(i + 1) * d].copy_from_slice(&qkv[i * 3 * d + d..i * 3 * d + 2 * d]);
                v[i * d..(i + 1) * d].copy_from_slice(&qkv[i * 3 * d + 2 * d..(i + 1) * 3 * d]);
            }
            let ctx = attend(&q, &k, &v, n, n, d / 64, d / 64, 64, 0, false);
            let mut o = l.out.matmul(&ctx, n);
            add_bias(&mut o, &l.out_b);
            for (a, b) in x.iter_mut().zip(&o) {
                *a += b;
            }
            let mut h = x.clone();
            h.chunks_exact_mut(d).for_each(|r| layer_norm(r, &l.n2.0, &l.n2.1, self.eps));
            let mut u = l.up.matmul(&h, n);
            add_bias(&mut u, &l.up_b);
            u.iter_mut().for_each(|v| *v = v.max(0.0));
            let mut f = l.down.matmul(&u, n);
            add_bias(&mut f, &l.down_b);
            for (a, b) in x.iter_mut().zip(&f) {
                *a += b;
            }
        }
        let mut g = Vec::with_capacity(markers.len() * d);
        for &m in markers {
            let mut r = x[m * d..(m + 1) * d].to_vec();
            layer_norm(&mut r, &self.cls_norm.0, &self.cls_norm.1, self.eps);
            g.extend(r);
        }
        let mut z = self.cls.matmul(&g, markers.len());
        add_bias(&mut z, &self.cls_b);
        z.chunks_exact(d).map(|r| dot(&r.iter().map(|&v| gelu_erf(v)).collect::<Vec<_>>(), &self.cls_out) + self.cls_out_b).collect()
    }
}

// ---------------------------------------------------------------- the decision readout

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Choice,
    Score,
    Noul,
}

impl Kind {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "choice" => Self::Choice,
            "score" => Self::Score,
            "noul" => Self::Noul,
            o => bail!("unknown question type {o}"),
        })
    }
    fn name(self) -> &'static str {
        match self {
            Self::Choice => "choice",
            Self::Score => "score",
            Self::Noul => "noul",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Opt {
    /// choice: the label; score: the level ("0", "1", ...); noul: "false" / "true"
    pub key: String,
    pub description: Option<String>,
}

#[derive(Clone, Debug)]
pub struct Question {
    pub kind: Kind,
    pub instructions: String,
    pub options: Vec<Opt>,
}

impl Question {
    /// A noul with its two options in `[false, true]` order.
    pub fn noul(instructions: &str, no: Option<&str>, yes: Option<&str>) -> Self {
        let o = |k: &str, d: Option<&str>| Opt { key: k.into(), description: d.map(String::from) };
        Self { kind: Kind::Noul, instructions: instructions.into(), options: vec![o("false", no), o("true", yes)] }
    }
}

/// What `src/decide.rs` should call: one raw logit per option, in the order of
/// `q.options` (a noul always answers `[false, true]`). Softmax them for
/// probabilities. Logits are already temperature-calibrated where the model
/// ships temperatures.
pub trait Readout {
    fn name(&self) -> &str;
    /// Most options one question may carry.
    fn max_options(&self, kind: Kind) -> usize;
    fn logits(&self, state: &Value, q: &Question) -> Result<Vec<f32>>;
    fn probs(&self, state: &Value, q: &Question) -> Result<Vec<f32>> {
        let mut z = self.logits(state, q)?;
        softmax(&mut z);
        Ok(z)
    }
}

// -------- d1: next-token logits of option codes / yes-no / digits

pub struct D1<'a, 'g> {
    pub model: &'a Lfm2<'g>,
    pub tok: &'a Tokenizer,
}

pub const YES_FORMS: [&str; 3] = ["yes", "Yes", "YES"];
pub const NO_FORMS: [&str; 3] = ["no", "No", "NO"];

/// The code d1 shows for each choice label: the labels when all are single
/// letters, else `A`.. up to 26, else `00`..
pub fn option_codes(labels: &[&str]) -> Vec<String> {
    let labs: Vec<&str> = labels.iter().map(|l| l.trim()).collect();
    if !labs.is_empty() && labs.iter().all(|k| k.chars().count() == 1 && k.chars().all(char::is_alphabetic)) {
        return labs.iter().map(|s| s.to_string()).collect();
    }
    if labs.len() <= 26 {
        return (0..labs.len()).map(|i| ((b'A' + i as u8) as char).to_string()).collect();
    }
    (0..labs.len()).map(|i| format!("{i:02}")).collect()
}

/// `{...}` as Python's `json.dumps(v, ensure_ascii=False)` writes it.
pub fn py_json(v: &Value) -> String {
    match v {
        Value::Array(a) => format!("[{}]", a.iter().map(py_json).collect::<Vec<_>>().join(", ")),
        Value::Object(o) => format!("{{{}}}", o.iter().map(|(k, v)| format!("{}: {}", serde_json::to_string(k).unwrap(), py_json(v))).collect::<Vec<_>>().join(", ")),
        o => o.to_string(),
    }
}

fn plain(v: &Value) -> String {
    match v {
        Value::String(s) => s.trim().to_string(),
        o => py_json(o),
    }
}

impl D1<'_, '_> {
    /// Token ids whose next-token logit scores `code`: the code and ` code`
    /// when each is a single token.
    fn forms(&self, code: &str) -> Result<Vec<u32>> {
        let mut v = Vec::new();
        for s in [code.to_string(), format!(" {code}")] {
            let ids = self.tok.encode(&s, false)?;
            if ids.len() == 1 {
                v.push(ids[0]);
            }
        }
        ensure!(!v.is_empty(), "{code:?} is not a single token");
        Ok(v)
    }

    /// The prompt as token ids and, per option, the tokens that score it.
    fn prompt(&self, state: &Value, q: &Question) -> Result<(Vec<u32>, Vec<Vec<u32>>)> {
        let mut ids = self.tok.encode("<|startoftext|><|im_start|>user\n", true)?;
        let mut text = String::new();
        if !state.is_null() {
            match state {
                Value::String(s) => text.push_str(s.trim()),
                o => text.push_str(&serde_json::to_string_pretty(o)?),
            }
            text.push_str("\n\n\nQUESTION:\n");
        }
        text.push_str(q.instructions.trim());
        let mut cands: Vec<Vec<u32>> = Vec::new();
        match q.kind {
            Kind::Choice => {
                let labels: Vec<&str> = q.options.iter().map(|o| o.key.as_str()).collect();
                let codes = option_codes(&labels);
                text.push_str("\n\nOptions:\n");
                let lines: Vec<String> = q
                    .options
                    .iter()
                    .zip(&codes)
                    .map(|(o, c)| format!("{c} {}", o.description.clone().unwrap_or_else(|| o.key.replace('_', " "))))
                    .collect();
                text.push_str(&lines.join("\n"));
                text.push_str("\n\nReply with the option code only.");
                for c in &codes {
                    cands.push(self.forms(c)?);
                }
            }
            Kind::Noul => {
                ensure!(q.options.len() == 2, "a noul has two options");
                if q.options.iter().any(|o| o.description.is_some()) {
                    let get = |k: &str| q.options.iter().find(|o| o.key == k).and_then(|o| o.description.clone()).unwrap_or_else(|| "None".into());
                    text.push_str(&format!("\nYes: {}\nNo: {}", get("true"), get("false")));
                }
                text.push_str("\n\nReply with yes or no only.");
                let all = |forms: [&str; 3]| -> Result<Vec<u32>> { Ok(forms.iter().flat_map(|f| self.forms(f).unwrap_or_default()).collect()) };
                cands.push(all(NO_FORMS)?);
                cands.push(all(YES_FORMS)?);
            }
            Kind::Score => {
                ensure!((2..=10).contains(&q.options.len()), "a score has 2 to 10 levels");
                text.push_str("\n\n");
                for (i, o) in q.options.iter().enumerate() {
                    text.push_str(&format!("{i} {}\n", o.description.clone().unwrap_or_default()));
                    cands.push(self.forms(&i.to_string())?);
                }
                text.push_str(&format!("\nReply with a single digit 0-{} only.", q.options.len() - 1));
            }
        }
        ids.extend(self.tok.encode(&text, false)?);
        ids.extend(self.tok.encode("<|im_end|>\n<|im_start|>assistant\n", true)?);
        Ok((ids, cands))
    }

    #[allow(dead_code)]
    pub fn prompt_ids(&self, state: &Value, q: &Question) -> Result<Vec<u32>> {
        Ok(self.prompt(state, q)?.0)
    }
}

impl Readout for D1<'_, '_> {
    fn name(&self) -> &str {
        "lfm2-d1"
    }
    fn max_options(&self, kind: Kind) -> usize {
        match kind {
            Kind::Choice => 26,
            Kind::Score => 10,
            Kind::Noul => 2,
        }
    }
    fn logits(&self, state: &Value, q: &Question) -> Result<Vec<f32>> {
        let (ids, cands) = self.prompt(state, q)?;
        let mut st = self.model.new_state();
        let h = self.model.forward(&mut st, &ids);
        let d = self.model.cfg.n_embd;
        let z = self.model.logits(&h[(ids.len() - 1) * d..]);
        Ok(cands.iter().map(|c| c.iter().map(|&t| z[t as usize]).fold(f32::NEG_INFINITY, f32::max)).collect())
    }
}

// -------- d1-omni: decision head at `<|mask|>` markers

pub struct Omni<'a, 'g> {
    pub trunk: &'a Lfm2<'g>,
    pub head: DecisionHead<'g>,
    pub tok: &'a Tokenizer,
    temps: Vec<(String, f32)>,
    max_len: usize,
}

impl<'a, 'g> Omni<'a, 'g> {
    pub fn new(g: &'g Gguf, trunk: &'a Lfm2<'g>, tok: &'a Tokenizer) -> Result<Self> {
        ensure!(g.s("lfm2.decision.type") == Some("lfm2-d1-omni"), "not a d1-omni file");
        ensure!(!trunk.cfg.causal, "d1-omni's trunk is bidirectional");
        let temps = g
            .meta
            .iter()
            .filter_map(|(k, v)| Some((k.strip_prefix("lfm2.decision.temperature.")?.to_string(), v.as_f32()?)))
            .collect();
        Ok(Self { head: DecisionHead::load(g, &trunk.cfg)?, trunk, tok, temps, max_len: 4096 })
    }

    fn temperature(&self, kind: Kind, k: usize) -> f32 {
        let bucket = match k {
            0..=2 => "2",
            3..=5 => "3_5",
            6..=10 => "6_10",
            _ => "11",
        };
        let find = |key: &str| self.temps.iter().find(|(n, _)| n == key).map(|t| t.1);
        find(&format!("{}.{bucket}", kind.name())).or_else(|| find(kind.name())).unwrap_or(1.0)
    }

    fn special(&self, name: &str) -> Result<u32> {
        let v = self.tok.encode(name, true)?;
        ensure!(v.len() == 1, "{name} is not a single token");
        Ok(v[0])
    }

    /// Option texts in the model's order (a noul is `[false, true]`).
    pub fn option_texts(q: &Question) -> Vec<String> {
        let desc = |o: &Opt| o.description.as_deref().filter(|d| !d.is_empty()).map(|d| d.trim().to_string());
        match q.kind {
            Kind::Choice => q.options.iter().map(|o| match desc(o) {
                Some(d) => format!("{}: {d}", o.key),
                None => o.key.clone(),
            }).collect(),
            Kind::Score => q.options.iter().enumerate().map(|(i, o)| format!("level {i}: {}", desc(o).unwrap_or_default())).collect(),
            Kind::Noul => q.options.iter().map(|o| {
                let yes = o.key == "true";
                let fallback = if yes { "yes, the statement holds" } else { "no, the statement does not hold" };
                format!("{}: {}", if yes { "true" } else { "false" }, desc(o).unwrap_or_else(|| fallback.into()))
            }).collect(),
        }
    }

    /// Token ids of the record and the marker positions. Mirrors the
    /// reference's token budget: the question block gets `block` tokens, each
    /// option at most `per`, and the state whatever room is left.
    pub fn record(&self, state: &Value, q: &Question) -> Result<(Vec<u32>, Vec<usize>)> {
        let k = q.options.len();
        let (st, qu, op, oe, de, mk) = (self.special("<|reserved_7|>")?, self.special("<|reserved_8|>")?, self.special("<|reserved_9|>")?, self.special("<|reserved_10|>")?, self.special("<|reserved_11|>")?, self.special("<|mask|>")?);
        let block = 96.max((k * 24 + 32).min(self.max_len / 2));
        let per = 2.max(block.saturating_sub(3 * k) / k.max(1));
        let mut question = vec![qu];
        question.extend(self.tok.encode(q.instructions.trim(), false)?);
        question.truncate(16.max(block));
        let mut markers = Vec::new();
        for text in Self::option_texts(q) {
            markers.push(question.len() + 1);
            question.push(op);
            question.push(mk);
            let mut t = self.tok.encode(&format!(" {text}"), false)?;
            t.truncate(per);
            question.extend(t);
            question.push(oe);
        }
        question.push(de);
        let room = self.max_len.saturating_sub(question.len() + 2);
        let state_text = match state {
            Value::Null => String::new(),
            Value::String(s) => s.trim().to_string(),
            o => py_json(o),
        };
        let mut sid = vec![st];
        let mut t = self.tok.encode(&state_text, false)?;
        t.truncate(room);
        sid.extend(t);
        let mut ids = vec![self.tok.encode("<|startoftext|>", true)?[0]];
        ids.extend(&sid);
        ids.extend(&question);
        let markers = markers.iter().map(|m| m + 1 + sid.len()).collect();
        Ok((ids, markers))
    }
}

impl Readout for Omni<'_, '_> {
    fn name(&self) -> &str {
        "lfm2-d1-omni"
    }
    fn max_options(&self, _: Kind) -> usize {
        255
    }
    fn logits(&self, state: &Value, q: &Question) -> Result<Vec<f32>> {
        if q.kind == Kind::Noul {
            ensure!(q.options.len() == 2, "a noul has two options");
        }
        let (ids, markers) = self.record(state, q)?;
        ensure!(*markers.last().unwrap() < ids.len(), "the options do not fit");
        let h = self.trunk.encode(&ids);
        let qt = match q.kind {
            Kind::Choice => 0,
            Kind::Score => 1,
            Kind::Noul => 2,
        };
        let t = self.temperature(q.kind, q.options.len());
        Ok(self.head.scores(&h, &markers, qt).into_iter().map(|z| z / t).collect())
    }
}

// ---------------------------------------------------------------- command line

fn resolve(m: &str) -> Result<PathBuf> {
    let p = Path::new(m);
    if p.exists() {
        return Ok(p.into());
    }
    let root = std::env::var("VULCAN_MODELS").unwrap_or_else(|_| "/mnt/seagate/Code/models".into());
    let mut stack = vec![PathBuf::from(root)];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d)?.flatten() {
            let path = e.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|x| x == "gguf") && path.file_name().unwrap().to_string_lossy().to_lowercase().contains(&m.to_lowercase()) {
                return Ok(path);
            }
        }
    }
    bail!("no GGUF matching {m}")
}

fn kind_of(g: &Gguf) -> &'static str {
    if g.s("lfm2.decision.type") == Some("lfm2-d1-omni") { "omni" } else { "d1" }
}

fn print_probs(name: &str, q: &Question, p: &[f32]) {
    let labels: Vec<String> = match q.kind {
        Kind::Noul => vec!["false".into(), "true".into()],
        _ => q.options.iter().map(|o| o.key.clone()).collect(),
    };
    let s: Vec<String> = labels.iter().zip(p).map(|(l, p)| format!("{l}={p:.3}")).collect();
    println!("  {name:<10} {}", s.join("  "));
}

/// Parse `{"type", "instructions", "criteria"}` as /v1/systemone sends it.
fn parse_question(v: &Value) -> Result<Question> {
    let kind = Kind::parse(v["type"].as_str().context("question type")?)?;
    let instructions = v["instructions"].as_str().unwrap_or("").to_string();
    let d = |v: &Value| if v.is_null() { None } else { Some(plain(v)) };
    let options = match (kind, &v["criteria"]) {
        (Kind::Noul, Value::Object(o)) => ["false", "true"].iter().map(|k| Opt { key: k.to_string(), description: o.get(*k).and_then(d) }).collect(),
        (Kind::Noul, _) => ["false", "true"].iter().map(|k| Opt { key: k.to_string(), description: None }).collect(),
        (Kind::Score, Value::Array(a)) => a.iter().enumerate().map(|(i, x)| Opt { key: i.to_string(), description: d(x) }).collect(),
        (Kind::Choice, Value::Object(o)) => o.iter().map(|(k, x)| Opt { key: k.clone(), description: d(x) }).collect(),
        (Kind::Choice, Value::Array(a)) => a.iter().map(|x| Opt { key: plain(x), description: None }).collect(),
        _ => bail!("bad criteria for a {} question", kind.name()),
    };
    Ok(Question { kind, instructions, options })
}

fn with_readout<T>(model: &str, f: impl FnOnce(&dyn Readout, &Lfm2, &Tokenizer) -> Result<T>) -> Result<T> {
    let path = resolve(model)?;
    let g = Gguf::open(&path)?;
    let tok = Tokenizer::from_gguf(&g)?;
    let m = Lfm2::load(&g)?;
    if kind_of(&g) == "omni" {
        let o = Omni::new(&g, &m, &tok)?;
        f(&o, &m, &tok)
    } else {
        let d = D1 { model: &m, tok: &tok };
        f(&d, &m, &tok)
    }
}

fn selftest(model: &str) -> Result<()> {
    let path = resolve(model)?;
    let g = Gguf::open(&path)?;
    let tok = Tokenizer::from_gguf(&g)?;
    let m = Lfm2::load(&g)?;
    let c = &m.cfg;
    println!("{}: {} layers ({} conv, {} attention), d={}, vocab {}, causal={}", path.display(), c.trunk_layers(), c.n_kv[..c.trunk_layers()].iter().filter(|&&k| k == 0).count(), c.n_kv[..c.trunk_layers()].iter().filter(|&&k| k > 0).count(), c.n_embd, c.n_vocab, c.causal);
    let mut failures = Vec::new();
    let mut check = |name: &str, ok: bool, detail: String| {
        println!("  [{}] {name}: {detail}", if ok { "ok" } else { "FAIL" });
        if !ok {
            failures.push(name.to_string());
        }
    };
    let t0 = std::time::Instant::now();

    if kind_of(&g) == "d1" {
        // 1. incremental state == one pass
        let ids = tok.encode("The capital of France is Paris, and the capital of Italy is", false)?;
        let d = c.n_embd;
        let mut a = m.new_state();
        let full = m.forward(&mut a, &ids);
        let mut b = m.new_state();
        let cut = 5;
        let mut part = m.forward(&mut b, &ids[..cut]);
        part.extend(m.forward(&mut b, &ids[cut..]));
        let err = full.iter().zip(&part).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        check("chunked prefill equals one pass", err < 1e-3, format!("max abs diff {err:.2e}"));
        // 2. prefix property: logits at position i do not depend on later tokens
        let mut s = m.new_state();
        let pre = m.forward(&mut s, &ids[..6]);
        let err = pre.iter().zip(&full[..6 * d]).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        check("causal: a prefix gives the same hidden states", err < 1e-3, format!("max abs diff {err:.2e}"));
        // 3. greedy continuation
        let mut st = m.new_state();
        let mut h = m.forward(&mut st, &ids);
        let mut out = Vec::new();
        for _ in 0..6 {
            let z = m.logits(&h[h.len() - d..]);
            let next = z.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
            out.push(next);
            h = m.forward(&mut st, &[next]);
        }
        let text: String = out.iter().map(|&t| String::from_utf8_lossy(&tok.token_bytes(t)).into_owned()).collect();
        check("greedy continuation names Rome", text.contains("Rome"), format!("{text:?}"));
    }

    // decisions, both models
    let d1;
    let omni;
    let r: &dyn Readout = if kind_of(&g) == "omni" {
        omni = Omni::new(&g, &m, &tok)?;
        &omni
    } else {
        d1 = D1 { model: &m, tok: &tok };
        &d1
    };
    let state = serde_json::json!({"ticket": "I was charged twice for my order and I want my money back."});
    let sky = Question::noul("Is the sky blue on a clear day?", None, None);
    let p = r.probs(&Value::Null, &sky)?;
    check("noul: clear-sky statement is true", p[1] > 0.8, format!("P(true)={:.3}", p[1]));
    let refund = Question::noul("Does the customer ask for a refund?", None, None);
    let p = r.probs(&state, &refund)?;
    check("noul: refund request is true", p[1] > 0.7, format!("P(true)={:.3}", p[1]));
    let calm = serde_json::json!({"ticket": "Thanks, the delivery arrived early and everything is perfect."});
    let p = r.probs(&calm, &refund)?;
    check("noul: no refund request is false", p[1] < 0.3, format!("P(true)={:.3}", p[1]));
    let team = Question {
        kind: Kind::Choice,
        instructions: "Which team should handle this ticket?".into(),
        options: vec![Opt { key: "billing".into(), description: Some("Payments and charges".into()) }, Opt { key: "tech".into(), description: Some("Bugs and crashes".into()) }, Opt { key: "sales".into(), description: Some("New purchases".into()) }],
    };
    let p = r.probs(&state, &team)?;
    check("choice: double charge goes to billing", p[0] > 0.6 && (p.iter().sum::<f32>() - 1.0).abs() < 1e-4, format!("{p:.3?}"));
    let mut swapped = team.clone();
    swapped.options.reverse();
    let ps = r.probs(&state, &swapped)?;
    check("choice: option order does not flip the answer", ps[2] > 0.4, format!("billing last: {ps:.3?}"));
    let mood = Question {
        kind: Kind::Score,
        instructions: "How angry is the customer?".into(),
        options: ["Calm", "Annoyed", "Furious"].iter().enumerate().map(|(i, d)| Opt { key: i.to_string(), description: Some(d.to_string()) }).collect(),
    };
    let hot = serde_json::json!({"ticket": "THIS IS UNACCEPTABLE!!! I am furious, you stole my money, fix this NOW or I sue!"});
    let (pc, ph) = (r.probs(&calm, &mood)?, r.probs(&hot, &mood)?);
    check("score: furious scores above calm", ph[2] > pc[2] && pc[0] > ph[0], format!("calm {pc:.3?}, furious {ph:.3?}"));
    println!("  ({:.1} s)", t0.elapsed().as_secs_f64());
    ensure!(failures.is_empty(), "lfm2 selftest FAILED: {}", failures.join(", "));
    println!("lfm2 selftest passed");
    Ok(())
}

/// `vulcan lfm2 <info|selftest|top|decide> <model> ...`
pub fn cli(args: &[String]) -> Result<()> {
    let usage = "usage: vulcan lfm2 selftest <model> | top <model> <text> | decide <model> '<systemone json>'";
    let (cmd, model) = (args.first().context(usage)?, args.get(1).context(usage)?);
    match cmd.as_str() {
        "selftest" => selftest(model),
        "top" => {
            // top-10 next-token log-probabilities of a raw text (checked against llama.cpp)
            let g = Gguf::open(&resolve(model)?)?;
            let tok = Tokenizer::from_gguf(&g)?;
            let m = Lfm2::load(&g)?;
            ensure!(m.cfg.causal, "needs a causal model");
            let ids = tok.encode(args.get(2).context(usage)?, true)?;
            println!("tokens: {ids:?}");
            let mut st = m.new_state();
            let h = m.forward(&mut st, &ids);
            let z = m.logits(&h[h.len() - m.cfg.n_embd..]);
            let mx = z.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let lse = mx + z.iter().map(|v| (v - mx).exp()).sum::<f32>().ln();
            let mut idx: Vec<usize> = (0..z.len()).collect();
            idx.sort_by(|&a, &b| z[b].total_cmp(&z[a]));
            for &i in &idx[..10] {
                println!("{i:>7} {:>9.4} {:?}", z[i] - lse, String::from_utf8_lossy(&tok.token_bytes(i as u32)));
            }
            Ok(())
        }
        "decide" => {
            let req: Value = serde_json::from_str(args.get(2).context(usage)?)?;
            with_readout(model, |r, _, _| {
                println!("{}", r.name());
                for (id, qv) in req["questions"].as_object().context("questions")? {
                    let q = parse_question(qv)?;
                    ensure!(q.options.len() <= r.max_options(q.kind), "too many options");
                    print_probs(id, &q, &r.probs(&req["state"], &q)?);
                }
                Ok(())
            })
        }
        _ => bail!("{usage}"),
    }
}
