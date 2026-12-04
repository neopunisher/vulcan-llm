//! Qwen3.5 (`general.architecture = qwen35`) on the CPU: the reference decoder
//! the Vulkan port is checked against. It is the text path of the decision
//! models built on it (kev, tev1, nimble-v3, d3, ...).
//!
//! The network is a hybrid: every `full_attention_interval`-th layer (3, 7, ...)
//! is gated grouped-query attention with partial rotary embeddings; the rest
//! are Gated DeltaNet layers (causal depthwise conv + a delta-rule recurrence
//! over a (dk x dv) state per head). Both are followed by a SwiGLU MLP.
//!
//! GGUF conventions (llama.cpp's converter): norm weights already include the
//! `+1` of Qwen3.5's zero-centred RMSNorm, and `ssm_a` is `-exp(A_log)`.
//!
//! Everything is f32 and sequential on purpose. Weights stay in the mmap'd
//! GGUF (Q8_0, F16, BF16 or F32) and rows are dequantized on the fly.

use crate::gguf::{GgmlType, Gguf};
use crate::tokenizer::Tokenizer;
use anyhow::{bail, ensure, Context, Result};
use half::{bf16, f16};
use rayon::prelude::*;
use std::path::{Path, PathBuf};

// ---------------------------------------------------------------- weights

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
        ensure!(
            matches!(t.ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 | GgmlType::Q8_0),
            "{name}: {:?} is not supported by the Qwen3.5 reference (F32, F16, BF16, Q8_0 only)",
            t.ty
        );
        Ok(Self { ty: t.ty, rows: t.dims[1] as usize, cols: t.dims[0] as usize, data: g.data(t) })
    }

    fn row_bytes(&self) -> usize {
        let (be, bb) = self.ty.block();
        self.cols / be * bb
    }

    fn dequant_row(&self, r: usize, out: &mut [f32]) {
        let rb = self.row_bytes();
        dequant(self.ty, &self.data[r * rb..(r + 1) * rb], out);
    }

    /// y = W x
    fn matvec(&self, x: &[f32]) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.cols);
        let mut y = vec![0f32; self.rows];
        y.par_iter_mut().enumerate().for_each_init(
            || vec![0f32; self.cols],
            |buf, (r, o)| {
                self.dequant_row(r, buf);
                *o = dot(buf, x);
            },
        );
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

fn vec_of(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensor(name).with_context(|| format!("missing tensor {name}"))?;
    ensure!(matches!(t.ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16), "{name}: {:?} vector", t.ty);
    let mut v = vec![0f32; t.n_elems() as usize];
    dequant(t.ty, g.data(t), &mut v);
    Ok(v)
}

// ------------------------------------------------------------------- math

fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ss = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1.0 / (ss + eps).sqrt();
    x.iter().zip(w).map(|(v, w)| v * s * w).collect()
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

fn l2_normalize(x: &mut [f32]) {
    let s = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
    x.iter_mut().for_each(|v| *v *= s);
}

/// Rotate the first `rot` dims of a head by `pos` (half-split / NeoX pairing).
/// For text all three mrope axes carry the same position, so this is plain RoPE.
fn rope(x: &mut [f32], pos: usize, rot: usize, theta: f32) {
    let half = rot / 2;
    for i in 0..half {
        let ang = pos as f32 * theta.powf(-((2 * i) as f32) / rot as f32);
        let (s, c) = ang.sin_cos();
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * c - b * s;
        x[i + half] = b * c + a * s;
    }
}

// ------------------------------------------------------------------ model

pub struct Config {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_base: f32,
    pub eps: f32,
    pub interval: usize,
    pub conv_k: usize,
    /// delta-rule key/value head dims and counts
    pub dk: usize,
    pub nk: usize,
    pub nv: usize,
    pub dv: usize,
}

impl Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        ensure!(g.s("general.architecture") == Some("qwen35"), "not a qwen35 GGUF");
        let u = |k: &str| g.u(&format!("qwen35.{k}")).map(|v| v as usize);
        let nv = u("ssm.time_step_rank")?;
        let inner = u("ssm.inner_size")?;
        Ok(Self {
            n_layer: u("block_count")?,
            n_embd: u("embedding_length")?,
            n_head: u("attention.head_count")?,
            n_head_kv: u("attention.head_count_kv")?,
            head_dim: u("attention.key_length")?,
            rope_dim: u("rope.dimension_count")?,
            rope_base: g.f("qwen35.rope.freq_base").unwrap_or(1e7),
            eps: g.f("qwen35.attention.layer_norm_rms_epsilon").unwrap_or(1e-6),
            interval: u("full_attention_interval")?,
            conv_k: u("ssm.conv_kernel")?,
            dk: u("ssm.state_size")?,
            nk: u("ssm.group_count")?,
            nv,
            dv: inner / nv,
        })
    }

    pub fn is_attention(&self, il: usize) -> bool {
        (il + 1) % self.interval == 0
    }
    fn conv_dim(&self) -> usize {
        2 * self.nk * self.dk + self.nv * self.dv
    }
}

struct Delta<'g> {
    qkv: Mat<'g>,
    gate: Mat<'g>,
    alpha: Mat<'g>,
    beta: Mat<'g>,
    out: Mat<'g>,
    conv: Vec<f32>,
    a: Vec<f32>,
    dt_bias: Vec<f32>,
    norm: Vec<f32>,
}

struct Attn<'g> {
    q: Mat<'g>,
    k: Mat<'g>,
    v: Mat<'g>,
    o: Mat<'g>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

enum Mixer<'g> {
    Delta(Delta<'g>),
    Attn(Attn<'g>),
}

struct Layer<'g> {
    attn_norm: Vec<f32>,
    post_norm: Vec<f32>,
    mixer: Mixer<'g>,
    gate: Mat<'g>,
    up: Mat<'g>,
    down: Mat<'g>,
}

enum LayerState {
    Delta {
        /// last `conv_k - 1` inputs of the conv, per channel: [channel][tap]
        tail: Vec<f32>,
        /// per value head: dk x dv, row-major by key dim
        s: Vec<f32>,
    },
    Attn {
        k: Vec<f32>,
        v: Vec<f32>,
    },
}

pub struct State {
    layers: Vec<LayerState>,
    pub pos: usize,
}

pub struct Qwen35<'g> {
    pub cfg: Config,
    embd: Mat<'g>,
    out_norm: Vec<f32>,
    layers: Vec<Layer<'g>>,
}

impl<'g> Qwen35<'g> {
    pub fn load(g: &'g Gguf) -> Result<Self> {
        let cfg = Config::from_gguf(g)?;
        let m = |n: String| Mat::new(g, &n);
        let v = |n: String| vec_of(g, &n);
        let mut layers = Vec::new();
        for il in 0..cfg.n_layer {
            let b = format!("blk.{il}");
            let mixer = if cfg.is_attention(il) {
                Mixer::Attn(Attn {
                    q: m(format!("{b}.attn_q.weight"))?,
                    k: m(format!("{b}.attn_k.weight"))?,
                    v: m(format!("{b}.attn_v.weight"))?,
                    o: m(format!("{b}.attn_output.weight"))?,
                    q_norm: v(format!("{b}.attn_q_norm.weight"))?,
                    k_norm: v(format!("{b}.attn_k_norm.weight"))?,
                })
            } else {
                Mixer::Delta(Delta {
                    qkv: m(format!("{b}.attn_qkv.weight"))?,
                    gate: m(format!("{b}.attn_gate.weight"))?,
                    alpha: m(format!("{b}.ssm_alpha.weight"))?,
                    beta: m(format!("{b}.ssm_beta.weight"))?,
                    out: m(format!("{b}.ssm_out.weight"))?,
                    conv: v(format!("{b}.ssm_conv1d.weight"))?,
                    a: v(format!("{b}.ssm_a"))?,
                    dt_bias: v(format!("{b}.ssm_dt.bias"))?,
                    norm: v(format!("{b}.ssm_norm.weight"))?,
                })
            };
            layers.push(Layer {
                attn_norm: v(format!("{b}.attn_norm.weight"))?,
                post_norm: v(format!("{b}.post_attention_norm.weight"))?,
                mixer,
                gate: m(format!("{b}.ffn_gate.weight"))?,
                up: m(format!("{b}.ffn_up.weight"))?,
                down: m(format!("{b}.ffn_down.weight"))?,
            });
        }
        Ok(Self { embd: Mat::new(g, "token_embd.weight")?, out_norm: vec_of(g, "output_norm.weight")?, layers, cfg })
    }

    pub fn new_state(&self) -> State {
        let c = &self.cfg;
        let layers = (0..c.n_layer)
            .map(|il| {
                if c.is_attention(il) {
                    LayerState::Attn { k: vec![], v: vec![] }
                } else {
                    LayerState::Delta { tail: vec![0.0; c.conv_dim() * (c.conv_k - 1)], s: vec![0.0; c.nv * c.dk * c.dv] }
                }
            })
            .collect();
        State { layers, pos: 0 }
    }

    /// Feed tokens; returns the final-normed hidden state of each, n x n_embd.
    pub fn forward(&self, st: &mut State, ids: &[u32]) -> Vec<f32> {
        let c = &self.cfg;
        let mut out = Vec::with_capacity(ids.len() * c.n_embd);
        let mut x = vec![0f32; c.n_embd];
        for &id in ids {
            self.embd.dequant_row(id as usize, &mut x);
            let mut x = x.clone();
            for (layer, ls) in self.layers.iter().zip(st.layers.iter_mut()) {
                let h = rms_norm(&x, &layer.attn_norm, c.eps);
                let mix = match (&layer.mixer, ls) {
                    (Mixer::Delta(d), LayerState::Delta { tail, s }) => self.delta(d, &h, tail, s),
                    (Mixer::Attn(a), LayerState::Attn { k, v }) => self.attn(a, &h, k, v, st.pos),
                    _ => unreachable!("state kind follows the layer kind"),
                };
                x.iter_mut().zip(&mix).for_each(|(a, b)| *a += b);
                let h = rms_norm(&x, &layer.post_norm, c.eps);
                let (g, u) = (layer.gate.matvec(&h), layer.up.matvec(&h));
                let act: Vec<f32> = g.iter().zip(&u).map(|(g, u)| silu(*g) * u).collect();
                let ffn = layer.down.matvec(&act);
                x.iter_mut().zip(&ffn).for_each(|(a, b)| *a += b);
            }
            st.pos += 1;
            out.extend(rms_norm(&x, &self.out_norm, c.eps));
        }
        out
    }

    fn delta(&self, d: &Delta, h: &[f32], tail: &mut [f32], s: &mut [f32]) -> Vec<f32> {
        let c = &self.cfg;
        let (nk, nv, dk, dv, kk) = (c.nk, c.nv, c.dk, c.dv, c.conv_k);
        let (key_dim, value_dim) = (nk * dk, nv * dv);
        let (qkv, z) = rayon::join(|| d.qkv.matvec(h), || d.gate.matvec(h));
        let (beta, alpha) = (d.beta.matvec(h), d.alpha.matvec(h));

        // causal depthwise conv over the last kk inputs of each channel, then SiLU.
        // conv weight is [channel][tap]; the last tap multiplies the current input.
        let mut conved = vec![0f32; qkv.len()];
        for (ch, o) in conved.iter_mut().enumerate() {
            let t = &mut tail[ch * (kk - 1)..(ch + 1) * (kk - 1)];
            let w = &d.conv[ch * kk..(ch + 1) * kk];
            let mut acc = w[kk - 1] * qkv[ch];
            for j in 0..kk - 1 {
                acc += w[j] * t[j];
            }
            *o = silu(acc);
            t.rotate_left(1);
            t[kk - 2] = qkv[ch];
        }
        let (q, rest) = conved.split_at_mut(key_dim);
        let (k, v) = rest.split_at_mut(key_dim);
        let mut o = vec![0f32; value_dim];
        for hd in 0..nv {
            // key/query heads are shared when nv > nk (here nv == nk)
            let kh = hd * nk / nv;
            let qh = &mut q[kh * dk..(kh + 1) * dk];
            let kh_ = &mut k[kh * dk..(kh + 1) * dk];
            // the heads are normalized per use; copy so shared heads stay intact
            let mut qn = qh.to_vec();
            let mut kn = kh_.to_vec();
            l2_normalize(&mut qn);
            l2_normalize(&mut kn);
            qn.iter_mut().for_each(|x| *x *= (dk as f32).powf(-0.5));
            let vh = &v[hd * dv..(hd + 1) * dv];
            let g = softplus(alpha[hd] + d.dt_bias[hd]) * d.a[hd];
            let (decay, bt) = (g.exp(), sigmoid(beta[hd]));
            let sh = &mut s[hd * dk * dv..(hd + 1) * dk * dv];
            // S <- decay S ; delta = beta (v - S^T k) ; S += k delta^T ; o = S^T q
            sh.iter_mut().for_each(|x| *x *= decay);
            let mut delta = vec![0f32; dv];
            for (j, dj) in delta.iter_mut().enumerate() {
                let kv: f32 = (0..dk).map(|i| sh[i * dv + j] * kn[i]).sum();
                *dj = (vh[j] - kv) * bt;
            }
            for i in 0..dk {
                for j in 0..dv {
                    sh[i * dv + j] += kn[i] * delta[j];
                }
            }
            let oh = &mut o[hd * dv..(hd + 1) * dv];
            for (j, oj) in oh.iter_mut().enumerate() {
                *oj = (0..dk).map(|i| sh[i * dv + j] * qn[i]).sum();
            }
            // gated RMSNorm: norm(o) * w * silu(z)
            let ss = oh.iter().map(|v| v * v).sum::<f32>() / dv as f32;
            let inv = 1.0 / (ss + c.eps).sqrt();
            for (j, oj) in oh.iter_mut().enumerate() {
                *oj = *oj * inv * d.norm[j] * silu(z[hd * dv + j]);
            }
        }
        d.out.matvec(&o)
    }

    fn attn(&self, a: &Attn, h: &[f32], kc: &mut Vec<f32>, vc: &mut Vec<f32>, pos: usize) -> Vec<f32> {
        let c = &self.cfg;
        let (nh, nkv, hd) = (c.n_head, c.n_head_kv, c.head_dim);
        let qg = a.q.matvec(h); // per head: [q (hd), gate (hd)]
        let (mut k, v) = (a.k.matvec(h), a.v.matvec(h));
        let mut q = vec![0f32; nh * hd];
        let mut gate = vec![0f32; nh * hd];
        for i in 0..nh {
            q[i * hd..(i + 1) * hd].copy_from_slice(&qg[i * 2 * hd..i * 2 * hd + hd]);
            gate[i * hd..(i + 1) * hd].copy_from_slice(&qg[i * 2 * hd + hd..(i + 1) * 2 * hd]);
        }
        for i in 0..nh {
            let n = rms_norm(&q[i * hd..(i + 1) * hd], &a.q_norm, c.eps);
            q[i * hd..(i + 1) * hd].copy_from_slice(&n);
            rope(&mut q[i * hd..(i + 1) * hd], pos, c.rope_dim, c.rope_base);
        }
        for i in 0..nkv {
            let n = rms_norm(&k[i * hd..(i + 1) * hd], &a.k_norm, c.eps);
            k[i * hd..(i + 1) * hd].copy_from_slice(&n);
            rope(&mut k[i * hd..(i + 1) * hd], pos, c.rope_dim, c.rope_base);
        }
        kc.extend_from_slice(&k);
        vc.extend_from_slice(&v);
        let n = kc.len() / (nkv * hd);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut out = vec![0f32; nh * hd];
        for i in 0..nh {
            let kvh = i / (nh / nkv);
            let qi = &q[i * hd..(i + 1) * hd];
            let mut sc: Vec<f32> = (0..n).map(|t| dot(qi, &kc[(t * nkv + kvh) * hd..(t * nkv + kvh + 1) * hd]) * scale).collect();
            let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0;
            for s in sc.iter_mut() {
                *s = (*s - mx).exp();
                sum += *s;
            }
            let oi = &mut out[i * hd..(i + 1) * hd];
            for (t, s) in sc.iter().enumerate() {
                let vt = &vc[(t * nkv + kvh) * hd..(t * nkv + kvh + 1) * hd];
                for (o, v) in oi.iter_mut().zip(vt) {
                    *o += s / sum * v;
                }
            }
            for (j, o) in oi.iter_mut().enumerate() {
                *o *= sigmoid(gate[i * hd + j]);
            }
        }
        a.o.matvec(&out)
    }

    /// Next-token logits from a final-normed hidden state, through the tied
    /// embedding table (the LM head of the base model; decision models use
    /// their own readout instead).
    pub fn lm_logits(&self, hidden: &[f32]) -> Vec<f32> {
        self.embd.matvec(hidden)
    }
}

// -------------------------------------------------------------------- CLI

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

fn log_softmax(z: &[f32]) -> Vec<f32> {
    let mx = z.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let lse = mx + z.iter().map(|v| (v - mx).exp()).sum::<f32>().ln();
    z.iter().map(|v| v - lse).collect()
}

pub fn cli(args: &[String]) -> Result<()> {
    let usage = "usage: vulcan qwen35 top|cmp <model> <text> | gen <model> <text> [n]";
    let (cmd, model) = (args.first().context(usage)?, args.get(1).context(usage)?);
    let g = Gguf::open(&resolve(model)?)?;
    let tok = Tokenizer::from_gguf(&g)?;
    let m = Qwen35::load(&g)?;
    let text = args.get(2).context(usage)?;
    let mut ids = tok.encode(text, true)?;
    println!("tokens: {ids:?}");
    let mut st = m.new_state();
    let n = m.cfg.n_embd;
    match cmd.as_str() {
        "top" => {
            let t0 = std::time::Instant::now();
            let h = m.forward(&mut st, &ids);
            let lp = log_softmax(&m.lm_logits(&h[h.len() - n..]));
            println!("{} tokens in {:.1}s", ids.len(), t0.elapsed().as_secs_f32());
            let mut idx: Vec<usize> = (0..lp.len()).collect();
            idx.sort_by(|&a, &b| lp[b].total_cmp(&lp[a]));
            for &i in &idx[..10] {
                println!("{i:>7} {:>9.4} {:?}", lp[i], String::from_utf8_lossy(&tok.token_bytes(i as u32)));
            }
        }
        "gen" => {
            let count: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(20);
            let mut h = m.forward(&mut st, &ids);
            print!("{text}");
            for _ in 0..count {
                let lp = m.lm_logits(&h[h.len() - n..]);
                let next = (0..lp.len()).max_by(|&a, &b| lp[a].total_cmp(&lp[b])).unwrap() as u32;
                if tok.stop.contains(&next) {
                    break;
                }
                print!("{}", String::from_utf8_lossy(&tok.token_bytes(next)));
                use std::io::Write;
                std::io::stdout().flush()?;
                ids.push(next);
                h = m.forward(&mut st, &[next]);
            }
            println!();
        }
        "cmp" => {
            // GPU model against this decoder on the same tokens: log-prob difference
            let t0 = std::time::Instant::now();
            let h = m.forward(&mut st, &ids);
            let want = log_softmax(&m.lm_logits(&h[h.len() - n..]));
            println!("cpu: {:.1}s", t0.elapsed().as_secs_f32());
            let opts = crate::model::LoadOptions { n_ctx: 512, kv_q8: false, n_slots: 1, vram_limit_mib: None, gpu_only: true };
            let mut gpu = crate::model::Model::load(Gguf::open(&resolve(model)?)?, "qwen35".into(), &opts)?;
            let mut got = Vec::new();
            for rep in 0..2 {
                gpu.truncate(0);
                let t1 = std::time::Instant::now();
                got = log_softmax(&gpu.eval(&ids)?);
                println!("gpu run {rep}: {:.0} ms", t1.elapsed().as_secs_f64() * 1e3);
            }
            let mut idx: Vec<usize> = (0..want.len()).collect();
            idx.sort_by(|&a, &b| want[b].total_cmp(&want[a]));
            let mut worst = 0f32;
            for &i in &idx[..10] {
                worst = worst.max((want[i] - got[i]).abs());
                println!("{i:>7} cpu {:>9.4} gpu {:>9.4} {:?}", want[i], got[i], String::from_utf8_lossy(&tok.token_bytes(i as u32)));
            }
            println!("max |diff| over the CPU top-10: {worst:.4}; argmax cpu {} gpu {}", idx[0], (0..got.len()).max_by(|&a, &b| got[a].total_cmp(&got[b])).unwrap());
        }
        _ => bail!("{usage}"),
    }
    Ok(())
}
