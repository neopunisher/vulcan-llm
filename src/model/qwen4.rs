//! Qwen 4 (`general.architecture = qwen4exp`, Qwen4-35B-A3B), following
//! llama.cpp's src/models/qwen4exp.cpp.
//!
//! The layer stack is Qwen3.5's hybrid (three Gated DeltaNet layers, then one
//! gated attention layer), with these differences:
//! - Hyper-connections: each token carries HC residual streams of E values,
//!   all starting as the embedding. Before each block a low-rank mixer reads
//!   the grouped-RMS-normed streams `xn` and collapses them to one input,
//!   mean_s(xn_s * sigmoid(up(silu(down(xn) / HC)))), and also yields HC
//!   injection logits; the block's output is added to stream s scaled by
//!   2 * sigmoid(inject_s). The output head has its own mixer and no norm.
//! - Feed-forward: 256 routed experts (top 8 of a softmax, renormalised) plus a
//!   shared expert gated by sigmoid(w . x). The routed experts (~20 GB) are
//!   computed on the CPU straight from the mmap'd file (moe_cpu.rs) while the
//!   GPU computes the shared expert.
//! - Layer 1 adds a per-layer n-gram embedding (PLE): 16 rows of a 160M-row
//!   hashed table, picked from the last two and three tokens, gated into each
//!   stream and passed through a dilated causal conv.
//! - The DeltaNet output gate is sigmoid, not silu (delta.comp's GATE).
//! - Attention layers use Qwen Sparse Attention: each query attends to the
//!   top 512 groups of 4 cached tokens plus the unfinished last group. Up to
//!   512 groups that is every token, so attention here is dense and exact for
//!   the first 2048 positions; longer contexts are refused until QSA lands.

use super::*;
use super::expert_cache::ExpertCache;
use crate::moe_cpu::{self, ExpertMat, Experts};

/// Rank of the hyper-connection mixers (`hyper_connection.low_rank`).
pub const HC_LR: usize = 256;
/// Dense attention is exact while every pooled group is selected.
pub const DENSE_LIMIT: usize = 2048;

pub fn hc_count(g: &Gguf) -> Result<usize> {
    Ok(g.u("qwen4exp.hyper_connection.count")? as usize)
}

/// One hyper-connection mixer's low-rank projections. Its grouped-norm
/// weights are the layer's `attn_norm` / `ffn_norm` (or the model's `out_norm`).
struct HcW {
    /// [down | inject]: HC_LR + n_inj rows over HC*E columns
    down: Matrix,
    /// HC*E rows over HC_LR columns
    up: Matrix,
    n_inj: usize,
}

struct Q4Layer {
    attn: HcW,
    ffn: HcW,
    /// expert logits, then the shared expert's gate logit: n_experts + 1 rows
    router: Matrix,
    /// routed experts in the GGUF: gate, up, down
    experts: [TensorInfo; 3],
}

/// The per-layer n-gram embedding.
struct Ple {
    layer: usize,
    ngram: usize,
    per_gram: usize,
    mult: Vec<u64>,
    offsets: Vec<u64>,
    vocab: Vec<u64>,
    eos: u32,
    table: TensorInfo,
    head_dim: usize,
    scale: f32,
    key: Matrix,
    value: Matrix,
    /// norm weights: key | query | conv, each [HC][E]
    w: Buffer,
    conv: Buffer,
    /// the conv's input history per slot, [slot][HC*E][(K-1)*ngram]
    hist: Buffer,
    /// host-written embedding rows of the chunk, and their VRAM copy
    emb_in: Buffer,
    emb: Buffer,
    key_out: Buffer,
    val_out: Buffer,
    cn: Buffer,
}

struct K4 {
    hc_norm: Kernel,
    hc_mix: Kernel,
    ple: Kernel,
    ple_conv: Kernel,
}

/// Expert selection counts per layer (VULCAN_Q4_STATS), printed on drop of the model.
pub(super) static ROUTE_STATS: std::sync::Mutex<Vec<Vec<u32>>> = std::sync::Mutex::new(vec![]);

/// Share of the routing that the `k` most used experts of each layer took.
pub(super) fn print_route_stats() {
    let st = ROUTE_STATS.lock().unwrap();
    for k in [8usize, 16, 32, 64] {
        let mut shares = vec![];
        for l in st.iter() {
            let mut v = l.clone();
            v.sort_unstable_by(|a, b| b.cmp(a));
            let tot: u32 = v.iter().sum();
            if tot > 0 {
                shares.push(v[..k.min(v.len())].iter().sum::<u32>() as f64 / tot as f64);
            }
        }
        if !shares.is_empty() {
            let mean = shares.iter().sum::<f64>() / shares.len() as f64;
            let min = shares.iter().cloned().fold(1.0, f64::min);
            eprintln!("top {k:>2} experts/layer: {:.1}% of routing (worst layer {:.1}%)", mean * 100.0, min * 100.0);
        }
    }
}

impl Q4 {
    /// The HC mixers and router of one layer, for `vulcan matbench`.
    pub(super) fn bench_matrices(&self) -> Vec<&Matrix> {
        let l = &self.layers[0];
        vec![&l.attn.down, &l.attn.up, &l.router]
    }
}

pub struct Q4 {
    hc: usize,
    /// sequence slots (decode streams); per-slot state is the PLE conv history
    n_slots: usize,
    n_experts: usize,
    used: usize,
    layers: Vec<Q4Layer>,
    head: HcW,
    ple: Option<Ple>,
    k: K4,
    /// residual streams [t][HC][E], their normed copy, the up projection
    res: Buffer,
    xn: Buffer,
    g: Buffer,
    /// down(+inject) output [t][HC_LR + HC], its activation [t][HC_LR]
    raw: Buffer,
    lo: Buffer,
    /// injection logits of the attention and FFN mixers, [t][HC]
    inj_a: Buffer,
    inj_f: Buffer,
    /// router output [t][n_experts + 1], shared expert output, routed experts' sum
    rout: Buffer,
    shx: Buffer,
    moe: Buffer,
    /// read by the CPU: per token the FFN input (E) then the router output
    cpu_x: Buffer,
    /// written by the CPU: the routed experts' sum per token
    cpu_y: Buffer,
    /// hot routed experts in spare VRAM (decode only)
    cache: Option<std::cell::RefCell<ExpertCache>>,
    /// VULCAN_Q4_DUMP: intermediates read back at every CPU sync, printed like
    /// llama-eval-callback (first and last values per token, and the sum)
    dbg: Option<Buffer>,
}

fn dump(name: &str, v: &[f32], n: usize) {
    let w = v.len() / n;
    eprintln!("dump {name} [{w}, {n}]");
    for t in 0..n {
        let r = &v[t * w..(t + 1) * w];
        eprintln!("    [{:12.4} {:12.4} {:12.4} ... {:12.4} {:12.4} {:12.4}]", r[0], r[1], r[2], r[w - 3], r[w - 2], r[w - 1]);
    }
    eprintln!("    sum = {:.6}", v.iter().map(|&x| x as f64).sum::<f64>());
}

fn floats_any(g: &Gguf, name: &str, len: usize) -> Result<Vec<f32>> {
    let t = g.tensor(name).with_context(|| format!("model is missing tensor {name}"))?;
    ensure!(t.n_elems() as usize == len, "{name}: {} values, expected {len}", t.n_elems());
    let mut v = vec![0f32; len];
    repack::dequantize_row(t.ty, &g.read(t)?, &mut v)?;
    Ok(v)
}

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

impl Q4 {
    pub fn load(ld: &mut Loader, g: &Gguf, hp: &Arch, n_slots: usize) -> Result<Q4> {
        let e = hp.n_embd;
        let hc = hc_count(g)?;
        let lr = g.u("qwen4exp.hyper_connection.low_rank")? as usize;
        ensure!(lr == HC_LR, "hyper-connection rank {lr} unsupported ({HC_LR} only)");
        let Ffn::Experts { n: n_experts, used } = hp.ffn else { bail!("Qwen 4 without experts") };
        ensure!(moe_cpu::available(), "Qwen 4's experts run on the CPU, which needs AVX2 and FMA");
        let gpu = ld.gpu;
        let k = K4 {
            hc_norm: gpu.kernel("hc_norm", spv!("hc_norm"), 5, &[])?,
            hc_mix: gpu.kernel("hc_mix", spv!("hc_mix"), 4, &[])?,
            ple: gpu.kernel("ple", spv!("ple"), 5, &[])?,
            ple_conv: gpu.kernel("ple_conv", spv!("ple_conv"), 5, &[g.u("qwen4exp.ple.conv_kernel").unwrap_or(4) as u32, g.u("qwen4exp.ple.ngram_size").unwrap_or(3) as u32])?,
        };
        let hcw = |ld: &mut Loader, down: &str, up: &str, n_inj: usize| -> Result<HcW> {
            Ok(HcW { down: ld.matrix(down, hc * e, lr + n_inj, None)?, up: ld.matrix(up, lr, hc * e, None)?, n_inj })
        };
        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            let n = |s: &str| format!("blk.{il}.{s}.weight");
            ensure!(g.tensor(&n("hc_attn_down_inject")).is_some(), "blk.{il}: separate hc down/inject tensors are not supported");
            let attn = hcw(ld, &n("hc_attn_down_inject"), &n("hc_attn_up"), hc)?;
            let ffn = hcw(ld, &n("hc_ffn_down_inject"), &n("hc_ffn_up"), hc)?;
            // router rows, then the shared expert's gate as one more row
            let mut r = bytes(&floats_any(g, &n("ffn_gate_inp"), e * n_experts)?);
            r.extend(bytes(&floats_any(g, &n("ffn_gate_inp_shexp"), e)?));
            let router = ld.pack(&n("ffn_gate_inp"), Fmt::F32, e, &r, n_experts + 1, None)?;
            let ex = |s: &str| ld.info(&n(s));
            let experts = [ex("ffn_gate_exps")?, ex("ffn_up_exps")?, ex("ffn_down_exps")?];
            for (t, (cols, rows)) in experts.iter().zip([(e, hp.n_ff), (e, hp.n_ff), (hp.n_ff, e)]) {
                ensure!(t.dims == [cols as u64, rows as u64, n_experts as u64], "{}: shape {:?}", t.name, t.dims);
                ExpertMat::new(t.ty, g.data(t), rows, cols, n_experts)?;
            }
            layers.push(Q4Layer { attn, ffn, router, experts });
        }
        let head = hcw(ld, "output_hc_down.weight", "output_hc_up.weight", 0)?;

        let nb = N_BATCH;
        let dev = |ld: &mut Loader, floats: usize| ld.place((floats.max(4) * 4) as u64);
        let ple = match g.get("qwen4exp.ple.layers").and_then(|v| v.as_arr()) {
            None => None,
            Some(ls) => {
                ensure!(ls.len() == 1, "only one PLE layer is supported");
                let layer = ls[0].as_u64().context("PLE layer")? as usize;
                ensure!(layer < hp.n_layer && !hp.is_attn(layer), "PLE layer {layer} must be a delta layer");
                let arr = |k: &str| -> Result<Vec<u64>> {
                    g.get(&format!("qwen4exp.ple.{k}")).and_then(|v| v.as_arr()).with_context(|| format!("missing qwen4exp.ple.{k}"))?.iter().map(|v| v.as_u64().context("PLE array")).collect()
                };
                let ngram = g.u("qwen4exp.ple.ngram_size")? as usize;
                let per_gram = g.u("qwen4exp.ple.heads_per_ngram")? as usize;
                let kern = g.u("qwen4exp.ple.conv_kernel")? as usize;
                let head_dim = g.u("qwen4exp.embedding_length_per_layer_input")? as usize;
                let n_heads = (ngram - 1) * per_gram;
                ensure!(n_heads * head_dim == e, "PLE: {n_heads} heads of {head_dim} do not make the embedding width {e}");
                let (mult, offsets, vocab) = (arr("layer_multipliers")?, arr("head_offsets")?, arr("head_vocab_sizes")?);
                ensure!(mult.len() >= ngram && offsets.len() >= n_heads && vocab.len() >= n_heads, "PLE: short hash arrays");
                let table = ld.info("per_layer_token_embd.weight")?;
                ensure!(table.dims[0] as usize == head_dim, "PLE table rows are {} wide, expected {head_dim}", table.dims[0]);
                let rows = (0..n_heads).map(|h| offsets[h] + vocab[h]).max().unwrap_or(0);
                ensure!(table.dims[1] >= rows, "PLE table has {} rows, the hash needs {rows}", table.dims[1]);
                let scale = match g.tensor("per_layer_token_embd.scale") {
                    Some(_) => floats_any(g, "per_layer_token_embd.scale", 1)?[0],
                    None => 1.0,
                };
                let n = |s: &str| format!("blk.{layer}.{s}.weight");
                let mut w = floats_any(g, &n("ple_norm_key"), hc * e)?;
                w.extend(floats_any(g, &n("ple_norm_query"), hc * e)?);
                w.extend(floats_any(g, &n("ple_norm_conv"), hc * e)?);
                let hist_len = hc * e * (kern - 1) * ngram;
                Some(Ple {
                    layer,
                    ngram,
                    per_gram,
                    mult,
                    offsets,
                    vocab,
                    eos: g.u("qwen4exp.ple.eos_token_id")? as u32,
                    table,
                    head_dim,
                    scale,
                    key: ld.matrix(&n("ple_key"), e, hc * e, None)?,
                    value: ld.matrix(&n("ple_value"), e, e, None)?,
                    w: ld.put(&bytes(&w))?,
                    conv: ld.put(&bytes(&floats_any(g, &n("ple_conv1d"), hc * e * kern)?))?,
                    hist: ld.put(&vec![0u8; n_slots * hist_len * 4])?,
                    emb_in: gpu.alloc((nb * e * 4) as u64, Mem::Host)?,
                    emb: dev(ld, nb * e)?,
                    key_out: dev(ld, nb * hc * e)?,
                    val_out: dev(ld, nb * e)?,
                    cn: dev(ld, nb * hc * e)?,
                })
            }
        };
        Ok(Q4 {
            hc,
            n_slots,
            n_experts,
            used,
            layers,
            head,
            ple,
            k,
            res: dev(ld, nb * hc * e)?,
            xn: dev(ld, nb * hc * e)?,
            g: dev(ld, nb * hc * e)?,
            raw: dev(ld, nb * (lr + hc))?,
            lo: dev(ld, nb * lr)?,
            inj_a: dev(ld, nb * hc)?,
            inj_f: dev(ld, nb * hc)?,
            rout: dev(ld, nb * (n_experts + 1))?,
            shx: dev(ld, nb * e)?,
            moe: dev(ld, nb * e)?,
            cpu_x: gpu.alloc((nb * (e + n_experts + 1) * 4) as u64, Mem::Readback)?,
            cpu_y: gpu.alloc((nb * e * 4) as u64, Mem::Host)?,
            cache: None,
            dbg: if std::env::var_os("VULCAN_Q4_DUMP").is_some() { Some(gpu.alloc((nb * (2 * hc * e + 2 * e + 2 * hc) * 4) as u64, Mem::Readback)?) } else { None },
        })
    }

    /// The expert cache, from the VRAM left after everything else.
    /// VULCAN_Q4_CACHE=<slots per layer> caps it (0 = off).
    pub fn alloc_cache(&mut self, ld: &mut Loader, hp: &Arch) -> Result<()> {
        let want = std::env::var("VULCAN_Q4_CACHE").ok().and_then(|v| v.parse().ok());
        if want == Some(0) {
            return Ok(());
        }
        let experts: Vec<[TensorInfo; 3]> = self.layers.iter().map(|l| l.experts.clone()).collect();
        self.cache = ExpertCache::new(ld, &experts, hp.n_embd, hp.n_ff, self.used, self.n_slots, want)?.map(std::cell::RefCell::new);
        Ok(())
    }

    pub fn stop_cache(&mut self) {
        if let Some(c) = &self.cache {
            c.borrow_mut().join();
        }
    }

    pub fn print_cache_stats(&self) {
        if let Some(c) = &self.cache {
            let c = c.borrow();
            eprintln!(
                "expert cache: {} slots/layer ({:.0} MiB), {:.1}% of decode routing hit",
                c.slots,
                c.bytes() as f64 / 1048576.0,
                100.0 * c.hits as f64 / c.routed.max(1) as f64
            );
        }
    }

    /// Bytes of one slot's state: what `reset` copies from `zeros`.
    pub fn state_bytes(&self) -> usize {
        self.ple.as_ref().map_or(0, |p| p.hist.size as usize / self.n_slots)
    }

    /// Where slot `s`'s state lives, for snapshots.
    pub fn state_range(&self, s: usize) -> Option<(vk::Buffer, u64, u64)> {
        let one = self.state_bytes() as u64;
        self.ple.as_ref().map(|p| (p.hist.buf, s as u64 * one, one))
    }

    pub fn reset(&self, r: &mut Rec, zeros: &Buffer, s: usize) {
        if let Some(p) = &self.ple {
            let one = self.state_bytes() as u64;
            r.copy(zeros.all(), p.hist.at(s as u64 * one), one);
        }
    }

    /// The table rows of each token's n-grams, written to `emb_in`: `tokens`
    /// are `prevs.len()` sequences of `tps` tokens, `prevs` their contexts.
    fn ple_rows(&self, g: &Gguf, prevs: &[&[u32]], tokens: &[u32], tps: usize) -> Result<()> {
        for (j, prev) in prevs.iter().enumerate() {
            self.ple_rows_seq(g, prev, &tokens[j * tps..(j + 1) * tps], j * tps)?;
        }
        Ok(())
    }

    /// `ple_rows` for one sequence, whose tokens start at row `at`.
    fn ple_rows_seq(&self, g: &Gguf, prev: &[u32], tokens: &[u32], at: usize) -> Result<()> {
        let Some(p) = &self.ple else { return Ok(()) };
        let n_heads = (p.ngram - 1) * p.per_gram;
        let rb = p.table.n_bytes() / p.table.dims[1] as usize;
        let data = g.data(&p.table);
        let out = unsafe { std::slice::from_raw_parts_mut((p.emb_in.ptr as *mut f32).add(at * n_heads * p.head_dim), tokens.len() * n_heads * p.head_dim) };
        let all: Vec<u32> = prev[prev.len().saturating_sub(p.ngram - 1)..].iter().chain(tokens).copied().collect();
        let base = all.len() - tokens.len();
        let mut row = vec![0f32; p.head_dim];
        for i in 0..tokens.len() {
            // ctx[s]: the token s positions back; a missing one, an EOS, and
            // everything before an EOS read as EOS (the token's own EOS does not cut)
            let mut ctx = vec![p.eos as u64; p.ngram];
            ctx[0] = all[base + i] as u64;
            for s in 1..p.ngram {
                match (base + i).checked_sub(s).map(|j| all[j]) {
                    Some(t) if t != p.eos => ctx[s] = t as u64,
                    _ => break,
                }
            }
            for n in 2..=p.ngram {
                let mut mixed = ctx[0].wrapping_mul(p.mult[0]);
                for j in 1..n {
                    mixed ^= ctx[j].wrapping_mul(p.mult[j]);
                }
                for gi in 0..p.per_gram {
                    let h = (n - 2) * p.per_gram + gi;
                    let r = (mixed % p.vocab[h] + p.offsets[h]) as usize;
                    repack::dequantize_row(p.table.ty, &data[r * rb..(r + 1) * rb], &mut row)?;
                    let dst = &mut out[(i * n_heads + h) * p.head_dim..][..p.head_dim];
                    for (d, v) in dst.iter_mut().zip(&row) {
                        *d = v * p.scale;
                    }
                }
            }
        }
        Ok(())
    }
}

impl Model {
    fn hc_norm(&self, r: &mut Rec, mode: u32, blk: &Buffer, inj: &Buffer, w: &Buffer, n: usize, skip_norm: bool) {
        let q = self.q4.as_ref().unwrap();
        let e = self.hp.n_embd;
        r.dispatch(
            &q.k.hc_norm,
            &[q.res.all(), blk.all(), inj.all(), w.all(), q.xn.all()],
            &[(e / 4) as u32, q.hc as u32, mode, self.hp.norm_eps.to_bits(), skip_norm as u32],
            [q.hc as u32, n as u32, 1],
        );
        r.barrier();
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_step(&self, r: &mut Rec, mode: u32, a: &Buffer, b: &Buffer, y: &Buffer, z: &Buffer, n: usize, width: usize, gs: usize, go: usize) {
        let q = self.q4.as_ref().unwrap();
        r.dispatch(
            &q.k.hc_mix,
            &[a.all(), b.all(), y.all(), z.all()],
            &[mode, n as u32, self.hp.n_embd as u32, q.hc as u32, HC_LR as u32, gs as u32, gs as u32, go as u32],
            [width.div_ceil(64) as u32, n as u32, 1],
        );
        r.barrier();
    }

    /// Collapse the normed streams `xn` into the block input `s.hn`; the
    /// injection logits go to `inj`.
    fn hc_mix(&self, r: &mut Rec, w: &HcW, inj: &Buffer, n: usize) {
        let q = self.q4.as_ref().unwrap();
        let e = self.hp.n_embd;
        self.matmuls(r, &[(&w.down, q.xn.all(), &q.raw)], n);
        // mode 0: n_inj rides in the `gs` slot of the push constants
        r.dispatch(
            &q.k.hc_mix,
            &[q.raw.all(), q.raw.all(), q.lo.all(), inj.all()],
            &[0, n as u32, e as u32, q.hc as u32, HC_LR as u32, w.n_inj as u32, 0, 0],
            [(HC_LR + w.n_inj).div_ceil(64) as u32, n as u32, 1],
        );
        r.barrier();
        self.matmuls(r, &[(&w.up, q.lo.all(), &q.g)], n);
        self.hc_step(r, 1, &q.xn, &q.g, &self.s.hn, &q.g, n, e, 0, 0);
    }

    /// `eval_core` for Qwen 4: `seqs.len()` sequences of `tps` tokens each.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn eval_q4(&mut self, tokens: &[u32], pos0: usize, gaps: &[[u32; 4]], seqs: &[u32], tps: usize, visible: usize, n_logits: usize) -> Result<()> {
        let n = tokens.len();
        for &sq in seqs {
            ensure!(
                self.slot_history(sq as usize).len() + tps <= DENSE_LIMIT,
                "Qwen 4 contexts beyond {DENSE_LIMIT} tokens need sparse attention, which is not implemented yet"
            );
        }
        let t_in = std::time::Instant::now();
        self.write_inputs(tokens, pos0, gaps, seqs)?;
        let q = self.q4.as_ref().unwrap();
        let prevs: Vec<&[u32]> = seqs.iter().map(|&sq| self.slot_history(sq as usize)).collect();
        q.ple_rows(&self.gguf, &prevs, tokens, tps)?;
        if let Some(c) = &q.cache {
            c.borrow_mut().collect();
        }
        if q.dbg.is_some() {
            let e = self.hp.n_embd;
            if let Some(p) = &q.ple {
                dump("ple_embd", unsafe { std::slice::from_raw_parts(p.emb_in.ptr as *const f32, tokens.len() * e) }, tokens.len());
            }
            dump("model.input_embed", unsafe { std::slice::from_raw_parts(self.s.embd_in.ptr as *const f32, tokens.len() * e) }, tokens.len());
        }
        self.timing.inputs += t_in.elapsed();
        let t_rec = std::time::Instant::now();
        let (wait0, cpu0) = (self.timing.wait, self.timing.cpu_ffn);
        let hp = &self.hp;
        let e = hp.n_embd;
        let (ne, used) = (q.n_experts, q.used);
        let s = &self.s;
        let prof_qp = self.profile.as_ref().map(|p| p.0);
        let mut r = begin_segment(&self.gpu, self.cb, prof_qp, self.timing.span)?;
        r.copy(s.embd_in.all(), s.h.all(), (n * e * 4) as u64);
        r.copy(s.rope_in.all(), s.rope.all(), (hp.ropes.len() * N_BATCH * hp.rope_dim * 4) as u64);
        if let Some(p) = &q.ple {
            r.copy(p.emb_in.all(), p.emb.all(), (n * e * 4) as u64);
        }
        // every stream starts as the embedding
        self.hc_norm(&mut r, 2, &s.h, &q.inj_a, &self.layers[0].attn_norm.w, n, true);
        let mut xs: Vec<Vec<f32>> = Vec::new();
        let mut ys = vec![vec![0f32; e]; n];
        for (il, l) in self.layers.iter().enumerate() {
            let ql = &q.layers[il];
            // the previous layer's FFN output joins the streams; then the attention mixer's norm
            let mode = if il == 0 { 0 } else { 1 };
            match q.ple.as_ref().filter(|p| p.layer == il) {
                Some(p) => {
                    if mode == 1 {
                        self.hc_norm(&mut r, 1, &s.tmp, &q.inj_f, &l.attn_norm.w, n, true);
                    }
                    self.matmuls(&mut r, &[(&p.key, p.emb.all(), &p.key_out), (&p.value, p.emb.all(), &p.val_out)], n);
                    r.dispatch(&q.k.ple, &[q.res.all(), p.key_out.all(), p.val_out.all(), p.w.all(), p.cn.all()], &[(e / 4) as u32, q.hc as u32, hp.norm_eps.to_bits()], [q.hc as u32, n as u32, 1]);
                    r.barrier();
                    let ch = q.hc * e;
                    r.dispatch(&q.k.ple_conv, &[q.res.all(), p.cn.all(), p.conv.all(), p.hist.all(), s.seqs.all()], &[ch as u32, tps as u32], [ch.div_ceil(64) as u32, seqs.len() as u32, 1]);
                    r.barrier();
                    self.hc_norm(&mut r, 0, &s.tmp, &q.inj_f, &l.attn_norm.w, n, false);
                }
                None => self.hc_norm(&mut r, mode, &s.tmp, &q.inj_f, &l.attn_norm.w, n, false),
            }
            self.hc_mix(&mut r, &ql.attn, &q.inj_a, n);
            let wo = self.record_mixer(&mut r, l, il, n, pos0, visible, seqs.len() as u32, tps);
            self.matmuls(&mut r, &[(wo, s.ao.all(), &s.tmp)], n);
            self.hc_norm(&mut r, 1, &s.tmp, &q.inj_a, &l.ffn_norm.w, n, false);
            self.hc_mix(&mut r, &ql.ffn, &q.inj_f, n);
            self.matmuls(&mut r, &[(&ql.router, s.hn.all(), &q.rout)], n);
            r.copy(s.hn.all(), q.cpu_x.all(), (n * e * 4) as u64);
            r.copy(q.rout.all(), q.cpu_x.at((n * e * 4) as u64), (n * (ne + 1) * 4) as u64);
            // debug: residual after the attention block, the block output, the injection logits
            if let Some(d) = &q.dbg {
                let he = q.hc * e;
                r.copy(q.res.all(), d.all(), (n * he * 4) as u64);
                r.copy(s.tmp.all(), d.at((n * he * 4) as u64), (n * e * 4) as u64);
                r.copy(q.inj_a.all(), d.at((n * (he + e) * 4) as u64), (n * q.hc * 4) as u64);
            }

            // The shared expert on the GPU while the CPU computes the routed
            // ones; when decoding (one token per stream), also the routed
            // experts held in the cache. Recorded once routing is known, so
            // only the cache hits run.
            let cached = tps == 1 && q.cache.is_some();
            let profiled = self.profile.is_some();
            end_segment(r, self.fence, &mut self.timing, &mut self.profile)?;
            let t_cpu = std::time::Instant::now();
            {
                let x = unsafe { std::slice::from_raw_parts(q.cpu_x.ptr as *const f32, n * (e + ne + 1)) };
                let (hx, logits) = x.split_at(n * e);
                xs.clear();
                xs.extend(hx.chunks_exact(e).map(|c| c.to_vec()));
                let mut sel: Vec<Vec<(usize, f32)>> = logits.chunks_exact(ne + 1).map(|lg| moe_cpu::route(&lg[..ne], used)).collect();
                // the most hits of any token: the cached experts' dispatch width
                let mut hits = 0;
                if let Some(c) = &q.cache {
                    let mut c = c.borrow_mut();
                    for t in &sel {
                        c.note(il, t);
                    }
                    if cached {
                        for (t, st) in sel.iter_mut().enumerate() {
                            let cpu = c.split(il, t, st);
                            hits = hits.max(used - cpu.len());
                            *st = cpu;
                        }
                    }
                }
                let mut rp = begin_segment(&self.gpu, self.cb_par, if profiled { prof_qp } else { None }, if profiled { None } else { self.timing.span_par })?;
                if let Some(c) = &q.cache {
                    c.borrow_mut().record_pending(&mut rp, il);
                }
                let k = self.gated_into(&mut rp, &l.ffn, n, s.part.all());
                self.reduce(&mut rp, s.part.all(), &q.shx, e, k, n);
                if cached {
                    rp.barrier();
                    let c = q.cache.as_ref().unwrap();
                    if hits > 0 {
                        self.cached_experts(&mut rp, il, hits, n);
                    }
                    // q.moe = cached experts + sigmoid(gate) * shared
                    let c = c.borrow();
                    let sum = if hits > 0 { &c.sum } else { &self.zeros };
                    self.hc_step(&mut rp, 2, sum, &q.shx, &q.moe, &q.rout, n, e, ne + 1, ne);
                }
                if profiled {
                    end_segment(rp, self.fence_par, &mut self.timing, &mut self.profile)?;
                } else {
                    if let Some(qp) = self.timing.span_par {
                        unsafe { self.gpu.device.cmd_write_timestamp(self.cb_par, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 1) };
                    }
                    rp.end()?;
                    self.gpu.submit(self.cb_par, self.fence_par)?;
                }
                if std::env::var_os("VULCAN_Q4_STATS").is_some() {
                    let mut st = ROUTE_STATS.lock().unwrap();
                    if st.len() < q.layers.len() {
                        st.resize(q.layers.len(), vec![0u32; ne]);
                    }
                    for s in logits.chunks_exact(ne + 1).map(|lg| moe_cpu::route(&lg[..ne], used)) {
                        for (x, _) in s {
                            st[il][x] += 1;
                        }
                    }
                }
                if let Some(d) = &q.dbg {
                    let he = q.hc * e;
                    let dv = unsafe { std::slice::from_raw_parts(d.ptr as *const f32, n * (he + e + q.hc)) };
                    let mixer = if hp.is_attn(il) { "attn_output" } else { "linear_attn_out" };
                    dump(&format!("{mixer}-{il} (after wo)"), &dv[n * he..n * (he + e)], n);
                    dump(&format!("hc_inject-{il} (attn)"), &dv[n * (he + e)..], n);
                    dump(&format!("hc_combine-{il} (attn)"), &dv[..n * he], n);
                    dump(&format!("hc_mixed-{il} (ffn)"), hx, n);
                    let lg: Vec<f32> = logits.chunks_exact(ne + 1).flat_map(|l| l[..ne].to_vec()).collect();
                    dump(&format!("ffn_moe_logits-{il}"), &lg, n);
                    eprintln!("    experts t0 {:?}", sel[0]);
                }
                let g = &self.gguf;
                let mat = |i: usize, rows: usize, cols: usize| ExpertMat::new(ql.experts[i].ty, g.data(&ql.experts[i]), rows, cols, ne);
                let ex = Experts { gate: mat(0, hp.n_ff, e)?, up: mat(1, hp.n_ff, e)?, down: mat(2, e, hp.n_ff)? };
                let refs: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();
                ex.forward(&refs, &sel, &mut ys);
                if q.dbg.is_some() {
                    dump(&format!("ffn_moe_out-{il} (routed)"), &ys.concat(), n);
                }
                let y = unsafe { std::slice::from_raw_parts_mut(q.cpu_y.ptr as *mut f32, n * e) };
                for (dst, src) in y.chunks_exact_mut(e).zip(&ys) {
                    dst.copy_from_slice(src);
                }
            }
            self.timing.cpu_ffn += t_cpu.elapsed();
            if !profiled {
                let t_wait = std::time::Instant::now();
                self.gpu.wait(self.fence_par)?;
                self.timing.wait += t_wait.elapsed();
                if let Some(qp) = self.timing.span_par {
                    let ts = self.gpu.timestamps(qp, 2)?;
                    self.timing.gpu_par_ms += (ts[1] - ts[0]) as f64 * self.gpu.ts_period_ns as f64 * 1e-6;
                }
            }
            r = begin_segment(&self.gpu, self.cb, prof_qp, self.timing.span)?;
            if cached {
                // FFN output = CPU experts (read from host memory) + the GPU's part, into s.tmp
                self.hc_step(&mut r, 3, &q.cpu_y, &q.moe, &s.tmp, &q.rout, n, e, 0, 0);
            } else {
                r.copy(q.cpu_y.all(), q.moe.all(), (n * e * 4) as u64);
                // FFN output = routed + sigmoid(gate) * shared, into s.tmp
                self.hc_step(&mut r, 2, &q.moe, &q.shx, &s.tmp, &q.rout, n, e, ne + 1, ne);
            }
        }
        // the last FFN output joins the streams; the head's mixer replaces the output norm
        self.hc_norm(&mut r, 1, &s.tmp, &q.inj_f, &self.out_norm.w, n, false);
        self.hc_mix(&mut r, &q.head, &q.inj_f, n);
        if n_logits > 0 {
            let last = s.hn.at(((n - n_logits) * e * 4) as u64);
            self.matmuls(&mut r, &[(&self.output, last, &s.logits)], n_logits);
            r.copy(s.logits.all(), s.readback.all(), (n_logits * hp.n_vocab * 4) as u64);
        }
        end_segment(r, self.fence, &mut self.timing, &mut self.profile)?;
        self.timing.submits += 1;
        self.timing.record += t_rec.elapsed() - (self.timing.wait - wait0) - (self.timing.cpu_ffn - cpu0);
        if let Some(c) = &q.cache {
            let t = std::time::Instant::now();
            let mut c = c.borrow_mut();
            c.decay(n);
            let experts: Vec<[TensorInfo; 3]> = q.layers.iter().map(|l| l.experts.clone()).collect();
            c.refresh(&self.gguf, &experts);
            self.timing.inputs += t.elapsed();
        }
        Ok(())
    }

    /// The cached experts each of `n` tokens chose (ids and weights in the
    /// cache's host buffers, at most `hits` per token) on `s.hn`, their
    /// weighted sums into the cache's `sum`.
    fn cached_experts(&self, r: &mut Rec, il: usize, hits: usize, n: usize) {
        let q = self.q4.as_ref().unwrap();
        let c = q.cache.as_ref().unwrap().borrow();
        let cl = &c.layers[il];
        let (e, ff, used) = (self.hp.n_embd, self.hp.n_ff, q.used);
        let kern = |m: usize| &c.moe[(cl.fmt[m] == Fmt::Q6K) as usize];
        let mm = |r: &mut Rec, m: usize, x: &Buffer, y: &Buffer, rows: usize, cols: usize, x_tok: usize, x_slot: usize| {
            let pc = [(cols / repack::BLOCK) as u32, (cl.bytes[m] / 16) as u32, x_tok as u32, x_slot as u32, rows as u32];
            r.dispatch(kern(m), &[cl.bufs[m].all(), x.all(), y.all(), c.ids.all()], &pc, [rows.div_ceil(repack::TILE) as u32, hits as u32, n as u32]);
        };
        mm(r, 0, &self.s.hn, &c.gx, ff, e, e / 4, 0);
        mm(r, 1, &self.s.hn, &c.ux, ff, e, e / 4, 0);
        r.barrier();
        // over every token's `used` rows; unused ones hold stale values that no weight reads
        self.elt(r, 1, &c.gx, &c.ux, &c.mx, n * used * ff, (0, 0.0));
        r.barrier();
        mm(r, 2, &c.mx, &c.ox, e, ff, used * ff / 4, ff / 4);
        r.barrier();
        r.dispatch(&c.combine, &[c.ox.all(), c.w.all(), c.sum.all()], &[e as u32, hits as u32], [e.div_ceil(64) as u32, n as u32, 1]);
        r.barrier();
    }
}
