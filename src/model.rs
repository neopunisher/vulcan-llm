//! Transformer forward pass on one GCN GPU. All activations are f32 with shape
//! [batch][width]; the KV cache is f16 in VRAM.

use crate::arch::{Arch, Family, Ffn};
use crate::gguf::{GgmlType, Gguf, TensorInfo};
use crate::repack::{self, Fmt};
use crate::vk::{BufRange, Buffer, Gpu, Kernel, Mem, Rec, MAX_TIMESTAMPS};
use anyhow::{bail, ensure, Context, Result};
use ash::vk;
use std::collections::BTreeMap;

/// Prompt tokens evaluated per submission.
pub const N_BATCH: usize = 32;
/// Matmul pipeline widths; a chunk uses the smallest one that holds it. The
/// batch kernel is ALU-bound, so its time grows with the width, not with the
/// tokens actually used: small chunks (prompt tails, chat follow-ups, a few
/// decode streams) get a width that fits them closely.
const WIDTHS: [usize; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, N_BATCH];
const MAX_ATTN_SLICES: usize = 16;
/// VRAM left free for the driver, command buffers and the desktop.
const VRAM_HEADROOM: u64 = 64 << 20;
/// The same for the host-visible VRAM window, which the driver also uses.
const WINDOW_HEADROOM: u64 = 32 << 20;
/// Kept unplanned when placing layers: norms, biases and other small tensors.
const VRAM_SLACK: u64 = 16 << 20;
/// Decode steps of up to this many streams keep the CPU's FFN share on the
/// CPU (`cpu::matmat`); bigger batches (prompts) read it over PCIe instead.
const CPU_DECODE_MAX: usize = 8;
/// Tokens that share one read of an expert's weights.
const MOE_GROUP: usize = 4;
/// Most sequence slots (streams decoded together); each adds a row of logits.
pub const MAX_SLOTS: usize = 16;

macro_rules! spv {
    ($n:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $n, ".spv"))
    };
}

mod expert_cache;
mod qwen4;

/// The batched matmul for `nt` vectors of `cols` columns (the column count is
/// baked in: see shaders/matmul_batch.comp).
fn batch_kernel(gpu: &Gpu, fmt: Fmt, nt: usize, cols: usize) -> Result<Kernel> {
    let spec = [fmt as u32, nt as u32, (cols / 4) as u32, repack::tail(cols) as u32];
    // whole-block rows leave TAIL at its default (compiled out)
    let n = if spec[3] == 0 { 3 } else { 4 };
    gpu.kernel("matmul_batch", spv!("matmul_batch"), 3, &spec[..n])
}

/// The single-token matmul; `tail` as in repack::tail.
fn decode_kernel(gpu: &Gpu, fmt: Fmt, tail: usize) -> Result<Kernel> {
    let spec = [fmt as u32, 1, tail as u32];
    gpu.kernel("matmul", spv!("matmul"), 3, if tail == 0 { &spec[..2] } else { &spec })
}

/// The matmul for a few vectors (shaders/matmul_small.comp), for `nt` vectors
/// of `cols` columns, as workgroups of `ks` waves, with `lds` floats of LDS
/// (`small_lds`).
fn small_kernel(gpu: &Gpu, fmt: Fmt, nt: usize, cols: usize, ks: usize, lds: usize) -> Result<Kernel> {
    // Unrolled, 8 vectors no longer fit the instruction cache: 2 ms slower on
    // Llama 3.2 3B. Workgroups of 2 or 3 waves lose from unrolling even at 2 to
    // 4 vectors: Gemma 3 (10-block matrices, 2 waves) 4 tokens 27.4 -> 25.7 ms
    // without it, while 4-wave models gain up to 1.5%.
    let unroll = nt <= 4 && ks == 4;
    gpu.kernel("matmul_small", spv!("matmul_small"), 3, &[fmt as u32, nt as u32, (cols / 4) as u32, 64 * ks as u32, lds as u32, unroll as u32])
}

/// Compile every matmul variant and exit; with RADV_DEBUG=shaders this dumps
/// their ISA without loading a model.
pub fn compile_matmuls() -> Result<()> {
    let gpu = Gpu::new()?;
    for fmt in [Fmt::Q4K, Fmt::Q6K, Fmt::Q40, Fmt::Q80, Fmt::F16, Fmt::F32] {
        for &nt in &WIDTHS {
            if nt == 1 {
                gpu.kernel("matmul", spv!("matmul"), 3, &[fmt as u32, 1])?;
            } else {
                if nt <= SMALL_MAX {
                    small_kernel(&gpu, fmt, nt, 3072, 4, small_lds(fmt, nt, 4, 4))?;
                }
                batch_kernel(&gpu, fmt, nt, 3072)?;
            }
        }
    }
    Ok(())
}

pub struct Matrix {
    buf: Buffer,
    pub fmt: Fmt,
    pub rows: usize,
    pub cols: usize,
    /// rows were reordered for RoPE
    permuted: bool,
    name: String,
    /// in CPU-cached system RAM: the CPU computes it for single tokens
    cpu: bool,
}

impl Matrix {
    /// The packed weights, for the CPU kernel. Only for `cpu` matrices.
    fn host_bytes(&self) -> &[u8] {
        assert!(self.cpu && !self.buf.ptr.is_null());
        unsafe { std::slice::from_raw_parts(self.buf.ptr, repack::packed_bytes(self.fmt, self.rows, self.cols)) }
    }
}

struct Norm {
    w: Buffer,
    bias: Option<Buffer>,
}

/// All experts of one projection, packed back to back.
struct Experts {
    buf: Buffer,
    fmt: Fmt,
    rows: usize,
    cols: usize,
    /// uvec4s per expert
    stride: usize,
}

enum FeedForward {
    Gated { gate: Matrix, up: Matrix, down: Matrix },
    Plain { up: Matrix, down: Matrix },
    Experts { router: Buffer, gate: Experts, up: Experts, down: Experts },
}

struct AttnW {
    qkv: [Matrix; 3],
    /// added after Q, K and V
    bias: Option<[Buffer; 3]>,
    /// per-head normalisation of Q and K
    qk_norm: Option<[Buffer; 2]>,
    wo: Matrix,
    kc: Buffer,
    vc: Buffer,
}

/// Gated DeltaNet layer (Qwen3.5): projections, causal conv, delta-rule state.
struct DeltaW {
    qkv: Matrix,
    z: Matrix,
    alpha: Matrix,
    beta: Matrix,
    out: Matrix,
    conv: Buffer,
    a: Buffer,
    dt: Buffer,
    norm: Buffer,
    /// last conv_k-1 inputs per channel, and the (dk x dv) state per value
    /// head; one of each per sequence slot
    conv_state: Buffer,
    s_state: Buffer,
}

enum Mixer {
    Attn(AttnW),
    Delta(DeltaW),
}

struct Layer {
    attn_norm: Norm,
    mixer: Mixer,
    post_attn: Option<Norm>,
    ffn_norm: Norm,
    ffn: FeedForward,
    post_ffn: Option<Norm>,
    /// The CPU's share of a gated FFN: the last rows of gate and up and the
    /// matching columns of down, in system RAM. `ffn` holds the rest. A single
    /// token computes both shares at once and sums them; a batch runs both on
    /// the GPU.
    cpu: Option<FeedForward>,
}

struct Kernels {
    /// single token, [format]
    matmul: [Kernel; 6],
    /// single token, rows ending in a partial block; built at load: (format, tail groups)
    matmul_tail: std::cell::RefCell<std::collections::HashMap<(Fmt, usize), Kernel>>,
    /// batched and few-vector, specialised on the column count; built at load:
    /// (format, width, cols, waves per workgroup or 0 for the batch kernel, LDS floats)
    matmul_batch: std::cell::RefCell<std::collections::HashMap<(Fmt, usize, usize, usize, usize), Kernel>>,
    /// [format], only for mixture-of-experts models
    moe: Vec<Kernel>,
    moe_batch: Vec<Kernel>,
    /// router: partial dot products, selection, per-expert entry lists
    route: Option<[Kernel; 3]>,
    combine: Option<Kernel>,
    reduce: Kernel,
    norm: Kernel,
    addnorm: Kernel,
    elt: Kernel,
    store: Kernel,
    /// (waves per GQA group, kernel) for each divisor of the group size
    flash: Vec<(usize, Kernel)>,
    flash_combine: Kernel,
    /// decode gate/up/activation in one pass, [format][silu, gelu]. Opt-in (VULCAN_GLU=1):
    /// it measured 0-2.5% slower than two matmuls + elementwise on the R9 380.
    glu: Vec<[Kernel; 2]>,
    /// hybrid models only: causal conv, delta rule, query/gate split
    conv: Option<Kernel>,
    delta: Option<Kernel>,
    qsplit: Option<Kernel>,
}

struct Scratch {
    h: Buffer,
    hn: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    /// flash attention partials: (max, sum) per split, token and head
    attn_ml: Buffer,
    ao: Buffer,
    tmp: Buffer,
    gate: Buffer,
    up: Buffer,
    mid: Buffer,
    experts_out: Buffer,
    expert_ids: Buffer,
    expert_weights: Buffer,
    expert_logits: Buffer,
    expert_count: Buffer,
    expert_list: Buffer,
    part: Buffer,
    logits: Buffer,
    /// host-written: token embeddings, then the RoPE tables
    embd_in: Buffer,
    rope_in: Buffer,
    /// host-written: per token two (start, length) ranges of cache positions
    /// flash attention skips (branches, see `eval_tree`; slots, see `eval_step`)
    gap: Buffer,
    /// host-written: the recurrent-state slot of each sequence in a chunk
    seqs: Buffer,
    rope: Buffer,
    readback: Buffer,
    /// FFN input read by the CPU, and its output written back
    cpu_x: Buffer,
    cpu_y: Buffer,
    /// gated attention: the q projection's [q|gate] rows, and the gate
    qg: Buffer,
    agate: Buffer,
    /// delta layers: conv input/output, z, alpha, beta
    dqkv: Buffer,
    dz: Buffer,
    dalpha: Buffer,
    dbeta: Buffer,
    /// output-normed hidden rows read back by `eval_hidden`
    hidden_rb: Buffer,
}

pub struct Model {
    pub gpu: Gpu,
    pub hp: Arch,
    kv_q8: bool,
    /// VULCAN_NO_FUSE_STORE: separate reduce / bias passes before the RoPE store (for A/B)
    no_fuse_store: bool,
    pub n_ctx: usize,
    pub name: String,
    pub gguf: Gguf,
    k: Kernels,
    layers: Vec<Layer>,
    out_norm: Norm,
    output: Matrix,
    /// token_embd in its on-disk form, held in RAM so that generation never
    /// waits on a page fault from disk.
    embd: (GgmlType, Vec<u8>),
    s: Scratch,
    cb: vk::CommandBuffer,
    fence: vk::Fence,
    /// the GPU's FFN share, submitted while the CPU computes its own
    cb_par: vk::CommandBuffer,
    fence_par: vk::Fence,
    /// tokens currently held in the KV cache (slot 0)
    pub history: Vec<u32>,
    /// Sequence slots for decoding several streams as one batch: each has its
    /// own recurrent state, row of logits, and tokens cached from a base
    /// position in the KV cache (a multiple of 64). Slot 0's base is always 0
    /// (the single-sequence paths use it); the others move where the caller
    /// places them (`place_slot`). Slots' cached ranges never overlap: writing
    /// over another slot's positions drops them from it.
    pub n_slots: usize,
    /// Most tokens one sequence may hold: n_ctx, or less for Qwen 4 (dense
    /// attention), whose cache can then hold several such sequences.
    pub seq_limit: usize,
    bases: Vec<usize>,
    /// tokens held by slots 1.. (index s-1)
    side: Vec<Vec<u32>>,
    pub prefix_cache: PrefixCache,
    /// zeros the size of the biggest recurrent state, to clear it with a copy
    zeros: Buffer,
    pub vram_bytes: u64,
    pub host_bytes: u64,
    /// FFN weights computed by the CPU during generation
    pub cpu_bytes: u64,
    pub cpu_layers: usize,
    profile: Option<(vk::QueryPool, BTreeMap<&'static str, f64>)>,
    /// Wall time split of eval(): [inputs, record, gpu wait, logits copy], plus
    /// GPU span (first to last command) from two timestamps per submission.
    pub timing: Timing,
    /// Qwen 4's hyper-connections, CPU experts and n-gram embedding
    q4: Option<Box<qwen4::Q4>>,
}

/// A copy of the KV cache for one token prefix, in system RAM.
struct Snapshot {
    tokens: Vec<u32>,
    buf: Buffer,
    /// last use, for least-recently-used eviction
    tick: u64,
}

/// Dropping at least this many cached tokens saves them first.
const SNAPSHOT_MIN: usize = 128;
/// A snapshot is restored only if it covers this many more tokens than the live cache.
const RESTORE_GAIN: usize = 16;
const MAX_SNAPSHOTS: usize = 32;
/// A hybrid model saves a prompt's snapshot when it saves this much prefill
/// (kev: the copy costs ~2.5 ms, 64 tokens of prefill ~60 ms).
const HYBRID_SNAPSHOT_MIN: usize = 64;

/// Saved KV prefixes: a request that shares a long prefix with an earlier one,
/// but not with the one just before it, restores it instead of prefilling.
#[derive(Default)]
pub struct PrefixCache {
    snaps: Vec<Snapshot>,
    /// system RAM the snapshots may hold; 0 turns the cache off
    pub budget: u64,
    tick: u64,
    pub restores: usize,
    pub restored_tokens: usize,
    pub saves: usize,
}

impl PrefixCache {
    fn bytes(&self) -> u64 {
        self.snaps.iter().map(|s| s.buf.size).sum()
    }
}

fn common(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

#[derive(Default)]
pub struct Timing {
    pub inputs: std::time::Duration,
    pub record: std::time::Duration,
    pub wait: std::time::Duration,
    pub logits: std::time::Duration,
    pub cpu_ffn: std::time::Duration,
    pub gpu_ms: f64,
    /// GPU time spent alongside the CPU FFN (not in `gpu_ms`)
    pub gpu_par_ms: f64,
    pub submits: usize,
    span: Option<vk::QueryPool>,
    span_par: Option<vk::QueryPool>,
}

pub struct LoadOptions {
    pub n_ctx: usize,
    /// 8-bit KV cache (one f32 scale per head and position) instead of f16.
    pub kv_q8: bool,
    /// sequence slots for batched decoding (1 = a single sequence)
    pub n_slots: usize,
    /// Cap on VRAM used by this process in MiB (None = what the driver reports free).
    pub vram_limit_mib: Option<u64>,
    /// Never compute on the CPU: what does not fit is read by the GPU over PCIe.
    pub gpu_only: bool,
}

struct Loader<'a> {
    gpu: &'a Gpu,
    g: &'a Gguf,
    staging: Buffer,
    vram_left: u64,
    /// budget left in the host-visible VRAM window, used once the main heap is full
    window_left: u64,
    vram_bytes: u64,
    host_bytes: u64,
    /// while set, allocations go to CPU-cached system RAM (the CPU's FFN shares)
    cpu_side: bool,
    cpu_bytes: u64,
    /// (format, columns) of every matrix, for the batched kernels
    /// (format, rows, cols) of every matrix, for building the matmul pipelines
    shapes: Vec<(Fmt, usize, usize)>,
}

type Perm<'a> = Option<&'a dyn Fn(usize) -> usize>;

impl Loader<'_> {
    /// Allocate in VRAM while the budget lasts, then spill to GPU-visible system RAM.
    fn place(&mut self, size: u64) -> Result<Buffer> {
        if self.cpu_side {
            self.cpu_bytes += size;
            return self.gpu.alloc(size, Mem::Readback);
        }
        if size <= self.vram_left
            && let Ok(b) = self.gpu.alloc(size, Mem::Device)
        {
            self.vram_left -= size;
            self.vram_bytes += size;
            return Ok(b);
        }
        if size <= self.window_left
            && let Ok(b) = self.gpu.alloc(size, Mem::DeviceVisible)
        {
            self.window_left -= size;
            self.vram_bytes += size;
            return Ok(b);
        }
        self.host_bytes += size;
        self.gpu.alloc(size, Mem::Host)
    }

    fn info(&self, name: &str) -> Result<TensorInfo> {
        self.g.tensor(name).cloned().with_context(|| format!("model is missing tensor {name}"))
    }

    fn put(&mut self, bytes: &[u8]) -> Result<Buffer> {
        let b = self.place(bytes.len() as u64)?;
        self.gpu.upload(&self.staging, &b, 0, bytes)?;
        Ok(b)
    }

    /// An F32 tensor, optionally reordered.
    fn floats(&mut self, name: &str, len: usize, perm: Perm) -> Result<Buffer> {
        let t = self.info(name)?;
        ensure!(t.ty == GgmlType::F32 && t.n_elems() as usize == len, "{name}: expected F32[{len}], got {:?} {:?}", t.ty, t.dims);
        let mut data = self.g.read(&t)?;
        if let Some(p) = perm {
            data = (0..len).flat_map(|i| &data[p(i) * 4..p(i) * 4 + 4]).copied().collect();
        }
        self.put(&data)
    }

    fn norm(&mut self, name: &str, len: usize) -> Result<Norm> {
        let w = self.floats(&format!("{name}.weight"), len, None)?;
        let bias = format!("{name}.bias");
        let bias = match self.g.tensor(&bias) {
            Some(_) => Some(self.floats(&bias, len, None)?),
            None => None,
        };
        Ok(Norm { w, bias })
    }

    /// A tensor read for repacking, checked against the expected shape.
    fn quantized(&mut self, name: &str, cols: usize, rows: usize) -> Result<(Fmt, Vec<u8>)> {
        let t = self.info(name)?;
        ensure!(t.dims == [cols as u64, rows as u64], "{name}: shape {:?}, expected [{cols}, {rows}]", t.dims);
        self.weights(&t)
    }

    /// A matrix's bytes in the format its kernel reads (Q5_0 becomes Q8_0).
    /// Q4_0/Q8_0 rows may end in a partial 256-column block; K-quant rows cannot.
    fn weights(&self, t: &TensorInfo) -> Result<(Fmt, Vec<u8>)> {
        let fmt = Fmt::from_type(t.ty).with_context(|| t.name.clone())?;
        let cols = t.dims[0] as usize;
        ensure!(
            cols.is_multiple_of(repack::BLOCK) || (cols.is_multiple_of(32) && matches!(fmt, Fmt::Q40 | Fmt::Q80)),
            "{}: {cols} columns is not a multiple of 256",
            t.name
        );
        let data = self.g.read(t)?;
        Ok((fmt, match t.ty {
            GgmlType::Q5_0 => repack::q5_0_to_q8_0(&data),
            _ if matches!(fmt, Fmt::F16 | Fmt::F32) => repack::float_source(t.ty, &data, fmt)?,
            _ => data,
        }))
    }

    fn pack(&mut self, name: &str, fmt: Fmt, cols: usize, data: &[u8], rows: usize, perm: Perm) -> Result<Matrix> {
        let reordered: Vec<u8>;
        let data = match perm {
            Some(p) => {
                let rb = data.len() / rows;
                reordered = (0..rows).flat_map(|i| &data[p(i) * rb..(p(i) + 1) * rb]).copied().collect();
                &reordered
            }
            None => data,
        };
        let mut packed = vec![0u8; repack::packed_bytes(fmt, rows, cols)];
        repack::repack(fmt, rows, cols, data, &mut packed);
        let buf = self.put(&packed)?;
        if !self.shapes.contains(&(fmt, rows, cols)) {
            self.shapes.push((fmt, rows, cols));
        }
        Ok(Matrix { buf, fmt, rows, cols, permuted: perm.is_some(), name: name.to_string(), cpu: self.cpu_side })
    }

    /// `perm` reorders output rows: new row i is stored row `perm(i)`.
    fn matrix(&mut self, name: &str, cols: usize, rows: usize, perm: Perm) -> Result<Matrix> {
        let (fmt, data) = self.quantized(name, cols, rows)?;
        self.pack(name, fmt, cols, &data, rows, perm)
    }

    /// A gated FFN whose last `cpu_ff` hidden units go to system RAM for the
    /// CPU: rows of gate and up, and the matching 256-column blocks of down.
    fn gated_split(&mut self, il: usize, e: usize, ff: usize, cpu_ff: usize) -> Result<(FeedForward, Option<FeedForward>)> {
        let n = |s: &str| format!("blk.{il}.{s}.weight");
        if cpu_ff == 0 {
            let f = FeedForward::Gated { gate: self.matrix(&n("ffn_gate"), e, ff, None)?, up: self.matrix(&n("ffn_up"), e, ff, None)?, down: self.matrix(&n("ffn_down"), ff, e, None)? };
            return Ok((f, None));
        }
        ensure!(cpu_ff < ff && cpu_ff.is_multiple_of(repack::BLOCK), "CPU share of {cpu_ff} hidden units out of {ff}");
        let gpu_ff = ff - cpu_ff;
        // gate and up: a split by rows, each row is contiguous
        let rows = |me: &mut Self, s: &str| -> Result<[Matrix; 2]> {
            let name = n(s);
            let (fmt, data) = me.quantized(&name, e, ff)?;
            let (g, c) = data.split_at(gpu_ff * (data.len() / ff));
            let gm = me.pack(&format!("{name}[gpu]"), fmt, e, g, gpu_ff, None)?;
            me.cpu_side = true;
            let cm = me.pack(&format!("{name}[cpu]"), fmt, e, c, cpu_ff, None);
            me.cpu_side = false;
            Ok([gm, cm?])
        };
        let [gate_g, gate_c] = rows(self, "ffn_gate")?;
        let [up_g, up_c] = rows(self, "ffn_up")?;
        // down: a split by columns, i.e. a byte range of every row
        let name = n("ffn_down");
        let (fmt, data) = self.quantized(&name, ff, e)?;
        let rb = data.len() / e;
        let cut = rb / (ff / repack::BLOCK) * (gpu_ff / repack::BLOCK);
        let (g, c): (Vec<u8>, Vec<u8>) = (data.chunks_exact(rb).flat_map(|r| &r[..cut]).copied().collect(), data.chunks_exact(rb).flat_map(|r| &r[cut..]).copied().collect());
        let down_g = self.pack(&format!("{name}[gpu]"), fmt, gpu_ff, &g, e, None)?;
        self.cpu_side = true;
        let down_c = self.pack(&format!("{name}[cpu]"), fmt, cpu_ff, &c, e, None);
        self.cpu_side = false;
        Ok((FeedForward::Gated { gate: gate_g, up: up_g, down: down_g }, Some(FeedForward::Gated { gate: gate_c, up: up_c, down: down_c? })))
    }

    fn experts(&mut self, name: &str, cols: usize, rows: usize, n: usize) -> Result<Experts> {
        let t = self.info(name)?;
        ensure!(t.dims == [cols as u64, rows as u64, n as u64], "{name}: shape {:?}", t.dims);
        // the expert kernels have no partial-block path
        ensure!(cols.is_multiple_of(repack::BLOCK), "{name}: {cols} columns is not a multiple of 256");
        let (fmt, data) = self.weights(&t)?;
        let one = repack::packed_bytes(fmt, rows, cols);
        let mut packed = vec![0u8; one * n];
        for (src, dst) in data.chunks_exact(data.len() / n).zip(packed.chunks_exact_mut(one)) {
            repack::repack(fmt, rows, cols, src, dst);
        }
        let buf = self.put(&packed)?;
        Ok(Experts { buf, fmt, rows, cols, stride: one / 16 })
    }
}

/// Threads sharing one column of the delta-rule state (see shaders/delta.comp).
const DELTA_ROWS: u32 = 4;

/// Widest chunk for the few-vector kernel (shaders/matmul_small.comp).
const SMALL_MAX: usize = 8;
/// LDS a workgroup may use (Vulkan's guaranteed minimum; GCN has 64 KiB).
const LDS_BYTES: usize = 32 << 10;
thread_local! {
    /// matbench: the plan to use instead of `plan`'s choice for chunks of more than one token.
    static PLAN_OVERRIDE: std::cell::Cell<Option<Plan>> = const { std::cell::Cell::new(None) };
}

/// How one matmul over a chunk runs.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Plan {
    /// Waves per workgroup of the few-vector kernel, which split its columns;
    /// 0: the single-vector or batch kernel.
    ks: usize,
    /// 256-column blocks per column slice.
    bps: usize,
    slices: usize,
}

impl Plan {
    fn new(ks: usize, n_blocks: usize, want: usize) -> Plan {
        let bps = n_blocks.div_ceil(want.clamp(1, n_blocks));
        Plan { ks, bps, slices: n_blocks.div_ceil(bps) }
    }
}

/// Floats of LDS the few-vector kernel needs: Q4_0's activation sums per 32
/// columns of a slice, then the waves' results.
fn small_lds(fmt: Fmt, nt: usize, ks: usize, bps: usize) -> usize {
    let sums = if fmt == Fmt::Q40 { bps * 8 * nt } else { 0 };
    let waves = if ks > 1 { ks * 64 * nt } else { 0 };
    sums.max(waves).max(1)
}

/// The plan for one matmul of a `rows` x `cols` matrix over `n_tok` vectors.
/// Narrow matrices are cut along their columns to give the 28 CUs enough
/// waves; the best count differs between the memory-bound single vector and
/// the ALU-bound batch.
fn plan(fmt: Fmt, rows: usize, cols: usize, n_tok: usize) -> Plan {
    let n_blocks = repack::n_blocks(cols);
    let tiles = rows.div_ceil(repack::TILE);
    let nt = WIDTHS.iter().copied().find(|&w| w >= n_tok).expect("chunk larger than N_BATCH");
    if let Some(p) = PLAN_OVERRIDE.with(|o| o.get()).filter(|_| nt > 1) {
        return p;
    }
    if nt > 1
        && nt <= SMALL_MAX
        && repack::tail(cols) == 0
        // shaders/matmul_small.comp reads the four quantized formats only
        && !matches!(fmt, Fmt::F16 | Fmt::F32)
        && let Some(p) = small_plan(fmt, n_blocks, nt)
    {
        return p;
    }
    // Tuned on the R9 380 with Llama 3.2 3B.
    // 64 measured best end to end for one token: more slices win in isolation
    // (see `vulcan matbench`) but lose to the extra reduce passes.
    let waves: usize = if nt == 1 { 64 } else { 1024 };
    Plan::new(0, n_blocks, waves.div_ceil(tiles))
}

/// The pipeline cache key of a matmul at width `nt` (see `Kernels::matmul_batch`).
fn mm_key(fmt: Fmt, nt: usize, cols: usize, p: Plan) -> (Fmt, usize, usize, usize, usize) {
    (fmt, nt, cols, p.ks, if p.ks > 0 { small_lds(fmt, nt, p.ks, p.bps) } else { 0 })
}

/// The few-vector kernel's plan, or None if it would not fit the LDS.
///
/// Every wave takes exactly one 256-column block: a workgroup's ks waves split
/// a slice of ks blocks. ks is 4 if it divides the blocks evenly, else 3 or 2,
/// so no wave of the last slice idles; only a block count none of those divide
/// (or that would need more than 12 slices of 3 or 2) gets an uneven last slice
/// of ks = 4. Measured on the R9 380 (`vulcan matbench --batch --nt N`, then
/// end to end): fewer waves per workgroup or more blocks per wave look as good
/// in isolation, but q/k/v and gate/up run concurrently in a layer, where many
/// small workgroups fill the GPU better. Gemma 3's 2560 columns (10 blocks)
/// were the case that showed it: 4 waves and 4 / 4 / 2 blocks per slice made 4
/// tokens slower than the batch kernel (27.4 ms against 27.1), 2 waves and 5
/// slices make them 25.7 ms (with `small_kernel`'s unrolling rule).
fn small_plan(fmt: Fmt, n_blocks: usize, nt: usize) -> Option<Plan> {
    let ks = [4, 3, 2].into_iter().find(|&k| n_blocks.is_multiple_of(k) && n_blocks / k <= 12).unwrap_or(n_blocks.min(4));
    let p = Plan { ks, bps: ks, slices: n_blocks.div_ceil(ks) };
    (small_lds(fmt, nt, p.ks, p.bps) * 4 <= LDS_BYTES).then_some(p)
}

/// Start recording a GPU segment (one submission).
fn begin_segment<'a>(gpu: &'a Gpu, cb: vk::CommandBuffer, profile: Option<vk::QueryPool>, span: Option<vk::QueryPool>) -> Result<Rec<'a>> {
    let r = Rec::begin(gpu, cb, profile)?;
    if let Some(qp) = span {
        unsafe {
            gpu.device.cmd_reset_query_pool(cb, qp, 0, 2);
            gpu.device.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, qp, 0);
        }
    }
    Ok(r)
}

/// Submit a segment, wait for it, and account its time.
fn end_segment(
    r: Rec,
    fence: vk::Fence,
    timing: &mut Timing,
    profile: &mut Option<(vk::QueryPool, BTreeMap<&'static str, f64>)>,
) -> Result<()> {
    end_segment_then(r, fence, None, timing, profile)
}

/// `end_segment`, also submitting `then` (a recorded command buffer and its
/// fence) right behind the segment, without waiting for it.
fn end_segment_then(
    r: Rec,
    fence: vk::Fence,
    then: Option<(vk::CommandBuffer, vk::Fence)>,
    timing: &mut Timing,
    profile: &mut Option<(vk::QueryPool, BTreeMap<&'static str, f64>)>,
) -> Result<()> {
    let (gpu, cb) = (r.gpu, r.cb);
    if let Some(qp) = timing.span {
        unsafe { gpu.device.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 1) };
    }
    let names = r.end()?;
    let t_wait = std::time::Instant::now();
    gpu.submit(cb, fence)?;
    if let Some((cb2, fence2)) = then {
        gpu.submit(cb2, fence2)?;
    }
    gpu.wait(fence)?;
    timing.wait += t_wait.elapsed();
    if let Some(qp) = timing.span {
        let ts = gpu.timestamps(qp, 2)?;
        timing.gpu_ms += (ts[1] - ts[0]) as f64 * gpu.ts_period_ns as f64 * 1e-6;
    }
    if let (Some((qp, acc)), Some(names)) = (profile, names) {
        let ts = gpu.timestamps(*qp, names.len() + 1)?;
        debug_assert!(ts.len() <= MAX_TIMESTAMPS as usize);
        for (i, name) in names.iter().enumerate() {
            *acc.entry(name).or_default() += (ts[i + 1] - ts[i]) as f64 * gpu.ts_period_ns as f64 * 1e-6;
        }
    }
    Ok(())
}

/// `n` tokens' gated FFN on the CPU: out = down(act(gate(x)) * up(x)), each
/// token's computed exactly as alone (`cpu::matmat`).
fn cpu_ffn(ffn: &FeedForward, kind: Ffn, n: usize, x: &[f32], out: &mut [f32]) {
    let FeedForward::Gated { gate, up, down } = ffn else { unreachable!("CPU FFN is only placed for gated networks") };
    let mut g = vec![0f32; n * gate.rows];
    let mut u = vec![0f32; n * up.rows];
    // plain slices: the matrices themselves hold raw pointers and are not Sync
    let (gw, uw) = (gate.host_bytes(), up.host_bytes());
    let ((gf, gr, gc), (uf, ur, uc)) = ((gate.fmt, gate.rows, gate.cols), (up.fmt, up.rows, up.cols));
    let mm = |f, w, r, c, x: &[f32], y: &mut [f32]| if n == 1 { crate::cpu::matvec(f, w, r, c, x, y) } else { crate::cpu::matmat(f, w, r, c, n, x, y) };
    rayon::join(|| mm(gf, gw, gr, gc, x, &mut g), || mm(uf, uw, ur, uc, x, &mut u));
    for (a, b) in g.iter_mut().zip(&u) {
        // same formulas as shaders/elt.comp
        *a = if kind == Ffn::GeluGate {
            0.5 * *a * (1.0 + (0.797_884_6 * *a * (1.0 + 0.044715 * *a * *a)).tanh()) * b
        } else {
            *a / (1.0 + (-*a).exp()) * b
        };
    }
    mm(down.fmt, down.host_bytes(), down.rows, down.cols, &g, out);
}

/// Flash attention work split for one layer: (waves per GQA group, position
/// splits). Decode is latency bound, not bandwidth bound: a wave walks its
/// positions in series, so short contexts want many short splits and each
/// query head in its own wave (the group's K/V rows are re-read from L2, not
/// VRAM). The group is split only while the grid is under-filled, which is
/// decode and small batches; prefill already has waves to spare and splitting
/// its groups costs more than it gains.
/// Splits: enough waves to cover the CUs, none shorter than 32 positions. The
/// partials buffers hold MAX_ATTN_SLICES splits of a full batch, so fewer
/// tokens may use more splits (models with few KV heads need them at long
/// context).
fn attn_splits(visible: usize, n_kv: usize, group: usize, n_tok: usize) -> (usize, usize) {
    const WAVES: usize = 128; // measured: 32 and 64 starve long contexts, 256+ is no better
    const MIN_LEN: usize = 32; // measured: 128 and 64 leave short contexts latency bound
    let gs = (1..=group).rev().find(|&g| group % g == 0 && n_kv * g * n_tok <= WAVES).unwrap_or(1);
    let cap = (MAX_ATTN_SLICES * N_BATCH / n_tok).min(64);
    (gs, WAVES.div_ceil(n_kv * gs * n_tok).min(visible.div_ceil(MIN_LEN)).clamp(1, cap))
}

impl Model {
    pub fn load(gguf: Gguf, name: String, opts: &LoadOptions) -> Result<Self> {
        let probe = Arch::from_gguf(&gguf, opts.n_ctx)?;
        let train = probe.n_ctx_train;
        let n_ctx = opts.n_ctx.clamp(64, train.max(64)).next_multiple_of(64);
        // Qwen 4: dense attention is exact only up to where QSA would start
        // selecting, so each sequence stops there; the cache may hold several
        let seq_limit = if probe.family == Family::Qwen4 { n_ctx.min(qwen4::DENSE_LIMIT) } else { n_ctx };
        let hp = Arch::from_gguf(&gguf, n_ctx)?;
        let (e, nh, nkv, hd, ff) = (hp.n_embd, hp.n_head, hp.n_kv, hp.head_dim, hp.n_ff);
        ensure!(!opts.kv_q8 || (hd % 32 == 0 && hd <= 256), "--kv q8 needs a head dimension that is a multiple of 32, at most 256 (this model: {hd})");
        let (qw, kw) = (nh * hd, nkv * hd);
        let (n_experts, used) = match hp.ffn {
            Ffn::Experts { n, used } => (n, used),
            _ => (0, 0),
        };
        // Qwen 4's routed experts run on the CPU (model/qwen4.rs); the GPU kernels take up to 64
        let gpu_experts = if hp.family == Family::Qwen4 { 0 } else { n_experts };
        ensure!(gpu_experts <= 64, "more than 64 experts");

        let n_slots = opts.n_slots.clamp(1, MAX_SLOTS);
        let gpu = Gpu::new()?;
        let mm = |fmt: Fmt| decode_kernel(&gpu, fmt, 0);
        let experts = |name, spv: &[u8], n_bind, extra: &[u32]| -> Result<Vec<Kernel>> {
            if gpu_experts == 0 {
                return Ok(Vec::new());
            }
            [Fmt::Q4K, Fmt::Q6K, Fmt::Q40, Fmt::Q80]
                .iter()
                .map(|&f| gpu.kernel(name, spv, n_bind, &[&[f as u32, used as u32], extra].concat()))
                .collect()
        };
        let moe = experts("moe_matmul", spv!("moe"), 4, &[])?;
        let moe_batch = experts("moe_matmul_batch", spv!("moe_batch"), 5, &[N_BATCH as u32, MOE_GROUP as u32])?;
        let optional = |on: bool, name, spv: &[u8], n, spec: &[u32]| -> Result<Option<Kernel>> {
            Ok(if on { Some(gpu.kernel(name, spv, n, spec)?) } else { None })
        };
        let k = Kernels {
            matmul: [mm(Fmt::Q4K)?, mm(Fmt::Q6K)?, mm(Fmt::Q40)?, mm(Fmt::Q80)?, mm(Fmt::F16)?, mm(Fmt::F32)?],
            matmul_tail: Default::default(),
            matmul_batch: Default::default(),
            moe,
            moe_batch,
            route: if gpu_experts > 0 {
                let ne = n_experts as u32;
                Some([
                    gpu.kernel("moe_route", spv!("route_part"), 3, &[ne])?,
                    gpu.kernel("moe_select", spv!("route"), 3, &[ne, used as u32])?,
                    gpu.kernel("moe_list", spv!("route_list"), 3, &[ne, N_BATCH as u32])?,
                ])
            } else {
                None
            },
            combine: optional(gpu_experts > 0, "moe_combine", spv!("combine"), 3, &[used as u32])?,
            reduce: gpu.kernel("reduce", spv!("reduce"), 2, &[])?,
            norm: gpu.kernel("norm", spv!("norm"), 4, &[])?,
            addnorm: gpu.kernel("add_norm", spv!("addnorm"), 5, &[])?,
            elt: gpu.kernel("elementwise", spv!("elt"), 3, &[])?,
            store: if opts.kv_q8 { gpu.kernel("rope_kv_store", spv!("store_q8"), 5, &[])? } else { gpu.kernel("rope_kv_store", spv!("store"), 5, &[])? },
            flash: (1..=nh / nkv)
                .filter(|gs| (nh / nkv) % gs == 0)
                .map(|gs| {
                    let spv: &[u8] = if opts.kv_q8 { spv!("flash_q8") } else { spv!("flash") };
                    Ok((gs, gpu.kernel("flash_attn", spv, 6, &[(nh / nkv / gs) as u32, hd as u32, gs as u32])?))
                })
                .collect::<Result<_>>()?,
            flash_combine: gpu.kernel("flash_combine", spv!("flash_combine"), 3, &[hd as u32])?,
            glu: if std::env::var_os("VULCAN_GLU").is_none() {
                Vec::new()
            } else {
                [Fmt::Q4K, Fmt::Q6K, Fmt::Q40, Fmt::Q80]
                    .into_iter()
                    .map(|f| Ok([gpu.kernel("matmul_glu", spv!("matmul_glu"), 4, &[f as u32, 0])?, gpu.kernel("matmul_glu", spv!("matmul_glu"), 4, &[f as u32, 1])?]))
                    .collect::<Result<_>>()?
            },
            conv: optional(hp.ssm.is_some(), "conv", spv!("conv"), 4, &[hp.ssm.map_or(4, |m| m.conv_k as u32)])?,
            delta: optional(hp.ssm.is_some(), "delta_rule", spv!("delta"), 10, &[(hp.family == Family::Qwen4) as u32, (hp.family == Family::Qwen4) as u32, DELTA_ROWS])?,
            qsplit: optional(hp.attn_gate, "qsplit", spv!("qsplit"), 3, &[])?,
        };

        let (free, free_window) = gpu.vram_free();
        let mut budget = free.saturating_sub(VRAM_HEADROOM);
        let mut window = free_window.saturating_sub(WINDOW_HEADROOM);
        if let Some(l) = opts.vram_limit_mib {
            budget = budget.min(l << 20);
            window = window.min((l << 20) - budget);
        }
        let staging = gpu.alloc(64 << 20, Mem::Host)?;
        let mut ld = Loader { gpu: &gpu, g: &gguf, staging, vram_left: budget, window_left: window, vram_bytes: 0, host_bytes: 0, cpu_side: false, cpu_bytes: 0, shapes: Vec::new() };

        // Hot buffers first so they always land in VRAM when anything does.
        let nb = N_BATCH;
        let f = |ld: &mut Loader, n: usize| -> Result<Buffer> { ld.place(n.max(4) as u64 * 4) };
        let fused = hp.family == Family::Phi3;
        let up_w = if hp.ffn == Ffn::FusedGate { 2 * ff } else { ff };
        let ff_slots = ff * used.max(1);

        // `part` holds attention slices, or the slices of one concurrent matmul group.
        let part = |rows: usize, cols: usize| {
            WIDTHS
                .into_iter()
                .flat_map(|nt| [Fmt::Q4K, Fmt::Q6K, Fmt::Q40, Fmt::Q80].map(|f| match plan(f, rows, cols, nt).slices {
                    1 => 0,
                    n => n * N_BATCH * rows,
                }))
                .max()
                .unwrap_or(0)
        };
        let q_rows = if hp.attn_gate { 2 * qw } else { qw };
        let ssm = hp.ssm;
        let (cd, vd, nvh) = ssm.map_or((1, 1, 1), |m| (m.conv_dim(), m.value_dim(), m.nv));
        let qkv_part = part(q_rows, e) + 2 * part(kw, e);
        // fused reduce + RoPE store keeps every projection in part, sliced or not
        let qkv_fused = [q_rows, kw, kw].into_iter().map(|r| [1, N_BATCH].into_iter().flat_map(|nt| [Fmt::Q4K, Fmt::Q6K, Fmt::Q40, Fmt::Q80].map(|f| plan(f, r, e, nt).slices)).max().unwrap_or(1) * N_BATCH * r).sum::<usize>();
        let delta_part = if ssm.is_some() { part(cd, e) + part(vd, e) + 2 * part(nvh, e) } else { 0 };
        // Whether a gated FFN may be split between GPU and CPU (see `cpu_ff`).
        // The CPU kernel reads neither Q8_0 (nor Q5_0, loaded as Q8_0) nor partial blocks.
        let splittable = !opts.gpu_only
            && !gguf.tensors.iter().any(|t| matches!(t.ty, GgmlType::Q8_0 | GgmlType::Q5_0))
            && matches!(hp.ffn, Ffn::SiluGate | Ffn::GeluGate)
            && ff.is_multiple_of(repack::BLOCK)
            && e.is_multiple_of(repack::BLOCK)
            && crate::cpu::available();
        let gated_part = |rows: usize| (2 * part(rows, e)).max(part(e, rows));
        let ffn_part = match hp.ffn {
            Ffn::Experts { .. } => 0,
            Ffn::FusedGate => part(up_w, e).max(part(e, ff)),
            // a share of a split FFN may be cut into more slices than the whole,
            // and adds one slice for the other share's sum
            _ if splittable => (repack::BLOCK..=ff).step_by(repack::BLOCK).map(gated_part).max().unwrap_or(0) + N_BATCH * e,
            _ => gated_part(ff),
        };
        // Qwen 4: hyper-connection down/up, router, PLE key/value, shared expert
        let q4_part = if hp.family == Family::Qwen4 {
            let hc = qwen4::hc_count(&gguf)?;
            [part(qwen4::HC_LR + hc, hc * e), part(hc * e, qwen4::HC_LR), part(n_experts + 1, e), part(hc * e, e), part(e, e), gated_part(ff)].into_iter().max().unwrap_or(0)
        } else {
            0
        };
        // the output projection of a decode step's rows (one per stream): the
        // few-token kernel slices it, and with a big vocabulary its partial
        // sums outgrow everything else (Qwen 4 at 8 streams: 2 x 8 x 248k)
        let out_part = (2..=n_slots)
            .flat_map(|n| {
                let nt = WIDTHS.into_iter().find(|&w| w >= n).expect("streams within N_BATCH");
                [Fmt::Q4K, Fmt::Q6K, Fmt::Q40, Fmt::Q80].map(|f| match plan(f, hp.n_vocab, e, n).slices {
                    1 => 0,
                    k => k * nt * hp.n_vocab,
                })
            })
            .max()
            .unwrap_or(0);
        let part_len = [MAX_ATTN_SLICES * N_BATCH * qw, qkv_part, qkv_fused, part(e, qw.max(vd)), ffn_part, delta_part, q4_part, out_part].into_iter().max().unwrap_or(0);

        let rope_floats = hp.ropes.len() * nb * hp.rope_dim;
        let s = Scratch {
            h: f(&mut ld, nb * e)?,
            hn: f(&mut ld, nb * e)?,
            q: f(&mut ld, nb * qw)?,
            k: f(&mut ld, nb * kw)?,
            v: f(&mut ld, nb * kw)?,
            attn_ml: f(&mut ld, MAX_ATTN_SLICES * nb * nh * 2)?,
            ao: f(&mut ld, nb * qw.max(vd))?,
            tmp: f(&mut ld, nb * e)?,
            gate: f(&mut ld, nb * ff_slots)?,
            up: f(&mut ld, nb * up_w * used.max(1))?,
            mid: f(&mut ld, nb * ff_slots)?,
            experts_out: f(&mut ld, nb * used * e)?,
            expert_ids: f(&mut ld, nb * used)?,
            expert_weights: f(&mut ld, nb * used)?,
            expert_logits: f(&mut ld, nb * n_experts)?,
            expert_count: f(&mut ld, n_experts)?,
            expert_list: f(&mut ld, nb * n_experts)?,
            part: f(&mut ld, part_len)?,
            logits: f(&mut ld, n_slots * hp.n_vocab)?,
            embd_in: gpu.alloc((nb * e * 4) as u64, Mem::Host)?,
            rope_in: gpu.alloc((rope_floats * 4) as u64, Mem::Host)?,
            gap: gpu.alloc((nb * 16) as u64, Mem::Host)?,
            seqs: gpu.alloc((nb * 4) as u64, Mem::Host)?,
            rope: f(&mut ld, rope_floats)?,
            readback: gpu.alloc((n_slots * hp.n_vocab) as u64 * 4, Mem::Readback)?,
            cpu_x: gpu.alloc((crate::cpu::MAX_TOKENS * e * 4) as u64, Mem::Readback)?,
            cpu_y: gpu.alloc((crate::cpu::MAX_TOKENS * e * 4) as u64, Mem::Host)?,
            qg: f(&mut ld, nb * if hp.attn_gate { 2 * qw } else { 1 })?,
            agate: f(&mut ld, nb * if hp.attn_gate { qw } else { 1 })?,
            dqkv: f(&mut ld, nb * cd)?,
            dz: f(&mut ld, nb * vd)?,
            dalpha: f(&mut ld, nb * nvh)?,
            dbeta: f(&mut ld, nb * nvh)?,
            hidden_rb: gpu.alloc((nb * e * 4) as u64, Mem::Readback)?,
        };
        let mut marks = vec![("scratch", ld.vram_bytes)];
        // f16: 2 bytes per value; q8: 1 byte plus an f32 scale per 32 values
        let kv_bytes = if opts.kv_q8 { (nkv * n_ctx * (hd + hd / 32 * 4)) as u64 } else { (nkv * n_ctx * hd * 2) as u64 };
        let mut caches = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            caches.push(if hp.is_attn(il) { Some((ld.place(kv_bytes)?, ld.place(kv_bytes)?)) } else { None });
        }

        // The output projection runs once per token on the biggest matrix: keep it in VRAM.
        let out_name = if gguf.tensor("output.weight").is_some() { "output.weight" } else { "token_embd.weight" };
        marks.push(("kv cache", ld.vram_bytes));
        let output = ld.matrix(out_name, e, hp.n_vocab, None)?;
        marks.push(("output", ld.vram_bytes));
        // Qwen 4 has no output norm: the head's hyper-connection mixer starts with its grouped norm
        let out_norm = if hp.family == Family::Qwen4 { ld.norm("output_hc_norm", qwen4::hc_count(&gguf)? * e)? } else { ld.norm("output_norm", e)? };
        let mut layers = Vec::with_capacity(hp.n_layer);
        // What does not fit in VRAM goes to system RAM as a share of every gated
        // FFN: the CPU computes its share of a layer while the GPU computes the
        // rest, so the GPU's FFN time hides under the CPU's (the CPU reads DDR4
        // ~3x faster than the GPU can over PCIe). Attention weights and the KV
        // cache stay on the GPU. Entries are hidden units per layer, in 256s.
        let cpu_ff: Vec<usize> = {
            let gated = splittable;
            let size = |t: &TensorInfo| match (Fmt::from_type(t.ty), t.dims.as_slice()) {
                (Ok(f), &[c, r]) => repack::packed_bytes(f, r as usize, c as usize) as u64,
                _ => t.n_bytes() as u64,
            };
            let (mut attn, mut ffn) = (vec![0u64; hp.n_layer], vec![0u64; hp.n_layer]);
            for t in &gguf.tensors {
                let Some(rest) = t.name.strip_prefix("blk.") else { continue };
                let Some((il, name)) = rest.split_once('.') else { continue };
                let Ok(il) = il.parse::<usize>() else { continue };
                if il >= hp.n_layer {
                    continue;
                }
                if gated && ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"].contains(&name) {
                    ffn[il] += size(t);
                } else {
                    attn[il] += size(t);
                }
            }
            let need: u64 = attn.iter().chain(&ffn).sum();
            let room = (ld.vram_left + ld.window_left).saturating_sub(VRAM_SLACK);
            let units = ff / repack::BLOCK;
            let mut cpu = vec![0usize; hp.n_layer];
            if need > room && gated && units > 1 {
                // the same fraction of each layer, rounded up to whole blocks;
                // a layer keeps at least one block on the GPU
                let total: u64 = ffn.iter().sum();
                let frac = (need - room) as f64 / total as f64;
                let mut over = need - room;
                for il in (0..hp.n_layer).rev() {
                    if over == 0 {
                        break;
                    }
                    let per_unit = ffn[il] / units as u64;
                    let k = ((frac * units as f64).ceil() as usize).min(units - 1).min(over.div_ceil(per_unit) as usize);
                    cpu[il] = k * repack::BLOCK;
                    over = over.saturating_sub(k as u64 * per_unit);
                }
            }
            cpu
        };
        for (il, cache) in caches.into_iter().enumerate() {
            let n = |s: &str| format!("blk.{il}.{s}.weight");
            let blk = |s: &str| format!("blk.{il}.{s}");
            // Split RoPE rotates dimension i with i + rope_dim/2. Reordering the Q
            // and K rows (their dot product is unchanged) turns that into the
            // adjacent pairs the store kernel rotates.
            let (half, rd) = (hp.rope_dim / 2, hp.rope_dim);
            let pairs = move |i: usize| {
                let d = i % hd;
                if d < rd { i - d + d / 2 + d % 2 * half } else { i }
            };
            let perm: Perm = if hp.rope_split { Some(&pairs) } else { None };
            let order = |i: usize| perm.map_or(i, |p| p(i));
            // gated attention interleaves [q | gate] per head: only the q half rotates
            let q_span = if hp.attn_gate { 2 * hd } else { hd };
            let q_pairs = move |i: usize| {
                let d = i % q_span;
                if d < rd { i - d + d / 2 + d % 2 * half } else { i }
            };
            let q_perm: Perm = if hp.rope_split { Some(&q_pairs) } else { None };

            let mixer = if let Some((kc, vc)) = cache {
            let qkv = if fused {
                // one matrix producing Q, K and V: split it into three
                let name = n("attn_qkv");
                let (fmt, data) = ld.quantized(&name, e, qw + 2 * kw)?;
                let rb = data.len() / (qw + 2 * kw);
                let (q, rest) = data.split_at(qw * rb);
                let (k, v) = rest.split_at(kw * rb);
                [
                    ld.pack(&format!("{name}[q]"), fmt, e, q, qw, perm)?,
                    ld.pack(&format!("{name}[k]"), fmt, e, k, kw, perm)?,
                    ld.pack(&format!("{name}[v]"), fmt, e, v, kw, None)?,
                ]
            } else {
                [
                    ld.matrix(&n("attn_q"), e, q_rows, q_perm)?,
                    ld.matrix(&n("attn_k"), e, kw, perm)?,
                    ld.matrix(&n("attn_v"), e, kw, None)?,
                ]
            };
            let bias = if gguf.tensor(&blk("attn_q.bias")).is_some() {
                let b = |s: &str| format!("blk.{il}.{s}.bias");
                Some([
                    ld.floats(&b("attn_q"), qw, Some(&order))?,
                    ld.floats(&b("attn_k"), kw, Some(&order))?,
                    ld.floats(&b("attn_v"), kw, None)?,
                ])
            } else {
                None
            };
            ensure!(gguf.tensor(&blk("attn_output.bias")).is_none(), "attention output bias is not supported");
            let qk_norm = if gguf.tensor(&n("attn_q_norm")).is_some() {
                // the weights follow the same dimension order as the rows they scale
                let one = |i: usize| order(i) % hd;
                Some([ld.floats(&n("attn_q_norm"), hd, Some(&one))?, ld.floats(&n("attn_k_norm"), hd, Some(&one))?])
            } else {
                None
            };
                Mixer::Attn(AttnW { qkv, bias, qk_norm, wo: ld.matrix(&n("attn_output"), qw, e, None)?, kc, vc })
            } else {
                let m = hp.ssm.expect("recurrent layer without SSM geometry");
                let zeros = |ld: &mut Loader, n: usize| ld.put(&vec![0u8; n * 4]);
                // Qwen 4 stores [qkv | z] and [beta | alpha] as one matrix each
                let merged = gguf.tensor(&n("attn_qkv_gate")).is_some();
                let split = |ld: &mut Loader, name: &str, a: usize, b: usize| -> Result<(Matrix, Matrix)> {
                    let (fmt, data) = ld.quantized(name, e, a + b)?;
                    let (x, y) = data.split_at(data.len() / (a + b) * a);
                    Ok((ld.pack(&format!("{name}[0]"), fmt, e, x, a, None)?, ld.pack(&format!("{name}[1]"), fmt, e, y, b, None)?))
                };
                let (qkv, z) = if merged { split(&mut ld, &n("attn_qkv_gate"), m.conv_dim(), m.value_dim())? } else { (ld.matrix(&n("attn_qkv"), e, m.conv_dim(), None)?, ld.matrix(&n("attn_gate"), e, m.value_dim(), None)?) };
                let (beta, alpha) = if merged { split(&mut ld, &n("ssm_beta_alpha"), m.nv, m.nv)? } else { (ld.matrix(&n("ssm_beta"), e, m.nv, None)?, ld.matrix(&n("ssm_alpha"), e, m.nv, None)?) };
                Mixer::Delta(DeltaW {
                    qkv,
                    z,
                    alpha,
                    beta,
                    out: ld.matrix(&n("ssm_out"), m.value_dim(), e, None)?,
                    conv: ld.floats(&n("ssm_conv1d"), m.conv_dim() * m.conv_k, None)?,
                    a: ld.floats(&blk("ssm_a"), m.nv, None)?,
                    dt: ld.floats(&blk("ssm_dt.bias"), m.nv, None)?,
                    norm: ld.floats(&n("ssm_norm"), m.dv, None)?,
                    conv_state: zeros(&mut ld, n_slots * m.conv_dim() * (m.conv_k - 1))?,
                    s_state: zeros(&mut ld, n_slots * m.nv * m.dk * m.dv)?,
                })
            };
            let gemma = hp.family == Family::Gemma3;
            let mut cpu_share = None;
            let ffn = match hp.ffn {
                Ffn::SiluGate | Ffn::GeluGate => {
                    let (f, c) = ld.gated_split(il, e, ff, cpu_ff[il])?;
                    cpu_share = c;
                    f
                }
                Ffn::ReluSquared | Ffn::FusedGate => FeedForward::Plain {
                    up: ld.matrix(&n("ffn_up"), e, up_w, None)?,
                    down: ld.matrix(&n("ffn_down"), ff, e, None)?,
                },
                // Qwen 4: the shared expert; the routed ones are model/qwen4.rs's
                Ffn::Experts { .. } if hp.family == Family::Qwen4 => FeedForward::Gated {
                    gate: ld.matrix(&n("ffn_gate_shexp"), e, ff, None)?,
                    up: ld.matrix(&n("ffn_up_shexp"), e, ff, None)?,
                    down: ld.matrix(&n("ffn_down_shexp"), ff, e, None)?,
                },
                Ffn::Experts { n: ne, .. } => FeedForward::Experts {
                    router: ld.floats(&n("ffn_gate_inp"), e * ne, None)?,
                    gate: ld.experts(&n("ffn_gate_exps"), e, ff, ne)?,
                    up: ld.experts(&n("ffn_up_exps"), e, ff, ne)?,
                    down: ld.experts(&n("ffn_down_exps"), ff, e, ne)?,
                },
            };
            // Qwen 4: the hyper-connection mixers' grouped norms ([hc][e]) stand in for the layer norms
            let (attn_norm, ffn_norm) = if hp.family == Family::Qwen4 {
                let w = qwen4::hc_count(&gguf)? * e;
                (ld.norm(&blk("hc_attn_norm"), w)?, ld.norm(&blk("hc_ffn_norm"), w)?)
            } else {
                (ld.norm(&blk("attn_norm"), e)?, ld.norm(&blk(if hp.family == Family::Qwen35 { "post_attention_norm" } else { "ffn_norm" }), e)?)
            };
            layers.push(Layer {
                attn_norm,
                mixer,
                post_attn: if gemma { Some(ld.norm(&blk("post_attention_norm"), e)?) } else { None },
                ffn_norm,
                ffn,
                post_ffn: if gemma { Some(ld.norm(&blk("post_ffw_norm"), e)?) } else { None },
                cpu: cpu_share,
            });
        }
        let embd = {
            let t = ld.info("token_embd.weight")?;
            (t.ty, gguf.read(&t)?)
        };
        let mut q4 = if hp.family == Family::Qwen4 { Some(Box::new(qwen4::Q4::load(&mut ld, &gguf, &hp, n_slots)?)) } else { None };
        let zeros = {
            let bytes = hp.ssm.map_or(4, |m| (m.nv * m.dk * m.dv).max(m.conv_dim() * (m.conv_k - 1)) * 4);
            let bytes = bytes.max(q4.as_ref().map_or(0, |q| q.state_bytes()));
            ld.put(&vec![0u8; bytes])?
        };
        marks.push(("layers", ld.vram_bytes));
        // last: the expert cache takes whatever VRAM is left
        if let Some(q) = q4.as_mut() {
            q.alloc_cache(&mut ld, &hp)?;
            marks.push(("expert cache", ld.vram_bytes));
        }
        if std::env::var_os("VULCAN_VRAM_REPORT").is_some() {
            let mut prev = 0;
            let parts: Vec<String> = marks.iter().map(|&(k, v)| (k, v - std::mem::replace(&mut prev, v))).map(|(k, v)| format!("{k} {:.1}", v as f64 / 1048576.0)).collect();
            let mib = |b: u64| b as f64 / 1048576.0;
            eprintln!(
                "vram MiB: driver free {:.1} + window {:.1}, budget {:.1} + {:.1}, used {:.1} = {}, unused {:.1} + {:.1}",
                mib(free), mib(free_window), mib(budget), mib(window), mib(ld.vram_bytes), parts.join(" + "), mib(ld.vram_left), mib(ld.window_left)
            );
        }
        let (vram_bytes, host_bytes, cpu_bytes, staging) = (ld.vram_bytes, ld.host_bytes, ld.cpu_bytes, ld.staging);
        {
            let mut cache = k.matmul_batch.borrow_mut();
            for &(fmt, rows, cols) in &ld.shapes {
                for &nt in &WIDTHS[1..] {
                    let p = plan(fmt, rows, cols, nt);
                    let key = mm_key(fmt, nt, cols, p);
                    if let std::collections::hash_map::Entry::Vacant(e) = cache.entry(key) {
                        e.insert(if p.ks > 0 { small_kernel(&gpu, fmt, nt, cols, p.ks, key.4)? } else { batch_kernel(&gpu, fmt, nt, cols)? });
                    }
                }
                if repack::tail(cols) != 0 {
                    k.matmul_tail.borrow_mut().insert((fmt, repack::tail(cols)), decode_kernel(&gpu, fmt, repack::tail(cols))?);
                }
            }
        }
        let cpu_layers = layers.iter().filter(|l| l.cpu.is_some()).count();
        gpu.free(staging);

        let cb = gpu.cmdbuf()?;
        let fence = gpu.fence()?;
        let (cb_par, fence_par) = (gpu.cmdbuf()?, gpu.fence()?);
        Ok(Self {
            gpu,
            hp,
            n_ctx,
            name,
            gguf,
            k,
            layers,
            out_norm,
            output,
            embd,
            s,
            cb,
            fence,
            cb_par,
            fence_par,
            history: Vec::new(),
            kv_q8: opts.kv_q8,
            no_fuse_store: std::env::var_os("VULCAN_NO_FUSE_STORE").is_some(),
            n_slots,
            seq_limit,
            bases: vec![0; n_slots],
            side: vec![Vec::new(); n_slots - 1],
            prefix_cache: PrefixCache::default(),
            zeros,
            vram_bytes,
            host_bytes,
            cpu_bytes,
            cpu_layers,
            profile: None,
            timing: Timing::default(),
            q4,
        })
    }

    pub fn n_past(&self) -> usize {
        self.history.len()
    }

    /// Tokens held by sequence slot `s`.
    pub fn slot_history(&self, s: usize) -> &[u32] {
        if s == 0 { &self.history } else { &self.side[s - 1] }
    }

    fn slot_history_mut(&mut self, s: usize) -> &mut Vec<u32> {
        if s == 0 { &mut self.history } else { &mut self.side[s - 1] }
    }

    /// First cache position of slot `s`.
    pub fn slot_base(&self, s: usize) -> usize {
        self.bases[s]
    }

    /// Tokens slot `s` may hold.
    pub fn slot_room(&self, s: usize) -> usize {
        (self.n_ctx - self.bases[s]).min(self.seq_limit)
    }

    /// The tokens other slots hold in cache positions `lo..hi`: (slot, how
    /// many of its tokens stay).
    fn overlaps(&self, s: usize, lo: usize, hi: usize) -> Vec<(usize, usize)> {
        (0..self.n_slots)
            .filter(|&t| t != s)
            .filter_map(|t| {
                let (b, n) = (self.bases[t], self.slot_history(t).len());
                (n > 0 && b < hi && lo < b + n).then(|| (t, lo.saturating_sub(b)))
            })
            .collect()
    }

    /// Slot `s` wrote cache positions `lo..hi`: other slots holding any of
    /// them lose them.
    fn clobber(&mut self, s: usize, lo: usize, hi: usize) {
        for (t, keep) in self.overlaps(s, lo, hi) {
            self.truncate_slot(t, keep);
        }
    }

    /// Give slot `s` cache positions `base..end` (base a multiple of 64; 0 for
    /// slot 0) for a new sequence. Its own tokens stay if it is already
    /// there; other slots' tokens in that range are dropped, long ones saved
    /// to the prefix cache first. The caller keeps running sequences out of
    /// the range.
    pub fn place_slot(&mut self, s: usize, base: usize, end: usize) -> Result<()> {
        ensure!(base % 64 == 0 && (s > 0 || base == 0) && base < end && end <= self.n_ctx, "bad placement {base}..{end} of slot {s}");
        let save = |m: &Self, t: usize, keep: usize| m.prefix_cache.budget > 0 && m.slot_history(t).len() - keep >= SNAPSHOT_MIN;
        if self.bases[s] != base {
            if save(self, s, 0) {
                self.save_snapshot(s)?;
            }
            self.truncate_slot(s, 0);
            self.bases[s] = base;
        }
        for (t, keep) in self.overlaps(s, base, end) {
            if save(self, t, keep) {
                self.save_snapshot(t)?;
            }
            self.truncate_slot(t, keep);
        }
        Ok(())
    }

    /// Forget cached tokens past `n`; returns how many remain cached. A hybrid
    /// model's recurrent state cannot be rolled back, so it restarts from zero.
    pub fn truncate(&mut self, n: usize) -> usize {
        self.truncate_slot(0, n)
    }

    pub fn truncate_slot(&mut self, s: usize, n: usize) -> usize {
        let ssm = self.hp.ssm.is_some();
        let h = self.slot_history_mut(s);
        if n >= h.len() {
            return h.len();
        }
        if ssm {
            h.clear();
            self.reset_state(s).expect("clearing the recurrent state");
            return 0;
        }
        h.truncate(n);
        n
    }

    /// Point the cache at the longest stored prefix of `tokens`, at most
    /// `limit` tokens long: the live cache, or a saved snapshot when that
    /// reaches further. A long live prefix about to be dropped is saved first.
    /// Returns how many tokens are cached.
    pub fn reuse(&mut self, tokens: &[u32], limit: usize) -> Result<usize> {
        self.reuse_slot(0, tokens, limit)
    }

    /// How many of `tokens` (at most `limit`) slot `s` already holds.
    pub fn live_prefix(&self, s: usize, tokens: &[u32], limit: usize) -> usize {
        let h = self.slot_history(s);
        let live = common(h, tokens).min(limit);
        // the recurrent state holds the whole history or nothing
        if self.hp.ssm.is_some() && live < h.len() { 0 } else { live }
    }

    /// `reuse` for sequence slot `s`; snapshots move between slots.
    pub fn reuse_slot(&mut self, s: usize, tokens: &[u32], limit: usize) -> Result<usize> {
        let limit = limit.min(self.slot_room(s));
        let ssm = self.hp.ssm.is_some();
        let live = self.live_prefix(s, tokens, limit);
        if self.prefix_cache.budget == 0 {
            return Ok(self.truncate_slot(s, live));
        }
        if self.slot_history(s).len() - live >= SNAPSHOT_MIN {
            self.save_snapshot(s)?;
        }
        // a hybrid model's snapshot holds the recurrent state after all of its
        // tokens, so only a whole one can be restored
        let usable = |sn: &Snapshot| if ssm { if sn.tokens.len() <= limit && tokens.starts_with(&sn.tokens) { sn.tokens.len() } else { 0 } } else { common(&sn.tokens, tokens).min(limit) };
        let best = self.prefix_cache.snaps.iter().enumerate().map(|(i, sn)| (i, usable(sn))).max_by_key(|x| x.1);
        if let Some((i, n)) = best.filter(|b| b.1 >= live + RESTORE_GAIN) {
            self.restore_snapshot(s, i, n)?;
            return Ok(n);
        }
        Ok(self.truncate_slot(s, live))
    }

    /// (cache buffer, offset in the cache, length) of each KV range holding
    /// `n` positions from `base` (a multiple of 64, one K tile); the snapshot
    /// stores them back to back.
    fn kv_ranges(&self, base: usize, n: usize) -> Vec<(vk::Buffer, u64, u64)> {
        let (nkv, hd, ctx) = (self.hp.n_kv as u64, self.hp.head_dim as u64, self.n_ctx as u64);
        let b = if self.kv_q8 { 1 } else { 2 }; // bytes per value
        let tile = hd * 64 * b; // K: [head][pos/64][hd/8][64][8 values]
        let k_len = n.div_ceil(64) as u64 * tile;
        let v_len = n as u64 * hd * b; // V: [head][pos][hd values]
        let scales = nkv * ctx * hd; // q8: f32 scales [head][pos][hd/32] after the data
        let srow = hd / 32 * 4;
        let base = base as u64;
        let mut out = Vec::new();
        for l in &self.layers {
            if let Mixer::Attn(a) = &l.mixer {
                for h in 0..nkv {
                    out.push((a.kc.buf, (h * (ctx / 64) + base / 64) * tile, k_len));
                    out.push((a.vc.buf, (h * ctx + base) * hd * b, v_len));
                    if self.kv_q8 {
                        out.push((a.kc.buf, scales + (h * ctx + base) * srow, n as u64 * srow));
                        out.push((a.vc.buf, scales + (h * ctx + base) * srow, n as u64 * srow));
                    }
                }
            }
        }
        out
    }

    /// (state buffer, offset, length) of slot `s`'s recurrent state in each
    /// delta layer: conv tail, then delta-rule state.
    fn state_ranges(&self, s: usize) -> Vec<(vk::Buffer, u64, u64)> {
        let mut out = Vec::new();
        for l in &self.layers {
            if let Mixer::Delta(d) = &l.mixer {
                for b in [&d.conv_state, &d.s_state] {
                    let one = b.size / self.n_slots as u64;
                    out.push((b.buf, s as u64 * one, one));
                }
            }
        }
        if let Some(r) = self.q4.as_ref().and_then(|q| q.state_range(s)) {
            out.push(r);
        }
        out
    }

    /// Everything a snapshot of `n` tokens of slot `s` holds, in its order.
    fn snapshot_ranges(&self, s: usize, n: usize) -> Vec<(vk::Buffer, u64, u64)> {
        let mut r = self.kv_ranges(self.slot_base(s), n);
        r.extend(self.state_ranges(s));
        r
    }

    /// Copy slot `s`'s cache to a new snapshot, evicting the least recently
    /// used ones to stay in budget. Snapshots it extends are dropped (on a
    /// hybrid model they hold the state at another point, so they stay).
    fn save_snapshot(&mut self, s: usize) -> Result<()> {
        let history = self.slot_history(s).to_vec();
        let ranges = self.snapshot_ranges(s, history.len());
        let ssm = self.hp.ssm.is_some();
        let pc = &mut self.prefix_cache;
        pc.tick += 1;
        if let Some(sn) = pc.snaps.iter_mut().find(|sn| if ssm { sn.tokens == history } else { sn.tokens.starts_with(&history) }) {
            sn.tick = pc.tick; // already saved
            return Ok(());
        }
        let size: u64 = ranges.iter().map(|r| r.2).sum();
        if size > pc.budget {
            return Ok(());
        }
        let (stale, keep): (Vec<_>, Vec<_>) = std::mem::take(&mut pc.snaps).into_iter().partition(|sn| !ssm && history.starts_with(&sn.tokens));
        pc.snaps = keep;
        for sn in stale {
            self.gpu.free(sn.buf);
        }
        while !pc.snaps.is_empty() && (pc.bytes() + size > pc.budget || pc.snaps.len() >= MAX_SNAPSHOTS) {
            let i = pc.snaps.iter().enumerate().min_by_key(|(_, sn)| sn.tick).map(|x| x.0).unwrap();
            self.gpu.free(pc.snaps.swap_remove(i).buf);
        }
        let buf = self.gpu.alloc(size, Mem::Host)?;
        let mut regions: Vec<(vk::Buffer, vk::Buffer, Vec<vk::BufferCopy>)> = Vec::new();
        let mut at = 0;
        for (src, off, len) in ranges {
            match regions.last_mut() {
                Some(r) if r.0 == src => {}
                _ => regions.push((src, buf.buf, Vec::new())),
            }
            regions.last_mut().unwrap().2.push(vk::BufferCopy { src_offset: off, dst_offset: at, size: len });
            at += len;
        }
        let mut r = Rec::begin(&self.gpu, self.cb, None)?;
        r.copy_many(&regions);
        r.end()?;
        self.gpu.submit(self.cb, self.fence)?;
        self.gpu.wait(self.fence)?;
        pc.snaps.push(Snapshot { tokens: history, buf, tick: pc.tick });
        pc.saves += 1;
        Ok(())
    }

    /// Load the first `n` tokens of snapshot `i` into slot `s`.
    fn restore_snapshot(&mut self, s: usize, i: usize, n: usize) -> Result<()> {
        let snap_len = self.prefix_cache.snaps[i].tokens.len();
        let src = self.prefix_cache.snaps[i].buf.buf;
        let base = self.slot_base(s);
        let mut regions: Vec<(vk::Buffer, vk::Buffer, Vec<vk::BufferCopy>)> = Vec::new();
        let mut at = 0;
        // a hybrid snapshot is restored whole (n == snap_len), with its state
        let (from, to) = if self.hp.ssm.is_some() { (self.snapshot_ranges(0, snap_len), self.snapshot_ranges(s, n)) } else { (self.kv_ranges(0, snap_len), self.kv_ranges(base, n)) };
        for ((_, _, len), (dst, off, part)) in from.into_iter().zip(to) {
            match regions.last_mut() {
                Some(r) if r.1 == dst => {}
                _ => regions.push((src, dst, Vec::new())),
            }
            regions.last_mut().unwrap().2.push(vk::BufferCopy { src_offset: at, dst_offset: off, size: part });
            at += len;
        }
        let mut r = Rec::begin(&self.gpu, self.cb, None)?;
        r.copy_many(&regions);
        r.end()?;
        self.gpu.submit(self.cb, self.fence)?;
        self.gpu.wait(self.fence)?;
        let pc = &mut self.prefix_cache;
        pc.tick += 1;
        let sn = &mut pc.snaps[i];
        sn.tick = pc.tick;
        let tokens = sn.tokens[..n].to_vec();
        pc.restores += 1;
        pc.restored_tokens += n;
        *self.slot_history_mut(s) = tokens;
        self.clobber(s, base, base + n);
        Ok(())
    }

    /// Zero slot `s`'s conv tail and state in every delta layer.
    fn reset_state(&mut self, s: usize) -> Result<()> {
        let mut r = Rec::begin(&self.gpu, self.cb, None)?;
        if let Some(q) = &self.q4 {
            q.reset(&mut r, &self.zeros, s);
        }
        for l in &self.layers {
            if let Mixer::Delta(d) = &l.mixer {
                for b in [&d.conv_state, &d.s_state] {
                    let one = b.size / self.n_slots as u64;
                    r.copy(self.zeros.all(), b.at(s as u64 * one), one);
                }
            }
        }
        r.end()?;
        self.gpu.submit(self.cb, self.fence)?;
        self.gpu.wait(self.fence)
    }

    /// The first attention layer: what the matrix benchmarks and selftests probe.
    fn probe_layer(&self) -> (&Layer, &AttnW) {
        self.layers
            .iter()
            .find_map(|l| match &l.mixer {
                Mixer::Attn(a) => Some((l, a)),
                Mixer::Delta(_) => None,
            })
            .expect("a model has an attention layer")
    }

    /// Start collecting `timing` (resets it).
    pub fn enable_timing(&mut self) -> Result<()> {
        self.timing = Timing { span: Some(self.gpu.query_pool()?), span_par: Some(self.gpu.query_pool()?), ..Default::default() };
        Ok(())
    }

    pub fn enable_profile(&mut self) -> Result<()> {
        self.profile = Some((self.gpu.query_pool()?, BTreeMap::new()));
        Ok(())
    }

    /// Accumulated GPU milliseconds per kernel since `enable_profile`.
    pub fn profile_ms(&self) -> Option<&BTreeMap<&'static str, f64>> {
        self.profile.as_ref().map(|p| &p.1)
    }

    /// Append `tokens` to the context and return the logits after the last one.
    pub fn eval(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let scale = self.logit_mul();
        let raw = self.eval_raw(tokens)?;
        let t = std::time::Instant::now();
        let out = raw.iter().map(|&l| l * scale).collect();
        self.timing.logits += t.elapsed();
        Ok(out)
    }

    /// Like `eval`, but borrows the GPU readback unscaled (true logits are
    /// these times `logit_mul()`), so the sampler can read it in place
    /// instead of paying an n_vocab alloc + copy per token.
    pub fn eval_raw(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        ensure!(!tokens.is_empty(), "no tokens to evaluate");
        if self.n_past() + tokens.len() > self.seq_limit {
            bail!("context full: {} + {} tokens > {} (raise --ctx)", self.n_past(), tokens.len(), self.seq_limit);
        }
        let n_chunks = tokens.chunks(N_BATCH).len();
        for (i, chunk) in tokens.chunks(N_BATCH).enumerate() {
            self.eval_chunk(chunk, i + 1 == n_chunks, &[], &[])?;
        }
        let ptr = self.s.readback.ptr as *const f32;
        Ok(unsafe { std::slice::from_raw_parts(ptr, self.hp.n_vocab) })
    }

    /// Multiplier from the readback to logits (1 / the GGUF logit_scale).
    pub fn logit_mul(&self) -> f32 {
        1.0 / self.hp.logit_scale
    }

    /// Evaluate `prompt` past its first `cached` tokens in slot `s` and return
    /// the logits after it. A hybrid model's recurrent state cannot be rolled
    /// back, so at the last chunk boundary before the last token it saves a
    /// snapshot, where the same prompt (or a longer one) can start from next
    /// time. The chunks are the same as without it, so it costs only the copy.
    pub fn eval_prompt(&mut self, s: usize, prompt: &[u32], cached: usize) -> Result<Vec<f32>> {
        let n = prompt.len();
        let at = cached + (n.saturating_sub(cached + 1)) / N_BATCH * N_BATCH;
        if self.hp.ssm.is_some() && self.prefix_cache.budget > 0 && at >= cached + HYBRID_SNAPSHOT_MIN {
            self.eval_slot(s, &prompt[cached..at])?;
            self.save_snapshot(s)?;
            return self.eval_slot(s, &prompt[at..]);
        }
        self.eval_slot(s, &prompt[cached..])
    }

    /// `eval` for sequence slot `s`: a stream's prompt, on its own.
    pub fn eval_slot(&mut self, s: usize, tokens: &[u32]) -> Result<Vec<f32>> {
        if s == 0 {
            return self.eval(tokens);
        }
        ensure!(!tokens.is_empty(), "no tokens to evaluate");
        let past = self.side[s - 1].len();
        if past + tokens.len() > self.slot_room(s) {
            bail!("slot full: {past} + {} tokens > {}", tokens.len(), self.slot_room(s));
        }
        let base = self.slot_base(s);
        let n_chunks = tokens.chunks(N_BATCH).len();
        for (i, chunk) in tokens.chunks(N_BATCH).enumerate() {
            let p = self.side[s - 1].len();
            // every logical position maps past the cache below the slot
            let gaps = vec![[0, base as u32, u32::MAX, 0]; chunk.len()];
            self.eval_core(chunk, base + p, &gaps, &[s as u32], chunk.len(), p + chunk.len(), (i + 1 == n_chunks) as usize, &[])?;
            self.side[s - 1].extend_from_slice(chunk);
            self.clobber(s, base + p, base + p + chunk.len());
        }
        let (raw, scale) = self.step_logits(1);
        Ok(raw.iter().map(|&l| l * scale).collect())
    }

    /// One decode step for several streams: each (slot, token) appends the
    /// token to its slot, and all of them are evaluated as one batch, so they
    /// share every weight read. `step_logits` then has one row per item.
    pub fn eval_step(&mut self, items: &[(usize, u32)]) -> Result<()> {
        let n = items.len();
        ensure!((1..=self.n_slots).contains(&n), "{n} streams for {} slots", self.n_slots);
        let (mut gaps, mut seqs, mut visible) = (Vec::with_capacity(n), Vec::with_capacity(n), 0);
        for (t, &(s, _)) in items.iter().enumerate() {
            ensure!(s < self.n_slots && !items[..t].iter().any(|x| x.0 == s), "bad or repeated slot {s}");
            let p = self.slot_history(s).len();
            ensure!(p < self.slot_room(s), "slot {s} is full");
            let base = self.slot_base(s);
            // Logical positions 0..=p sit at cache base..=base+p. With pos0 = 0
            // the second gap only sets the causal count, pos0 + t + 1 - base -
            // len2 = p + 1 (wrapping arithmetic); it starts past every position.
            gaps.push([0, base as u32, u32::MAX, (t as u32).wrapping_sub((base + p) as u32)]);
            seqs.push(s as u32);
            visible = visible.max(p + 1);
        }
        let tokens: Vec<u32> = items.iter().map(|x| x.1).collect();
        self.eval_core(&tokens, 0, &gaps, &seqs, 1, visible, n, &[])?;
        for &(s, tok) in items {
            let at = self.slot_base(s) + self.slot_history(s).len();
            self.slot_history_mut(s).push(tok);
            self.clobber(s, at, at + 1);
        }
        Ok(())
    }

    /// The first `n` rows of logits from the last evaluation, as computed (one
    /// per `eval_step` item), and the factor that scales them.
    pub fn step_logits(&self, n: usize) -> (&[f32], f32) {
        assert!(n <= self.n_slots);
        let raw = unsafe { std::slice::from_raw_parts(self.s.readback.ptr as *const f32, n * self.hp.n_vocab) };
        (raw, 1.0 / self.hp.logit_scale)
    }

    /// Append `tokens` to the context and return the output-normed hidden state
    /// (n_embd floats) of each position in `rows`, without projecting to logits.
    pub fn eval_hidden(&mut self, tokens: &[u32], rows: &[usize]) -> Result<Vec<Vec<f32>>> {
        ensure!(!tokens.is_empty(), "no tokens to evaluate");
        ensure!(rows.iter().all(|&r| r < tokens.len()), "hidden-state row out of range");
        if self.n_past() + tokens.len() > self.n_ctx {
            bail!("context full: {} + {} tokens > {} (raise --ctx)", self.n_past(), tokens.len(), self.n_ctx);
        }
        let e = self.hp.n_embd;
        let mut out = vec![Vec::new(); rows.len()];
        let mut base = 0;
        for chunk in tokens.chunks(N_BATCH) {
            let here: Vec<(usize, usize)> = rows.iter().enumerate().filter(|(_, r)| **r >= base && **r < base + chunk.len()).map(|(i, r)| (i, r - base)).collect();
            let local: Vec<usize> = here.iter().map(|x| x.1).collect();
            self.eval_chunk(chunk, false, &local, &[])?;
            for (k, (i, _)) in here.iter().enumerate() {
                out[*i] = unsafe { std::slice::from_raw_parts((self.s.hidden_rb.ptr as *const f32).add(k * e), e) }.to_vec();
            }
            base += chunk.len();
        }
        Ok(out)
    }

    /// Evaluate a tree of continuations of the cached context in one pass and
    /// return the output-normed hidden state after the last token of each
    /// branch. Each group is a stem followed by branches; every branch is
    /// computed as if only the context, its stem and itself were in the cache.
    /// Stems and branches are packed one after another in the KV cache, and
    /// attention skips (with up to two gaps per token) the ones a token must
    /// not see, so all their tokens share weight reads and the stems are
    /// evaluated once. Afterwards the cache holds the context plus the first
    /// group's stem and first branch.
    pub fn eval_tree(&mut self, groups: &[(&[u32], Vec<&[u32]>)]) -> Result<Vec<Vec<f32>>> {
        ensure!(self.hp.ssm.is_none(), "a recurrent model cannot evaluate branches side by side");
        ensure!(groups.iter().all(|g| !g.1.is_empty() && g.1.iter().all(|b| !b.is_empty())), "empty branch");
        let base = self.n_past();
        let total: usize = groups.iter().map(|(s, bs)| s.len() + bs.iter().map(|b| b.len()).sum::<usize>()).sum();
        if base + total > self.n_ctx {
            bail!("context full: {base} + {total} branch tokens > {} (raise --ctx)", self.n_ctx);
        }
        let b0 = base as u32;
        let mut tokens: Vec<u32> = Vec::with_capacity(total);
        let mut gaps = Vec::with_capacity(total);
        let mut rows = Vec::new();
        for (stem, branches) in groups {
            // a stem skips the groups before it
            let stem_at = tokens.len() as u32;
            gaps.extend(std::iter::repeat_n([b0, stem_at, 0, 0], stem.len()));
            tokens.extend_from_slice(stem);
            let stem_end = tokens.len() as u32;
            for b in branches {
                // a branch also skips the earlier branches of its group
                let skip = tokens.len() as u32 - stem_end;
                gaps.extend(std::iter::repeat_n([b0, stem_at, b0 + stem_end, skip], b.len()));
                tokens.extend_from_slice(b);
                rows.push(tokens.len() - 1);
            }
        }
        let e = self.hp.n_embd;
        let mut out = vec![Vec::new(); rows.len()];
        for (c, (chunk, g)) in tokens.chunks(N_BATCH).zip(gaps.chunks(N_BATCH)).enumerate() {
            let at = c * N_BATCH;
            let here: Vec<(usize, usize)> = rows.iter().enumerate().filter(|(_, r)| (at..at + chunk.len()).contains(*r)).map(|(i, r)| (i, r - at)).collect();
            let local: Vec<usize> = here.iter().map(|x| x.1).collect();
            self.eval_chunk(chunk, false, &local, g)?;
            for (k, (i, _)) in here.iter().enumerate() {
                out[*i] = unsafe { std::slice::from_raw_parts((self.s.hidden_rb.ptr as *const f32).add(k * e), e) }.to_vec();
            }
        }
        // only the first group's stem and first branch follow the context contiguously
        self.history.truncate(base + groups[0].0.len() + groups[0].1[0].len());
        Ok(out)
    }

    /// Rows `ids` of the output projection, dequantized, with the logit scale
    /// folded in: `logit[id] = row · hidden` for a hidden state from
    /// `eval_hidden` or `eval_branches`.
    pub fn output_rows(&self, ids: &[u32]) -> Result<Vec<Vec<f32>>> {
        let t = self.gguf.tensor("output.weight").or_else(|| self.gguf.tensor("token_embd.weight")).context("no output projection")?;
        let data = self.gguf.data(t);
        let row_bytes = data.len() / self.hp.n_vocab;
        let scale = 1.0 / self.hp.logit_scale;
        ids.iter()
            .map(|&id| {
                let id = id as usize;
                ensure!(id < self.hp.n_vocab, "token id {id} out of range");
                let mut row = vec![0.0f32; self.hp.n_embd];
                repack::dequantize_row(t.ty, &data[id * row_bytes..(id + 1) * row_bytes], &mut row)?;
                row.iter_mut().for_each(|v| *v *= scale);
                Ok(row)
            })
            .collect()
    }

    /// Logits of an output-normed hidden state from `eval_hidden`, through the
    /// same single-token output matmul that `eval` uses. The context is unchanged.
    pub fn project(&mut self, hidden: &[f32]) -> Result<Vec<f32>> {
        let e = self.hp.n_embd;
        ensure!(hidden.len() == e, "hidden state has {} values, the model {e}", hidden.len());
        unsafe { std::ptr::copy_nonoverlapping(hidden.as_ptr(), self.s.embd_in.ptr as *mut f32, e) };
        let s = &self.s;
        let prof_qp = self.profile.as_ref().map(|p| p.0);
        let mut r = begin_segment(&self.gpu, self.cb, prof_qp, self.timing.span)?;
        r.copy(s.embd_in.all(), s.hn.all(), (e * 4) as u64);
        self.matmuls(&mut r, &[(&self.output, s.hn.all(), &s.logits)], 1);
        r.copy(s.logits.all(), s.readback.all(), (self.hp.n_vocab * 4) as u64);
        end_segment(r, self.fence, &mut self.timing, &mut self.profile)?;
        let scale = 1.0 / self.hp.logit_scale;
        let ptr = self.s.readback.ptr as *const f32;
        Ok(unsafe { std::slice::from_raw_parts(ptr, self.hp.n_vocab) }.iter().map(|&l| l * scale).collect())
    }

    /// `gaps`: per token two (start, length) ranges of cache positions that
    /// attention skips, the second's start counted after the first; empty for
    /// none. `seqs`: the recurrent-state slot of each sequence.
    fn write_inputs(&self, tokens: &[u32], pos0: usize, gaps: &[[u32; 4]], seqs: &[u32]) -> Result<()> {
        let e = self.hp.n_embd;
        let (ty, data) = (self.embd.0, &self.embd.1);
        let row_bytes = data.len() / self.hp.n_vocab;
        let embd = unsafe { std::slice::from_raw_parts_mut(self.s.embd_in.ptr as *mut f32, N_BATCH * e) };
        // Decode into a local first: mapped memory is write-combined.
        let mut row = vec![0.0f32; e];
        for (i, &tok) in tokens.iter().enumerate() {
            let tok = tok as usize;
            ensure!(tok < self.hp.n_vocab, "token id {tok} out of range");
            repack::dequantize_row(ty, &data[tok * row_bytes..(tok + 1) * row_bytes], &mut row)?;
            row.iter_mut().for_each(|v| *v *= self.hp.embd_scale);
            embd[i * e..(i + 1) * e].copy_from_slice(&row);
        }
        let gap = unsafe { std::slice::from_raw_parts_mut(self.s.gap.ptr as *mut [u32; 4], N_BATCH) };
        for (i, g) in gap.iter_mut().enumerate() {
            *g = gaps.get(i).copied().unwrap_or([0; 4]);
        }
        unsafe { std::ptr::copy_nonoverlapping(seqs.as_ptr(), self.s.seqs.ptr as *mut u32, seqs.len().min(N_BATCH)) };
        let half = self.hp.rope_dim / 2;
        let table = N_BATCH * half * 2;
        let out = unsafe { std::slice::from_raw_parts_mut(self.s.rope_in.ptr as *mut f32, self.hp.ropes.len() * table) };
        for (r, rope) in self.hp.ropes.iter().enumerate() {
            for i in 0..tokens.len() {
                // a branch token's position counts only the prefix and its own
                // branch; a slot's, its own sequence (wrapping, see eval_step)
                let skip = gaps.get(i).map_or(0, |g| g[1].wrapping_add(g[3]));
                let pos = ((pos0 + i) as u32).wrapping_sub(skip) as f64;
                for (p, &f) in rope.freq.iter().enumerate() {
                    let (sin, cos) = (pos * f as f64).sin_cos();
                    out[r * table + (i * half + p) * 2] = cos as f32 * rope.scale;
                    out[r * table + (i * half + p) * 2 + 1] = sin as f32 * rope.scale;
                }
            }
        }
        Ok(())
    }

    /// Independent matrix products: they may run concurrently, each sliced
    /// one keeping its partial sums in its own stretch of `part`.
    fn matmuls(&self, r: &mut Rec, jobs: &[(&Matrix, BufRange, &Buffer)], n_tok: usize) {
        let width = WIDTHS.iter().position(|&w| w >= n_tok).expect("chunk larger than N_BATCH");
        let nt = WIDTHS[width];
        let mut sliced = Vec::new();
        let mut off = 0u64;
        for &(m, x, y) in jobs {
            let p = plan(m.fmt, m.rows, m.cols, n_tok);
            let dst = if p.slices == 1 {
                y.all()
            } else {
                let part = self.s.part.at(off);
                sliced.push((part, y, m.rows, p.slices));
                off += (p.slices * nt * m.rows * 4) as u64;
                part
            };
            self.mm_dispatch(r, m, x, dst, n_tok, p);
        }
        r.barrier();
        if !sliced.is_empty() {
            for (part, y, rows, n_slices) in sliced {
                self.reduce(r, part, y, rows, n_slices, n_tok);
            }
            r.barrier();
        }
    }

    /// One matmul dispatch over `p.slices` column slices of `p.bps` blocks each;
    /// slice k writes its partial sums at dst[(k * n_tok + t) * rows + row].
    fn mm_dispatch(&self, r: &mut Rec, m: &Matrix, x: BufRange, dst: BufRange, n_tok: usize, p: Plan) {
        let width = WIDTHS.iter().position(|&w| w >= n_tok).expect("chunk larger than N_BATCH");
        // x must cover all NT vectors the shader reads, even unused ones.
        debug_assert!(x.len >= (WIDTHS[width] * m.cols * 4) as u64);
        let mut cache = self.k.matmul_batch.borrow_mut();
        let mut tails = None;
        let nt = WIDTHS[width];
        let k: &Kernel = if width == 0 {
            match repack::tail(m.cols) {
                0 => &self.k.matmul[m.fmt as usize],
                t => tails
                    .insert(self.k.matmul_tail.borrow_mut())
                    .entry((m.fmt, t))
                    .or_insert_with(|| decode_kernel(&self.gpu, m.fmt, t).expect("matmul pipeline")),
            }
        } else {
            let key = mm_key(m.fmt, nt, m.cols, p);
            cache.entry(key).or_insert_with(|| {
                if p.ks > 0 {
                    small_kernel(&self.gpu, m.fmt, nt, m.cols, p.ks, key.4).expect("matmul_small pipeline")
                } else {
                    batch_kernel(&self.gpu, m.fmt, nt, m.cols).expect("matmul_batch pipeline")
                }
            })
        };
        r.dispatch(
            k,
            &[m.buf.all(), x, dst],
            &[(m.cols / repack::BLOCK) as u32, p.bps as u32, (m.cols / 4) as u32, m.rows as u32, n_tok as u32],
            [m.rows.div_ceil(repack::TILE) as u32, p.slices as u32, 1],
        );
    }

    fn reduce(&self, r: &mut Rec, part: BufRange, y: &Buffer, rows: usize, n_slices: usize, n_tok: usize) {
        r.dispatch(
            &self.k.reduce,
            &[part, y.all()],
            &[rows as u32, n_slices as u32, n_tok as u32],
            [rows.div_ceil(64) as u32, n_tok as u32, 1],
        );
    }

    /// One matmul whose partial sums are left unreduced for `add_norm`.
    /// Returns (partials, slice count); ends with a barrier.
    fn matmul_partial(&self, r: &mut Rec, m: &Matrix, x: BufRange, n_tok: usize) -> (BufRange, usize) {
        let dst = if plan(m.fmt, m.rows, m.cols, n_tok).slices == 1 { self.s.tmp.all() } else { self.s.part.all() };
        (dst, self.matmul_into(r, m, x, n_tok, dst))
    }

    /// One matmul whose partial sums go to `dst`, one slice after another.
    /// Returns the slice count; ends with a barrier.
    fn matmul_into(&self, r: &mut Rec, m: &Matrix, x: BufRange, n_tok: usize, dst: BufRange) -> usize {
        let p = plan(m.fmt, m.rows, m.cols, n_tok);
        debug_assert!(dst.len >= (p.slices * n_tok * m.rows * 4) as u64);
        self.mm_dispatch(r, m, x, dst, n_tok, p);
        r.barrier();
        p.slices
    }

    /// h += residual_scale * sum(part slices); hn = norm(h). Ends with a barrier.
    fn add_norm(&self, r: &mut Rec, part: (BufRange, usize), norm: &Norm, n: usize) {
        let e = self.hp.n_embd;
        r.dispatch(
            &self.k.addnorm,
            &[part.0, self.s.h.all(), norm.w.all(), norm.bias.as_ref().unwrap_or(&norm.w).all(), self.s.hn.all()],
            &[
                (e / 4) as u32,
                part.1 as u32,
                n as u32,
                self.hp.norm_eps.to_bits(),
                self.hp.layer_norm as u32,
                self.hp.residual_scale.to_bits(),
            ],
            [1, n as u32, 1],
        );
        r.barrier();
    }

    /// Normalise `n_vec` vectors of `len`, starting at vector `src` of `x`.
    #[allow(clippy::too_many_arguments)]
    fn norm(&self, r: &mut Rec, x: &Buffer, w: &Buffer, bias: Option<&Buffer>, y: &Buffer, len: usize, src: usize, n_vec: usize) {
        r.dispatch(
            &self.k.norm,
            &[x.all(), w.all(), y.all(), bias.unwrap_or(w).all()],
            &[(len / 4) as u32, src as u32, self.hp.norm_eps.to_bits(), self.hp.layer_norm as u32],
            [1, n_vec as u32, 1],
        );
    }

    /// One mode of shaders/elt.comp over `floats` outputs. `push` is
    /// (m4, scale). The caller places the barrier.
    #[allow(clippy::too_many_arguments)]
    fn elt(&self, r: &mut Rec, mode: u32, a: &Buffer, b: &Buffer, o: &Buffer, floats: usize, push: (usize, f32)) {
        let n4 = floats / 4;
        r.dispatch(
            &self.k.elt,
            &[a.all(), b.all(), o.all()],
            &[mode, n4 as u32, push.0 as u32, push.1.to_bits()],
            [n4.div_ceil(64) as u32, 1, 1],
        );
    }

    /// `x` -> `y` through each entry's expert. A single token runs one wave set
    /// per chosen expert; a batch reads each expert's weights once for all the
    /// tokens that picked it.
    fn expert_matmul(&self, r: &mut Rec, m: &Experts, x: &Buffer, y: &Buffer, per_slot: bool, n_tok: usize) {
        let Ffn::Experts { n: n_experts, used } = self.hp.ffn else { unreachable!("expert weights on a dense model") };
        let slot4 = m.cols / 4;
        let (x_tok, x_slot) = if per_slot { (slot4 * used, slot4) } else { (slot4, 0) };
        let pc = [(m.cols / repack::BLOCK) as u32, m.stride as u32, x_tok as u32, x_slot as u32, m.rows as u32];
        let tiles = m.rows.div_ceil(repack::TILE) as u32;
        let (ids, s) = (&self.s.expert_ids, &self.s);
        if n_tok == 1 {
            let bufs = [m.buf.all(), x.all(), y.all(), ids.all()];
            r.dispatch(&self.k.moe[m.fmt as usize], &bufs, &pc, [tiles, used as u32, 1]);
        } else {
            let bufs = [m.buf.all(), x.all(), y.all(), s.expert_count.all(), s.expert_list.all()];
            r.dispatch(&self.k.moe_batch[m.fmt as usize], &bufs, &pc, [tiles, n_experts as u32, n_tok.div_ceil(MOE_GROUP) as u32]);
        }
    }

    /// A gated FFN (or one share of it) on `s.hn`, its down projection's
    /// partial sums left in `dst`. Returns their slice count.
    fn gated_into(&self, r: &mut Rec, ffn: &FeedForward, n: usize, dst: BufRange) -> usize {
        let FeedForward::Gated { gate, up, down } = ffn else { unreachable!("not a gated FFN") };
        let s = &self.s;
        let hn = s.hn.all();
        let gelu = self.hp.ffn == Ffn::GeluGate;
        // one token, both matrices unsliced and alike: gate, up and the
        // activation in one dispatch, no round trip through s.gate / s.up
        // (matmul_glu.comp has no partial-block path)
        if n == 1
            && !self.k.glu.is_empty()
            && gate.fmt == up.fmt
            && gate.rows == up.rows
            && gate.cols == up.cols
            && plan(gate.fmt, gate.rows, gate.cols, 1).slices == 1
            && repack::tail(gate.cols) == 0
        {
            r.dispatch(
                &self.k.glu[gate.fmt as usize][gelu as usize],
                &[gate.buf.all(), up.buf.all(), hn, s.mid.all()],
                &[(gate.cols / repack::BLOCK) as u32, gate.rows as u32],
                [gate.rows.div_ceil(repack::TILE) as u32, 1, 1],
            );
            r.barrier();
            return self.matmul_into(r, down, s.mid.all(), n, dst);
        }
        self.matmuls(r, &[(gate, hn, &s.gate), (up, hn, &s.up)], n);
        let mode = if gelu { 3 } else { 1 };
        self.elt(r, mode, &s.gate, &s.up, &s.mid, n * gate.rows, (0, 0.0));
        r.barrier();
        self.matmul_into(r, down, s.mid.all(), n, dst)
    }

    /// Feed-forward network on `s.hn`. Returns the output as unreduced
    /// partial sums (see `matmul_partial`).
    fn feed_forward(&self, r: &mut Rec, ffn: &FeedForward, n: usize) -> (BufRange, usize) {
        let s = &self.s;
        let (e, ff) = (self.hp.n_embd, self.hp.n_ff);
        let none = (0, 0.0);
        let hn = s.hn.all();
        match ffn {
            FeedForward::Gated { down, .. } => {
                let dst = if plan(down.fmt, down.rows, down.cols, n).slices == 1 { s.tmp.all() } else { s.part.all() };
                (dst, self.gated_into(r, ffn, n, dst))
            }
            FeedForward::Plain { up, down } => {
                self.matmuls(r, &[(up, hn, &s.up)], n);
                if self.hp.ffn == Ffn::FusedGate {
                    self.elt(r, 5, &s.up, &s.up, &s.mid, n * ff, (ff / 4, 0.0));
                } else {
                    self.elt(r, 4, &s.up, &s.up, &s.mid, n * ff, none);
                }
                r.barrier();
                self.matmul_partial(r, down, s.mid.all(), n)
            }
            FeedForward::Experts { router, gate, up, down } => {
                let Ffn::Experts { used, n: ne } = self.hp.ffn else { unreachable!("expert weights on a dense model") };
                let [part, select, list] = self.k.route.as_ref().expect("router kernels");
                let len = 16; // vec4s of activations per wave
                let chunks = (e / 4).div_ceil(len);
                r.dispatch(part, &[router.all(), hn, s.part.all()], &[(e / 4) as u32, len as u32, n as u32], [chunks as u32, n as u32, 1]);
                r.barrier();
                self.reduce(r, s.part.all(), &s.expert_logits, ne, chunks, n);
                r.barrier();
                r.dispatch(select, &[s.expert_logits.all(), s.expert_ids.all(), s.expert_weights.all()], &[0], [1, n as u32, 1]);
                r.barrier();
                if n > 1 {
                    r.dispatch(list, &[s.expert_ids.all(), s.expert_count.all(), s.expert_list.all()], &[(n * used) as u32], [1, 1, 1]);
                    r.barrier();
                }
                self.expert_matmul(r, gate, &s.hn, &s.gate, false, n);
                self.expert_matmul(r, up, &s.hn, &s.up, false, n);
                r.barrier();
                self.elt(r, 1, &s.gate, &s.up, &s.mid, n * used * ff, none);
                r.barrier();
                self.expert_matmul(r, down, &s.mid, &s.experts_out, true, n);
                r.barrier();
                r.dispatch(
                    self.k.combine.as_ref().expect("combine kernel"),
                    &[s.experts_out.all(), s.expert_weights.all(), s.tmp.all()],
                    &[e as u32, used as u32],
                    [e.div_ceil(64) as u32, n as u32, 1],
                );
                r.barrier();
                (s.tmp.all(), 1)
            }
        }
    }

    /// `rows`: chunk positions whose output-normed hidden state is copied to `hidden_rb`.
    fn eval_chunk(&mut self, tokens: &[u32], want_logits: bool, rows: &[usize], gaps: &[[u32; 4]]) -> Result<()> {
        let pos0 = self.n_past();
        let n = tokens.len();
        self.eval_core(tokens, pos0, gaps, &[0], n, pos0 + n, want_logits as usize, rows)?;
        self.history.extend_from_slice(tokens);
        self.clobber(0, pos0, pos0 + n);
        Ok(())
    }

    /// Record layer `il`'s token mixer (attention or delta rule) on `s.hn`;
    /// its output is in `s.ao`. Returns the output projection still to apply.
    #[allow(clippy::too_many_arguments)]
    fn record_mixer<'a>(&self, r: &mut Rec, l: &'a Layer, il: usize, n: usize, pos0: usize, visible: usize, n_seq: u32, tps: usize) -> &'a Matrix {
        let hp = &self.hp;
        let s = &self.s;
        let (nh, nkv, hd) = (hp.n_head, hp.n_kv, hp.head_dim);
        let (qw, kw) = (nh * hd, nkv * hd);
        let cap = self.n_ctx as u32;
        let (table, window) = hp.layer(il);
        let window_u = window.map_or(u32::MAX, |w| w as u32);
        let visible = window.map_or(visible, |w| visible.min(w + n));
        let (fa_gs, att_slices) = attn_splits(visible, nkv, nh / nkv, n);
        let flash_k = &self.k.flash.iter().find(|(g, _)| *g == fa_gs).expect("flash kernel").1;
        let hn = s.hn.all();
        match &l.mixer {
            Mixer::Attn(aw) => {
            let [q, k, v] = &aw.qkv;
            let rope = s.rope.at((table * N_BATCH * hp.rope_dim * 4) as u64);
            // Decode only: prefill slices Q/K/V many ways, and summing them
            // per head here measured ~1% slower than the parallel reduce.
            if n == 1 && !hp.attn_gate && aw.qk_norm.is_none() && !self.no_fuse_store {
                // Q, K, V partials stay in part; the store kernel sums the
                // slices, adds the bias, rotates and writes the cache.
                let nt = WIDTHS[WIDTHS.iter().position(|&w| w >= n).expect("chunk larger than N_BATCH")];
                let mut off = 0usize;
                let mut jobs = Vec::new();
                for (m, mode, dst, heads) in [(q, 0u32, &s.q, nh), (k, 1, &aw.kc, nkv), (v, 2, &aw.vc, nkv)] {
                    let p = plan(m.fmt, m.rows, m.cols, n);
                    let ns = p.slices;
                    self.mm_dispatch(r, m, hn, s.part.at((off * 4) as u64), n, p);
                    jobs.push((mode, dst, heads, ns, off));
                    off += ns * nt * m.rows;
                }
                r.barrier();
                for (i, (mode, dst, heads, ns, off)) in jobs.into_iter().enumerate() {
                    let bias = aw.bias.as_ref().map(|b| &b[i]);
                    r.dispatch(
                        &self.k.store,
                        &[s.part.all(), rope, dst.all(), bias.unwrap_or(&s.q).all(), s.gap.all()],
                        &[mode, heads as u32, hd as u32, pos0 as u32, cap, (hp.rope_dim / 2) as u32, ns as u32, off as u32, n as u32, bias.is_some() as u32],
                        [heads as u32, n as u32, 1],
                    );
                }
            } else {
                let q_out = if hp.attn_gate { &s.qg } else { &s.q };
                self.matmuls(r, &[(q, hn, q_out), (k, hn, &s.k), (v, hn, &s.v)], n);
                if hp.attn_gate {
                    let total = n * nh * hd;
                    r.dispatch(
                        self.k.qsplit.as_ref().expect("qsplit kernel"),
                        &[s.qg.all(), s.q.all(), s.agate.all()],
                        &[total as u32, hd as u32],
                        [total.div_ceil(64) as u32, 1, 1],
                    );
                    r.barrier();
                }
                if let Some(bias) = &aw.bias {
                    for (y, b, w) in [(&s.q, &bias[0], qw), (&s.k, &bias[1], kw), (&s.v, &bias[2], kw)] {
                        self.elt(r, 2, y, b, y, n * w, (w / 4, 0.0));
                    }
                    r.barrier();
                }
                if let Some([wq, wk]) = &aw.qk_norm {
                    self.norm(r, &s.q, wq, None, &s.q, hd, 0, n * nh);
                    self.norm(r, &s.k, wk, None, &s.k, hd, 0, n * nkv);
                    r.barrier();
                }
                for (mode, src, dst, heads) in [(0u32, &s.q, &s.q, nh), (1, &s.k, &aw.kc, nkv), (2, &s.v, &aw.vc, nkv)] {
                    r.dispatch(
                        &self.k.store,
                        &[src.all(), rope, dst.all(), src.all(), s.gap.all()],
                        &[mode, heads as u32, hd as u32, pos0 as u32, cap, (hp.rope_dim / 2) as u32, 1, 0, n as u32, 0],
                        [heads as u32, n as u32, 1],
                    );
                }
            }
            r.barrier();
            let dst = if att_slices == 1 { &s.ao } else { &s.part };
            r.dispatch(
                flash_k,
                &[s.q.all(), aw.kc.all(), aw.vc.all(), dst.all(), s.attn_ml.all(), s.gap.all()],
                &[nh as u32, pos0 as u32, cap, att_slices as u32, n as u32, window_u, hp.attn_scale.to_bits()],
                [att_slices as u32, (nkv * fa_gs) as u32, n as u32],
            );
            r.barrier();
            if att_slices > 1 {
                r.dispatch(
                    &self.k.flash_combine,
                    &[s.part.all(), s.attn_ml.all(), s.ao.all()],
                    &[nh as u32, att_slices as u32, n as u32],
                    [nh as u32, n as u32, 1],
                );
                r.barrier();
            }
            if hp.attn_gate {
                self.elt(r, 6, &s.ao, &s.agate, &s.ao, n * qw, (0, 0.0));
                r.barrier();
            }
                &aw.wo
            }
            Mixer::Delta(dw) => {
                let m = hp.ssm.expect("recurrent layer without SSM geometry");
                self.matmuls(
                    r,
                    &[(&dw.qkv, hn, &s.dqkv), (&dw.z, hn, &s.dz), (&dw.alpha, hn, &s.dalpha), (&dw.beta, hn, &s.dbeta)],
                    n,
                );
                r.dispatch(
                    self.k.conv.as_ref().expect("conv kernel"),
                    &[s.dqkv.all(), dw.conv.all(), dw.conv_state.all(), s.seqs.all()],
                    &[m.conv_dim() as u32, tps as u32],
                    [m.conv_dim().div_ceil(64) as u32, n_seq, 1],
                );
                r.barrier();
                r.dispatch(
                    self.k.delta.as_ref().expect("delta kernel"),
                    &[s.dqkv.all(), s.dalpha.all(), s.dbeta.all(), s.dz.all(), dw.a.all(), dw.dt.all(), dw.norm.all(), dw.s_state.all(), s.ao.all(), s.seqs.all()],
                    &[tps as u32, m.nk as u32, m.nv as u32, hp.norm_eps.to_bits()],
                    [m.nv as u32, 1, n_seq],
                );
                r.barrier();
                &dw.out
            }
        }
    }

    /// Evaluate one chunk at cache positions from `pos0` (moved by `gaps`).
    /// The chunk is `seqs.len()` sequences of `tps` tokens each, `seqs` giving
    /// their recurrent-state slots; `visible` is the most positions any token
    /// attends to. The last `n_logits` rows are projected to logits.
    #[allow(clippy::too_many_arguments)]
    fn eval_core(&mut self, tokens: &[u32], pos0: usize, gaps: &[[u32; 4]], seqs: &[u32], tps: usize, visible: usize, n_logits: usize, rows: &[usize]) -> Result<()> {
        debug_assert_eq!(seqs.len() * tps, tokens.len());
        if self.q4.is_some() {
            ensure!(rows.is_empty(), "Qwen 4 does not return hidden states");
            return self.eval_q4(tokens, pos0, gaps, seqs, tps, visible, n_logits);
        }
        let t_in = std::time::Instant::now();
        self.write_inputs(tokens, pos0, gaps, seqs)?;
        self.timing.inputs += t_in.elapsed();
        let t_rec = std::time::Instant::now();
        let (wait0, cpu0) = (self.timing.wait, self.timing.cpu_ffn);
        let n = tokens.len();
        let hp = &self.hp;
        let e = hp.n_embd;
        let s = &self.s;
        let prof_qp = self.profile.as_ref().map(|p| p.0);
        let mut r = begin_segment(&self.gpu, self.cb, prof_qp, self.timing.span)?;
        r.copy(s.embd_in.all(), s.h.all(), (n * e * 4) as u64);
        r.copy(s.rope_in.all(), s.rope.all(), (hp.ropes.len() * N_BATCH * hp.rope_dim * 4) as u64);

        let n_seq = seqs.len() as u32;
        // hn already holds this layer's attention-normed input (written by the
        // previous layer's fused add_norm)
        let mut hn_ready = false;
        for (il, l) in self.layers.iter().enumerate() {
            if !hn_ready {
                self.norm(&mut r, &s.h, &l.attn_norm.w, l.attn_norm.bias.as_ref(), &s.hn, e, 0, n);
                r.barrier();
            }
            let wo = self.record_mixer(&mut r, l, il, n, pos0, visible, n_seq, tps);
            if let Some(post) = &l.post_attn {
                // Gemma 3 normalises the branch output before the residual add
                self.matmuls(&mut r, &[(wo, s.ao.all(), &s.tmp)], n);
                self.norm(&mut r, &s.tmp, &post.w, None, &s.tmp, e, 0, n);
                r.barrier();
                self.add_norm(&mut r, (s.tmp.all(), 1), &l.ffn_norm, n);
            } else {
                let p = self.matmul_partial(&mut r, wo, s.ao.all(), n);
                self.add_norm(&mut r, p, &l.ffn_norm, n);
            }

            let ffn_out = match &l.cpu {
                Some(cpu) if n == 1 || (tps == 1 && n <= CPU_DECODE_MAX) => {
                    // hand the normed activations to the CPU, then compute the
                    // GPU's share alongside the CPU's and add both partials
                    // (a single token, or one per stream of a decode step)
                    r.copy(s.hn.all(), s.cpu_x.all(), (n * e * 4) as u64);
                    let n_gpu = if self.profile.is_some() {
                        // profiled: one segment at a time, so kernel times stay exact
                        end_segment(r, self.fence, &mut self.timing, &mut self.profile)?;
                        let mut rp = begin_segment(&self.gpu, self.cb_par, prof_qp, None)?;
                        let k = self.gated_into(&mut rp, &l.ffn, n, s.part.all());
                        end_segment(rp, self.fence_par, &mut self.timing, &mut self.profile)?;
                        k
                    } else {
                        // the GPU share is queued right behind this segment (its
                        // barriers cover later submissions), so the GPU goes on
                        // while the CPU computes
                        let span = self.timing.span_par;
                        let mut rp = begin_segment(&self.gpu, self.cb_par, None, span)?;
                        let k = self.gated_into(&mut rp, &l.ffn, n, s.part.all());
                        if let Some(qp) = span {
                            unsafe { self.gpu.device.cmd_write_timestamp(self.cb_par, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 1) };
                        }
                        rp.end()?;
                        end_segment_then(r, self.fence, Some((self.cb_par, self.fence_par)), &mut self.timing, &mut self.profile)?;
                        k
                    };
                    let t_cpu = std::time::Instant::now();
                    let x = unsafe { std::slice::from_raw_parts(s.cpu_x.ptr as *const f32, n * e) };
                    let mut y = vec![0f32; n * e];
                    cpu_ffn(cpu, hp.ffn, n, x, &mut y);
                    unsafe { std::ptr::copy_nonoverlapping(y.as_ptr(), s.cpu_y.ptr as *mut f32, n * e) };
                    self.timing.cpu_ffn += t_cpu.elapsed();
                    if self.profile.is_none() {
                        let t_wait = std::time::Instant::now();
                        self.gpu.wait(self.fence_par)?;
                        self.timing.wait += t_wait.elapsed();
                        if let Some(qp) = self.timing.span_par {
                            let ts = self.gpu.timestamps(qp, 2)?;
                            self.timing.gpu_par_ms += (ts[1] - ts[0]) as f64 * self.gpu.ts_period_ns as f64 * 1e-6;
                        }
                    }
                    r = begin_segment(&self.gpu, self.cb, prof_qp, self.timing.span)?;
                    r.copy(s.cpu_y.all(), s.part.at((n_gpu * n * e * 4) as u64), (n * e * 4) as u64);
                    (s.part.all(), n_gpu + 1)
                }
                Some(cpu) => {
                    // a batch runs both shares on the GPU, the CPU's read over PCIe;
                    // the first share's sum waits in tmp while the second uses part
                    let k = self.gated_into(&mut r, &l.ffn, n, s.part.all());
                    self.reduce(&mut r, s.part.all(), &s.tmp, e, k, n);
                    r.barrier();
                    let k = self.gated_into(&mut r, cpu, n, s.part.all());
                    r.copy(s.tmp.all(), s.part.at((k * n * e * 4) as u64), (n * e * 4) as u64);
                    (s.part.all(), k + 1)
                }
                None => self.feed_forward(&mut r, &l.ffn, n),
            };
            // the next layer's attention norm, or the output norm after the last layer
            let next = self.layers.get(il + 1).map_or(&self.out_norm, |l| &l.attn_norm);
            if let Some(post) = &l.post_ffn {
                if ffn_out.1 > 1 {
                    self.reduce(&mut r, ffn_out.0, &s.tmp, e, ffn_out.1, n);
                    r.barrier();
                }
                self.norm(&mut r, &s.tmp, &post.w, None, &s.tmp, e, 0, n);
                r.barrier();
                self.add_norm(&mut r, (s.tmp.all(), 1), next, n);
            } else {
                self.add_norm(&mut r, ffn_out, next, n);
            }
            hn_ready = true;
        }
        if n_logits > 0 {
            // hn holds the output-normed rows of every token; only the last
            // n_logits are projected
            let last = s.hn.at(((n - n_logits) * e * 4) as u64);
            self.matmuls(&mut r, &[(&self.output, last, &s.logits)], n_logits);
            r.copy(s.logits.all(), s.readback.all(), (n_logits * hp.n_vocab * 4) as u64);
        }
        for (k, &row) in rows.iter().enumerate() {
            r.copy(s.hn.at((row * e * 4) as u64), s.hidden_rb.at((k * e * 4) as u64), (e * 4) as u64);
        }
        end_segment(r, self.fence, &mut self.timing, &mut self.profile)?;
        self.timing.submits += 1;
        // everything but GPU waits and CPU FFN work is recording time
        self.timing.record += t_rec.elapsed() - (self.timing.wait - wait0) - (self.timing.cpu_ffn - cpu0);
        Ok(())
    }

    /// Time the single-vector matmul on each first-layer matrix and the output
    /// projection, at several slice counts. Reports effective weight bandwidth.
    /// Batched matmul speed per matrix and slice count, at `nt` tokens.
    pub fn matbench_batch(&mut self, nt: usize) -> Result<()> {
        const REPS: usize = 32;
        ensure!(WIDTHS.contains(&nt) && nt > 1, "--nt must be one of {:?}", &WIDTHS[1..]);
        let (l, a) = self.probe_layer();
        let mut ms: Vec<&Matrix> = a.qkv.iter().collect();
        ms.push(&a.wo);
        match &l.ffn {
            FeedForward::Gated { gate, up, down } => ms.extend([gate, up, down]),
            FeedForward::Plain { up, down } => ms.extend([up, down]),
            FeedForward::Experts { .. } => {}
        }
        let max_rows = ms.iter().map(|m| m.rows).max().unwrap_or(0);
        let max_part = ms.iter().map(|m| m.rows * (m.cols / repack::BLOCK).max(64)).max().unwrap_or(0);
        let part = self.gpu.alloc((max_part * nt * 4) as u64, Mem::Device)?;
        let y = self.gpu.alloc((max_rows * nt * 4) as u64, Mem::Device)?;
        let qp = self.gpu.query_pool()?;
        // warm the clocks
        {
            let m = ms[ms.len() - 1];
            let mut r = Rec::begin(&self.gpu, self.cb, None)?;
            for _ in 0..40 {
                self.mm_dispatch(&mut r, m, self.s.mid.all(), part.all(), nt, plan(m.fmt, m.rows, m.cols, nt));
                r.barrier();
            }
            r.end()?;
            self.gpu.submit(self.cb, self.fence)?;
            self.gpu.wait(self.fence)?;
        }
        println!("{:<26} {:>5} {:>11} {:>6} {:>8} {:>9} {:>9} {:>8} {:>6}", "matrix", "fmt", "rows x cols", "slices", "ks/waves", "mm us", "red us", "GFLOPS", "GB/s");
        let (mut tot, mut tot_tuned) = (0.0, 0.0);
        for m in ms {
            let n_blocks = repack::n_blocks(m.cols);
            let tiles = m.rows.div_ceil(repack::TILE);
            let small = nt <= SMALL_MAX;
            let tuned = plan(m.fmt, m.rows, m.cols, nt);
            let (mut best, mut best_p, mut tuned_us) = (f64::MAX, tuned, f64::NAN);
            // ks 0 is the batch kernel; the few-vector kernel splits each
            // workgroup's columns between ks waves.
            let kss: &[usize] = if small { &[0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16] } else { &[0] };
            let mut plans: Vec<Plan> = Vec::new();
            for &ks in kss {
                for want in 1..=n_blocks {
                    let p = Plan::new(ks, n_blocks, want);
                    // the batch kernel wants many slices; the few-vector kernel's
                    // waves each want at least one block
                    if p.slices != want || (ks > 0 && p.bps < ks) || (ks == 0 && want > 64) || plans.contains(&p) {
                        continue;
                    }
                    if ks > 0 && small_lds(m.fmt, nt, ks, p.bps) * 4 > LDS_BYTES {
                        continue;
                    }
                    plans.push(p);
                }
            }
            if !plans.contains(&tuned) {
                plans.push(tuned);
            }
            for p in plans {
                PLAN_OVERRIDE.with(|o| o.set(Some(p)));
                let n_slices = p.slices;
                let mut r = Rec::begin(&self.gpu, self.cb, Some(qp))?;
                for _ in 0..REPS {
                    let dst = if n_slices == 1 { y.all() } else { part.all() };
                    // barriers as in a real layer: a dispatch that leaves the GPU
                    // half idle must not hide its tail behind the next one
                    self.mm_dispatch(&mut r, m, self.s.mid.all(), dst, nt, p);
                    r.barrier();
                    if n_slices > 1 {
                        self.reduce(&mut r, part.all(), &y, m.rows, n_slices, nt);
                        r.barrier();
                    }
                }
                let names = r.end()?.unwrap_or_default();
                self.gpu.submit(self.cb, self.fence)?;
                self.gpu.wait(self.fence)?;
                let ts = self.gpu.timestamps(qp, names.len() + 1)?;
                let (mut mm, mut red) = (0u64, 0u64);
                for i in 1..names.len() {
                    // skip the first call (cold caches)
                    let d = ts[i + 1] - ts[i];
                    if names[i] == "reduce" { red += d } else if i >= (if n_slices > 1 { 2 } else { 1 }) { mm += d }
                }
                let k = self.gpu.ts_period_ns as f64 * 1e-3 / (REPS - 1) as f64;
                let (mm, red) = (mm as f64 * k, red as f64 * k);
                let flops = 2.0 * (m.rows * m.cols * nt) as f64;
                if mm + red < best {
                    (best, best_p) = (mm + red, p);
                }
                if p == tuned {
                    tuned_us = mm + red;
                }
                println!(
                    "{:<26} {:>5} {:>5}x{:<5} {:>5}{} {:>8} {:>9.1} {:>9.1} {:>8.0} {:>6.1}",
                    m.name,
                    format!("{:?}", m.fmt),
                    m.rows,
                    m.cols,
                    n_slices,
                    if p == tuned { "*" } else { " " },
                    format!("{}/{}", p.ks, tiles * n_slices * p.ks.max(1)),
                    mm,
                    red,
                    flops / (mm + red) * 1e-3,
                    repack::packed_bytes(m.fmt, m.rows, m.cols) as f64 / (mm + red) * 1e-3
                );
            }
            PLAN_OVERRIDE.with(|o| o.set(None));
            println!(
                "BEST nt={nt} {:?} {}x{}: best ks={} slices={} {best:.1} us, chosen ks={} slices={} {tuned_us:.1} us",
                m.fmt, m.rows, m.cols, best_p.ks, best_p.slices, tuned.ks, tuned.slices
            );
            tot += best;
            tot_tuned += tuned_us;
        }
        println!("sum of best per matrix: {tot:.1} us per {nt}-token chunk per layer (chosen plans: {tot_tuned:.1} us)");
        for b in [part, y] {
            self.gpu.free(b);
        }
        Ok(())
    }

    pub fn matbench(&mut self) -> Result<()> {
        const REPS: usize = 64;
        let (l, a) = self.probe_layer();
        let mut ms: Vec<&Matrix> = a.qkv.iter().collect();
        ms.push(&a.wo);
        if let FeedForward::Gated { gate, up, down } = &l.ffn {
            ms.extend([gate, up, down]);
        }
        if let Some(Mixer::Delta(d)) = self.layers.iter().map(|l| &l.mixer).find(|m| matches!(m, Mixer::Delta(_))) {
            ms.extend([&d.qkv, &d.z, &d.alpha, &d.beta, &d.out]);
        }
        if let Some(q) = &self.q4 {
            ms.extend(q.bench_matrices());
        }
        ms.push(&self.output);
        let max_rows = ms.iter().map(|m| m.rows).max().unwrap_or(0);
        let y = self.gpu.alloc((max_rows * 64 * 4) as u64, Mem::Device)?;
        let qp = self.gpu.query_pool()?;
        // ~0.5 s of load first so the GPU and memory clocks are at their top state
        {
            let o = &self.output;
            let mut r = Rec::begin(&self.gpu, self.cb, None)?;
            for _ in 0..250 {
                self.mm_dispatch(&mut r, o, self.s.mid.all(), y.all(), 1, Plan { ks: 0, bps: repack::n_blocks(o.cols), slices: 1 });
                r.barrier();
            }
            r.end()?;
            self.gpu.submit(self.cb, self.fence)?;
            self.gpu.wait(self.fence)?;
        }
        println!("{:<26} {:>5} {:>11} {:>6} {:>6} {:>9} {:>8}", "matrix", "fmt", "rows x cols", "slices", "waves", "us/call", "GB/s");
        for m in ms {
            let bytes = repack::packed_bytes(m.fmt, m.rows, m.cols) as f64;
            let n_blocks = repack::n_blocks(m.cols);
            let tiles = m.rows.div_ceil(repack::TILE);
            let tuned = plan(m.fmt, m.rows, m.cols, 1).slices;
            for want in [1usize, 2, 3, 4, 6, 8, 12, 16] {
                if want > n_blocks {
                    break;
                }
                let bps = n_blocks.div_ceil(want);
                let n_slices = n_blocks.div_ceil(bps);
                if n_slices != want {
                    continue;
                }
                let mut r = Rec::begin(&self.gpu, self.cb, Some(qp))?;
                for _ in 0..REPS {
                    self.mm_dispatch(&mut r, m, self.s.mid.all(), y.all(), 1, Plan { ks: 0, bps, slices: n_slices });
                }
                let names = r.end()?.unwrap_or_default();
                self.gpu.submit(self.cb, self.fence)?;
                self.gpu.wait(self.fence)?;
                let ts = self.gpu.timestamps(qp, names.len() + 1)?;
                // skip the first call (cold caches, clock ramp)
                let us = (ts[names.len()] - ts[1]) as f64 * self.gpu.ts_period_ns as f64 * 1e-3 / (REPS - 1) as f64;
                println!(
                    "{:<26} {:>5} {:>5}x{:<5} {:>5}{} {:>6} {:>9.1} {:>8.1}",
                    m.name,
                    format!("{:?}", m.fmt),
                    m.rows,
                    m.cols,
                    n_slices,
                    if n_slices == tuned { "*" } else { " " },
                    tiles * n_slices,
                    us,
                    bytes / us * 1e-3
                );
            }
        }
        self.gpu.free(y);
        Ok(())
    }

    /// Run the first layer's matrices and the output projection on the GPU and
    /// compare with the CPU reference decoder. Returns the worst relative error.
    pub fn selftest(&mut self) -> Result<f32> {
        let (l, a) = self.probe_layer();
        let mut matrices: Vec<&Matrix> = a.qkv.iter().collect();
        matrices.push(&a.wo);
        match &l.ffn {
            FeedForward::Gated { gate, up, down } => matrices.extend([gate, up, down]),
            FeedForward::Plain { up, down } => matrices.extend([up, down]),
            FeedForward::Experts { .. } => {}
        }
        matrices.push(&self.output);
        // reordered rows have no one-to-one counterpart in the file
        matrices.retain(|m| !m.permuted && !m.name.ends_with(']'));

        let max_cols = matrices.iter().map(|m| m.cols).max().unwrap_or(0);
        let x_in = self.gpu.alloc((N_BATCH * max_cols * 4) as u64, Mem::Host)?;
        let y_out = self.gpu.alloc((N_BATCH * self.hp.n_vocab * 4) as u64, Mem::Host)?;
        let y_dev = self.gpu.alloc((N_BATCH * self.hp.n_vocab * 4) as u64, Mem::Device)?;
        let mut worst = 0.0f32;
        for m in matrices {
            let t = self.gguf.tensor(&m.name).context("missing tensor")?;
            let x = unsafe { std::slice::from_raw_parts_mut(x_in.ptr as *mut f32, N_BATCH * max_cols) };
            for (i, v) in x.iter_mut().enumerate() {
                *v = ((i as f32) * 0.7391).sin();
            }
            // The output projection only ever runs on one vector.
            // Every pipeline width, and chunks narrower than their width (13 runs at 14).
            let widths: Vec<usize> = if m.name == self.output.name { vec![1] } else { WIDTHS.iter().copied().chain([13, 31]).collect() };
            for n_tok in widths {
                let n_out = n_tok * m.rows;
                let mut r = Rec::begin(&self.gpu, self.cb, None)?;
                self.matmuls(&mut r, &[(m, x_in.all(), &y_dev)], n_tok);
                r.copy(y_dev.all(), y_out.all(), (n_out * 4) as u64);
                r.end()?;
                self.gpu.submit(self.cb, self.fence)?;
                self.gpu.wait(self.fence)?;
                let got = unsafe { std::slice::from_raw_parts(y_out.ptr as *const f32, n_out) };
                let data = self.gguf.data(t);
                let rb = data.len() / m.rows;
                let mut row = vec![0.0f32; m.cols];
                let (mut err, mut norm) = (0.0f64, 0.0f64);
                for rr in (0..m.rows).step_by((m.rows / 512).max(1)).chain([m.rows - 1]) {
                    repack::dequantize_row(t.ty, &data[rr * rb..(rr + 1) * rb], &mut row)?;
                    for tk in 0..n_tok {
                        let xs = &x[tk * m.cols..(tk + 1) * m.cols];
                        let want: f64 = row.iter().zip(xs).map(|(&a, &b)| a as f64 * b as f64).sum();
                        err += (got[tk * m.rows + rr] as f64 - want).powi(2);
                        norm += want * want;
                    }
                }
                let rel = (err / norm).sqrt() as f32;
                println!("{:<28} {:?} {:>6}x{:<5} n={n_tok}: rel err {rel:.2e}", m.name, m.fmt, m.rows, m.cols);
                worst = worst.max(if rel.is_nan() { f32::INFINITY } else { rel });
            }
        }
        for b in [x_in, y_out, y_dev] {
            self.gpu.free(b);
        }
        if crate::cpu::available() {
            worst = worst.max(self.selftest_cpu()?);
            worst = worst.max(self.selftest_split()?);
        }
        Ok(worst)
    }

    /// The first layer whose FFN is split between GPU and CPU, run as a single
    /// token (GPU share + CPU share) and as a batch (both shares on the GPU),
    /// against the whole FFN computed from the file's tensors in f64.
    /// `VULCAN_SPLIT_ALL=1` checks every split layer instead (slow).
    fn selftest_split(&mut self) -> Result<f32> {
        let Some(first) = self.layers.iter().position(|l| l.cpu.is_some()) else { return Ok(0.0) };
        let all = std::env::var_os("VULCAN_SPLIT_ALL").is_some();
        let mut worst = 0f32;
        for il in first..self.layers.len() {
            if self.layers[il].cpu.is_some() && (all || il == first) {
                worst = worst.max(self.selftest_split_layer(il)?);
            }
        }
        Ok(worst)
    }

    fn selftest_split_layer(&mut self, il: usize) -> Result<f32> {
        let (e, ff) = (self.hp.n_embd, self.hp.n_ff);
        let gelu = self.hp.ffn == Ffn::GeluGate;
        // a batch wide enough for the 32-token kernel and its slicing
        const N: usize = 21;
        let x: Vec<f32> = (0..N * e).map(|i| (i as f32 * 0.7391).sin()).collect();
        // reference: act(gate x) * (up x), then down
        let tensor = |s: &str| self.gguf.tensor(&format!("blk.{il}.{s}.weight")).cloned().context("missing tensor");
        let (tg, tu, td) = (tensor("ffn_gate")?, tensor("ffn_up")?, tensor("ffn_down")?);
        let rows = |t: &TensorInfo, n_rows: usize, xs: &[Vec<f64>]| -> Result<Vec<Vec<f64>>> {
            let data = self.gguf.data(t);
            let rb = data.len() / n_rows;
            let mut row = vec![0f32; xs[0].len()];
            let mut out = vec![vec![0f64; n_rows]; xs.len()];
            for r in 0..n_rows {
                repack::dequantize_row(t.ty, &data[r * rb..(r + 1) * rb], &mut row)?;
                for (o, xv) in out.iter_mut().zip(xs) {
                    o[r] = row.iter().zip(xv).map(|(&a, &b)| a as f64 * b).sum();
                }
            }
            Ok(out)
        };
        let xs: Vec<Vec<f64>> = x.chunks(e).map(|c| c.iter().map(|&v| v as f64).collect()).collect();
        let (g, u) = (rows(&tg, ff, &xs)?, rows(&tu, ff, &xs)?);
        let mid: Vec<Vec<f64>> = g
            .iter()
            .zip(&u)
            .map(|(g, u)| {
                g.iter()
                    .zip(u)
                    .map(|(&a, &b)| if gelu { 0.5 * a * (1.0 + (0.797_884_560_8 * a * (1.0 + 0.044715 * a * a)).tanh()) * b } else { a / (1.0 + (-a).exp()) * b })
                    .collect()
            })
            .collect();
        let want = rows(&td, e, &mid)?;
        let err = |got: &[f32], want: &[Vec<f64>]| {
            let (mut err, mut norm) = (0f64, 0f64);
            for (t, w) in want.iter().enumerate() {
                for (i, &v) in w.iter().enumerate() {
                    err += (got[t * e + i] as f64 - v).powi(2);
                    norm += v * v;
                }
            }
            (err / norm).sqrt() as f32
        };

        let x_in = self.gpu.alloc((N_BATCH * e * 4) as u64, Mem::Host)?;
        let y_out = self.gpu.alloc((N_BATCH * e * 4) as u64, Mem::Host)?;
        unsafe { std::ptr::copy_nonoverlapping(x.as_ptr(), x_in.ptr as *mut f32, N * e) };
        let l = &self.layers[il];
        let cpu = l.cpu.as_ref().expect("split layer");
        let s = &self.s;
        let run = |n: usize, both_on_gpu: bool| -> Result<Vec<f32>> {
            let mut r = Rec::begin(&self.gpu, self.cb, None)?;
            r.copy(x_in.all(), s.hn.all(), (n * e * 4) as u64);
            let k = self.gated_into(&mut r, &l.ffn, n, s.part.all());
            let k = if both_on_gpu {
                self.reduce(&mut r, s.part.all(), &s.tmp, e, k, n);
                r.barrier();
                let k2 = self.gated_into(&mut r, cpu, n, s.part.all());
                r.copy(s.tmp.all(), s.part.at((k2 * n * e * 4) as u64), (n * e * 4) as u64);
                k2 + 1
            } else {
                k
            };
            self.reduce(&mut r, s.part.all(), &s.tmp, e, k, n);
            r.barrier();
            r.copy(s.tmp.all(), y_out.all(), (n * e * 4) as u64);
            r.end()?;
            self.gpu.submit(self.cb, self.fence)?;
            self.gpu.wait(self.fence)?;
            let mut y = unsafe { std::slice::from_raw_parts(y_out.ptr as *const f32, n * e) }.to_vec();
            if !both_on_gpu {
                let mut c = vec![0f32; e];
                cpu_ffn(cpu, self.hp.ffn, 1, &x[..e], &mut c);
                y.iter_mut().zip(&c).for_each(|(a, b)| *a += b);
            }
            Ok(y)
        };
        let one = err(&run(1, false)?, &want[..1]);
        let batch = err(&run(N, true)?, &want);
        for b in [x_in, y_out] {
            self.gpu.free(b);
        }
        let FeedForward::Gated { gate, .. } = &cpu else { unreachable!() };
        println!("split ffn of layer {il} ({} of {ff} hidden units on the CPU): rel err {one:.2e} one token, {batch:.2e} batch of {N}", gate.rows);
        Ok(one.max(batch))
    }

    /// The CPU kernel against the reference decoder, on every matrix of layer 0
    /// and the output projection (repacked on the fly). Also reports its speed.
    fn selftest_cpu(&self) -> Result<f32> {
        let (l, a) = self.probe_layer();
        let mut ms: Vec<&Matrix> = a.qkv.iter().collect();
        ms.push(&a.wo);
        if let FeedForward::Gated { gate, up, down } | FeedForward::Plain { up: gate, down: up @ down } = &l.ffn {
            ms.extend([gate, up, down]);
        }
        ms.push(&self.output);
        // the CPU kernel reads neither Q8_0 nor partial blocks (such matrices never leave the GPU)
        ms.retain(|m| !m.permuted && !m.name.ends_with(']') && m.fmt != Fmt::Q80 && m.cols.is_multiple_of(repack::BLOCK));
        let mut worst = 0.0f32;
        for m in ms {
            let t = self.gguf.tensor(&m.name).context("missing tensor")?;
            let data = self.gguf.data(t);
            let mut packed = vec![0u8; repack::packed_bytes(m.fmt, m.rows, m.cols)];
            repack::repack(m.fmt, m.rows, m.cols, data, &mut packed);
            let x: Vec<f32> = (0..m.cols).map(|i| (i as f32 * 0.7391).sin()).collect();
            let mut y = vec![0f32; m.rows];
            crate::cpu::matvec(m.fmt, &packed, m.rows, m.cols, &x, &mut y); // warm
            let reps = 10;
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                crate::cpu::matvec(m.fmt, &packed, m.rows, m.cols, &x, &mut y);
            }
            let secs = t0.elapsed().as_secs_f64() / reps as f64;
            let rb = data.len() / m.rows;
            let mut row = vec![0f32; m.cols];
            let (mut err, mut norm) = (0f64, 0f64);
            for rr in (0..m.rows).step_by((m.rows / 512).max(1)).chain([m.rows - 1]) {
                repack::dequantize_row(t.ty, &data[rr * rb..(rr + 1) * rb], &mut row)?;
                let want: f64 = row.iter().zip(&x).map(|(&a, &b)| a as f64 * b as f64).sum();
                err += (y[rr] as f64 - want).powi(2);
                norm += want * want;
            }
            let rel = (err / norm).sqrt() as f32;
            println!(
                "cpu {:<24} {:?} {:>6}x{:<5}: rel err {rel:.2e}  {:>6.0} us  {:>5.1} GB/s",
                m.name,
                m.fmt,
                m.rows,
                m.cols,
                secs * 1e6,
                packed.len() as f64 / secs * 1e-9
            );
            worst = worst.max(if rel.is_nan() { f32::INFINITY } else { rel });
            // several tokens at once (batched decode): each must match its matvec
            let mut times = Vec::new();
            for nt in [2, 4, 8] {
                let xs: Vec<f32> = (0..nt * m.cols).map(|i| (i as f32 * 0.7391 + (i / m.cols) as f32).sin()).collect();
                let mut ys = vec![0f32; nt * m.rows];
                crate::cpu::matmat(m.fmt, &packed, m.rows, m.cols, nt, &xs, &mut ys); // warm
                let t0 = std::time::Instant::now();
                for _ in 0..reps {
                    crate::cpu::matmat(m.fmt, &packed, m.rows, m.cols, nt, &xs, &mut ys);
                }
                times.push(format!("x{nt} {:.0} us", t0.elapsed().as_secs_f64() / reps as f64 * 1e6));
                for k in 0..nt {
                    crate::cpu::matvec(m.fmt, &packed, m.rows, m.cols, &xs[k * m.cols..(k + 1) * m.cols], &mut y);
                    ensure!(y == ys[k * m.rows..(k + 1) * m.rows], "cpu matmat of {} differs from matvec for token {k} of {nt}", m.name);
                }
            }
            println!("    tokens at once: {} (each identical to one alone)", times.join(", "));
        }
        Ok(worst)
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        if let Some(q) = &self.q4
            && std::env::var_os("VULCAN_Q4_STATS").is_some()
        {
            qwen4::print_route_stats();
            q.print_cache_stats();
        }
        // The expert cache's repack thread reads the mapped GGUF and writes
        // GPU staging memory, both freed before `q4` itself is dropped.
        if let Some(q) = &mut self.q4 {
            q.stop_cache();
        }
        // The process owns the device for its whole life; just make sure it is idle.
        unsafe {
            let _ = self.gpu.device.device_wait_idle();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every plan covers its matrix's blocks, gives each few-vector wave at
    /// least one block and fits the LDS, for every width and many shapes.
    #[test]
    fn plans_cover_and_fit() {
        for fmt in [Fmt::Q4K, Fmt::Q6K, Fmt::Q40, Fmt::Q80] {
            for rows in [64, 256, 512, 1024, 1536, 2048, 2560, 3072, 4096, 8192, 9216, 10240, 11008, 14336, 16384] {
                for blocks in 1..=64 {
                    let cols = blocks * repack::BLOCK;
                    for &nt in &WIDTHS {
                        let p = plan(fmt, rows, cols, nt);
                        assert!(p.bps * p.slices >= blocks && p.bps * (p.slices - 1) < blocks, "{fmt:?} {rows}x{cols} nt={nt}: {p:?}");
                        if p.ks > 0 {
                            assert!(nt > 1 && nt <= SMALL_MAX && p.ks <= p.bps && p.ks <= 16, "{fmt:?} {rows}x{cols} nt={nt}: {p:?}");
                            assert!(small_lds(fmt, nt, p.ks, p.bps) * 4 <= LDS_BYTES, "{fmt:?} {rows}x{cols} nt={nt}: {p:?}");
                        }
                    }
                }
            }
        }
    }
}
