//! Qwen 4's routed experts live on the CPU (model/qwen4.rs), but routing is
//! very uneven within one context: in a 325-token story each layer's 16 most
//! used experts took 57% of its routing. This cache keeps the experts with the
//! highest recent use in the VRAM the dense weights leave free. A token's
//! cached experts run on the GPU at the same time as the CPU computes the rest,
//! which takes work off the CPU (DRAM-bound) and skips page-cache misses on
//! the experts that matter most.
//!
//! Use counts decay per token. After an evaluation the cache picks a few
//! experts to swap in and a background thread repacks them into `staging`
//! (mostly while the main thread waits on the GPU). The evaluation after it
//! finishes hands the slots over and records the copies at the start of each
//! layer's parallel command buffer, so they overlap the CPU's work. A slot
//! changes hands only when the newcomer's score beats the holder's by `MARGIN`.

use super::*;

const NONE: u32 = u32::MAX;
/// per-token decay of the use counts (half-life ~34 tokens)
const DECAY: f32 = 0.98;
/// how much more a newcomer must have been used than a slot's holder
const MARGIN: f32 = 1.0;
/// experts staged per batch (VULCAN_Q4_SWAPS overrides, for tuning)
fn swaps() -> usize {
    std::env::var("VULCAN_Q4_SWAPS").ok().and_then(|v| v.parse().ok()).unwrap_or(16)
}
/// VRAM the automatic size leaves free: a full card slowed everything down
const HEADROOM: usize = 320 << 20;

pub(super) struct CacheLayer {
    /// gate, up, down: `slots` experts each, in the GPU matmul layout
    pub bufs: [Buffer; 3],
    pub fmt: [Fmt; 3],
    /// packed bytes of one expert's matrix
    pub bytes: [usize; 3],
    /// per expert: its slot, or NONE
    slot_of: Vec<u32>,
    /// per slot: its expert, or NONE
    holds: Vec<u32>,
    score: Vec<f32>,
    /// copies from staging to record before this layer's next use: (staging offset, matrix, slot)
    pending: Vec<(u64, usize, usize)>,
}

pub(super) struct ExpertCache {
    pub slots: usize,
    pub layers: Vec<CacheLayer>,
    staging: Buffer,
    /// [Q4_K, Q6_K] expert matmuls taking `used` slots
    pub moe: [Kernel; 2],
    pub combine: Kernel,
    /// per token's cached experts: slot ids and routing weights (host-written)
    pub ids: Buffer,
    pub w: Buffer,
    /// gate, up, activation, down outputs of the cached experts, and their weighted sum
    pub gx: Buffer,
    pub ux: Buffer,
    pub mx: Buffer,
    pub ox: Buffer,
    pub sum: Buffer,
    pub hits: u64,
    pub routed: u64,
    /// the batch being repacked: its swaps (layer, expert, slot, staging offsets) and the thread
    staging_job: Option<(Vec<(usize, usize, usize, [u64; 3])>, std::thread::JoinHandle<()>)>,
}

/// Raw pointers the repack thread may use: the mapped GGUF (alive as long as
/// the model, which joins the thread before dropping) and `staging`.
struct Job {
    src: *const u8,
    len: usize,
    dst: *mut u8,
    fmt: Fmt,
    rows: usize,
    cols: usize,
}
unsafe impl Send for Job {}

impl ExpertCache {
    /// Allocate `slots` per layer (or as many as the free VRAM holds when
    /// `slots` is None), serving up to `n_tok` tokens (one per decode stream)
    /// per evaluation. Returns None when not even one fits.
    #[allow(clippy::too_many_arguments)]
    pub fn new(ld: &mut Loader, experts: &[[TensorInfo; 3]], e: usize, ff: usize, used: usize, n_tok: usize, slots: Option<usize>) -> Result<Option<Self>> {
        let shape = [(ff, e), (ff, e), (e, ff)];
        let fmts: Vec<[Fmt; 3]> = experts.iter().map(|x| -> Result<[Fmt; 3]> { Ok([Fmt::from_type(x[0].ty)?, Fmt::from_type(x[1].ty)?, Fmt::from_type(x[2].ty)?]) }).collect::<Result<_>>()?;
        let bytes: Vec<[usize; 3]> = fmts.iter().map(|f| std::array::from_fn(|m| repack::packed_bytes(f[m], shape[m].0, shape[m].1))).collect();
        let per_slot: usize = bytes.iter().map(|b| b.iter().sum::<usize>()).sum();
        let small = n_tok * (3 * used * ff + used * e + e) * 4 + 4096;
        let room = (ld.vram_left + ld.window_left).saturating_sub(VRAM_SLACK + small as u64) as usize;
        // a layer's three buffers must each fit one heap: keep one layer of margin
        let fit = room.saturating_sub(per_slot / experts.len() * 8) / per_slot;
        let slots = slots.unwrap_or(room.saturating_sub(HEADROOM) / per_slot).min(fit).min(64);
        if slots == 0 || fmts.iter().flatten().any(|f| !matches!(f, Fmt::Q4K | Fmt::Q6K)) {
            return Ok(None);
        }
        let host0 = ld.host_bytes;
        let mut layers = Vec::with_capacity(experts.len());
        for (f, b) in fmts.iter().zip(&bytes) {
            let bufs = [ld.place((slots * b[0]) as u64)?, ld.place((slots * b[1]) as u64)?, ld.place((slots * b[2]) as u64)?];
            let ne = experts[0][0].dims[2] as usize;
            layers.push(CacheLayer { bufs, fmt: *f, bytes: *b, slot_of: vec![NONE; ne], holds: vec![NONE; slots], score: vec![0.0; ne], pending: vec![] });
        }
        ensure!(ld.host_bytes == host0, "expert cache spilled out of VRAM");
        let gpu = ld.gpu;
        // start from finite values in every slot
        unsafe {
            let cb = gpu.cmdbuf()?;
            let fence = gpu.fence()?;
            gpu.device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())?;
            for l in &layers {
                for b in &l.bufs {
                    gpu.device.cmd_fill_buffer(cb, b.buf, 0, vk::WHOLE_SIZE, 0);
                }
            }
            gpu.device.end_command_buffer(cb)?;
            gpu.submit(cb, fence)?;
            gpu.wait(fence)?;
            // the fence belongs to `gpu`, which destroys it at exit
            gpu.device.free_command_buffers(gpu.pool, &[cb]);
        }
        let max_expert = bytes.iter().map(|b| b.iter().sum::<usize>()).max().unwrap_or(0);
        let k = |fmt: Fmt| gpu.kernel("moe_matmul", spv!("moe"), 4, &[fmt as u32, used as u32]);
        let dev = |ld: &mut Loader, floats: usize| ld.place((floats * 4) as u64);
        Ok(Some(Self {
            slots,
            staging: gpu.alloc((swaps() * max_expert) as u64, Mem::Host)?,
            moe: [k(Fmt::Q4K)?, k(Fmt::Q6K)?],
            combine: gpu.kernel("moe_combine", spv!("combine"), 3, &[used as u32])?,
            ids: gpu.alloc((n_tok * used * 4) as u64, Mem::Host)?,
            w: gpu.alloc((n_tok * used * 4) as u64, Mem::Host)?,
            gx: dev(ld, n_tok * used * ff)?,
            ux: dev(ld, n_tok * used * ff)?,
            mx: dev(ld, n_tok * used * ff)?,
            ox: dev(ld, n_tok * used * e)?,
            sum: dev(ld, n_tok * e)?,
            layers,
            hits: 0,
            routed: 0,
            staging_job: None,
        }))
    }

    pub fn bytes(&self) -> u64 {
        self.layers.iter().map(|l| l.bufs.iter().map(|b| b.size).sum::<u64>()).sum()
    }

    pub fn note(&mut self, il: usize, sel: &[(usize, f32)]) {
        let l = &mut self.layers[il];
        for &(x, _) in sel {
            l.score[x] += 1.0;
        }
    }

    pub fn decay(&mut self, n_tok: usize) {
        let f = DECAY.powi(n_tok as i32);
        for l in &mut self.layers {
            l.score.iter_mut().for_each(|s| *s *= f);
        }
    }

    /// Split token `t`'s experts into cached ones (written to its row of
    /// `ids` / `w`, padded with NONE and weight 0, which the kernels skip)
    /// and the rest, returned for the CPU.
    pub fn split(&mut self, il: usize, t: usize, sel: &[(usize, f32)]) -> Vec<(usize, f32)> {
        let l = &self.layers[il];
        let ids = unsafe { std::slice::from_raw_parts_mut((self.ids.ptr as *mut u32).add(t * sel.len()), sel.len()) };
        let w = unsafe { std::slice::from_raw_parts_mut((self.w.ptr as *mut f32).add(t * sel.len()), sel.len()) };
        ids.fill(NONE);
        w.fill(0.0);
        let mut cpu = Vec::with_capacity(sel.len());
        let mut k = 0;
        for &(x, wt) in sel {
            match l.slot_of[x] {
                NONE => cpu.push((x, wt)),
                s => {
                    ids[k] = s;
                    w[k] = wt;
                    k += 1;
                }
            }
        }
        self.hits += k as u64;
        self.routed += sel.len() as u64;
        cpu
    }

    /// Copies staged for layer `il`, to record before its experts are used.
    pub fn record_pending(&mut self, r: &mut Rec, il: usize) {
        let l = &mut self.layers[il];
        for (off, m, slot) in l.pending.drain(..) {
            let len = l.bytes[m] as u64;
            r.copy(self.staging.at(off), l.bufs[m].at(slot as u64 * len), len);
        }
    }

    /// Hand over the slots of a finished background batch: the copies are
    /// recorded before each layer's next use. Call at the start of an evaluation.
    pub fn collect(&mut self) {
        if !self.staging_job.as_ref().is_some_and(|(_, h)| h.is_finished()) {
            return;
        }
        let (swaps, h) = self.staging_job.take().unwrap();
        h.join().expect("expert repack thread");
        for (il, x, s, offs) in swaps {
            let l = &mut self.layers[il];
            if l.holds[s] != NONE {
                l.slot_of[l.holds[s] as usize] = NONE;
            }
            l.holds[s] = x as u32;
            l.slot_of[x] = s as u32;
            for (m, &off) in offs.iter().enumerate() {
                l.pending.push((off, m, s));
            }
        }
    }

    /// Choose up to `swaps()` experts whose recent use beats a slot holder's and
    /// start repacking them in the background. Call at the end of an evaluation.
    pub fn refresh(&mut self, g: &Gguf, experts: &[[TensorInfo; 3]]) {
        if self.staging_job.is_some() || self.layers.iter().any(|l| !l.pending.is_empty()) {
            return; // staging is in use
        }
        let mut cands: Vec<(f32, usize, usize, usize)> = vec![];
        for (il, l) in self.layers.iter().enumerate() {
            let mut out: Vec<usize> = (0..l.score.len()).filter(|&x| l.slot_of[x] == NONE && l.score[x] >= MARGIN).collect();
            out.sort_unstable_by(|&a, &b| l.score[b].total_cmp(&l.score[a]));
            let mut held: Vec<(f32, usize)> = (0..self.slots).map(|s| (if l.holds[s] == NONE { -1.0 } else { l.score[l.holds[s] as usize] }, s)).collect();
            held.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            for (&x, &(sc, s)) in out.iter().zip(&held) {
                let gain = l.score[x] - sc;
                if gain < MARGIN {
                    break;
                }
                cands.push((gain, il, x, s));
            }
        }
        cands.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        cands.truncate(swaps());
        if cands.is_empty() {
            return;
        }
        let mut off = 0u64;
        let mut jobs = vec![];
        let mut swaps = vec![];
        for &(_, il, x, s) in &cands {
            let l = &self.layers[il];
            let mut offs = [0u64; 3];
            for m in 0..3 {
                let t = &experts[il][m];
                let per = t.n_bytes() / t.dims[2] as usize;
                let src = &g.data(t)[x * per..(x + 1) * per];
                jobs.push(Job { src: src.as_ptr(), len: per, dst: unsafe { self.staging.ptr.add(off as usize) }, fmt: l.fmt[m], rows: t.dims[1] as usize, cols: t.dims[0] as usize });
                offs[m] = off;
                off += l.bytes[m] as u64;
            }
            swaps.push((il, x, s, offs));
        }
        let h = std::thread::spawn(move || {
            let mut buf = vec![];
            for j in jobs {
                // SAFETY: see `Job`; each job owns its staging range
                let src = unsafe { std::slice::from_raw_parts(j.src, j.len) };
                buf.resize(repack::packed_bytes(j.fmt, j.rows, j.cols), 0);
                repack::repack_serial(j.fmt, j.rows, j.cols, src, &mut buf);
                // staging is write-combined: one sequential copy
                unsafe { std::ptr::copy_nonoverlapping(buf.as_ptr(), j.dst, buf.len()) };
            }
        });
        self.staging_job = Some((swaps, h));
    }
}

impl ExpertCache {
    /// Wait for the repack thread (it must not outlive the model's memory).
    pub fn join(&mut self) {
        if let Some((_, h)) = self.staging_job.take() {
            let _ = h.join();
        }
    }
}

impl Drop for ExpertCache {
    fn drop(&mut self) {
        self.join();
    }
}
