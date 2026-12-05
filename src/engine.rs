//! Prompt -> streamed text, shared by the CLI and the HTTP server.

use crate::arch::Ffn;
use crate::model::Model;
use crate::sampler::{Params, Sampler};
use crate::tokenizer::{Tokenizer, Utf8Stream};
use anyhow::{ensure, Result};
use rayon::prelude::*;
use std::collections::VecDeque;
use std::time::{Duration, Instant};

pub struct Engine {
    pub model: Model,
    pub tok: Tokenizer,
}

#[derive(Debug, Clone, Default)]
pub struct Request {
    pub tokens: Vec<u32>,
    pub params: Params,
    /// None = until a stop token or the context is full.
    pub max_tokens: Option<usize>,
    pub stop: Vec<String>,
}

#[derive(Debug)]
pub struct Stats {
    pub prompt_tokens: usize,
    /// prompt tokens served from the KV cache
    pub cached_tokens: usize,
    pub prompt_time: Duration,
    pub gen_tokens: usize,
    pub gen_time: Duration,
    /// "stop" or "length"
    pub done_reason: &'static str,
}

/// One generation past its prompt: sampling state and the text not yet sent.
struct Stream {
    req: Request,
    sampler: Sampler,
    seen: Vec<u32>,
    utf8: Utf8Stream,
    pending: String,
    count: usize,
    reason: &'static str,
    cancelled: bool,
    cached: usize,
    prompt_time: Duration,
    t1: Instant,
}

impl Stream {
    fn new(req: Request, cached: usize, prompt_time: Duration) -> Self {
        let sampler = Sampler::new(req.params.clone());
        let seen = req.tokens.clone();
        Self { req, sampler, seen, utf8: Utf8Stream::default(), pending: String::new(), count: 0, reason: "length", cancelled: false, cached, prompt_time, t1: Instant::now() }
    }

    fn max(&self) -> usize {
        self.req.max_tokens.unwrap_or(usize::MAX)
    }

    /// Take sampled token `next`; returns whether it must be evaluated for
    /// another one (false: a stop, the token limit, or cancelled).
    fn accept(&mut self, tok: &Tokenizer, next: u32, emit: &mut dyn FnMut(&str) -> bool) -> bool {
        self.count += 1;
        if tok.stop.contains(&next) {
            self.reason = "stop";
            return false;
        }
        self.seen.push(next);
        self.pending.push_str(&self.utf8.push(&tok.token_bytes(next)));

        // Cut at a stop string; hold back a tail that may still become one.
        let stop = &self.req.stop;
        if let Some(at) = stop.iter().filter(|s| !s.is_empty()).filter_map(|s| self.pending.find(s.as_str())).min() {
            self.pending.truncate(at);
            self.reason = "stop";
            return false;
        }
        let hold = stop
            .iter()
            .flat_map(|s| s.char_indices().skip(1).map(|(i, _)| &s[..i]))
            .filter(|prefix| self.pending.ends_with(prefix))
            .map(str::len)
            .max()
            .unwrap_or(0);
        let ready = self.pending.len() - hold;
        if ready > 0 {
            let chunk: String = self.pending.drain(..ready).collect();
            if !emit(&chunk) {
                self.cancelled = true;
                return false;
            }
        }
        self.count < self.max()
    }

    /// Send what is held back and report.
    fn finish(mut self, emit: &mut dyn FnMut(&str) -> bool) -> Stats {
        if !self.cancelled {
            if self.reason == "length" {
                self.pending.push_str(&self.utf8.finish());
            }
            if !self.pending.is_empty() {
                emit(&self.pending);
            }
        }
        Stats {
            prompt_tokens: self.req.tokens.len(),
            cached_tokens: self.cached,
            prompt_time: self.prompt_time,
            gen_tokens: self.count,
            gen_time: self.t1.elapsed(),
            done_reason: self.reason,
        }
    }
}

/// A request for `serve_batch`.
pub struct Job {
    pub req: Request,
    /// receives text as it is produced; returning false cancels
    pub emit: Box<dyn FnMut(&str) -> bool + Send>,
    pub done: Box<dyn FnOnce(Result<Stats>) + Send>,
}

/// A job decoding in a sequence slot; `next` is its token still to evaluate.
/// It owns cache positions `base..end` until it ends.
struct Active {
    slot: usize,
    base: usize,
    end: usize,
    st: Stream,
    job: Job,
    next: u32,
}

impl Active {
    fn done(mut self) {
        let stats = self.st.finish(&mut *self.job.emit);
        (self.job.done)(Ok(stats));
    }
}

/// Cache positions a request needs to get everything it would get alone:
/// its prompt plus one per generated token but the last, or the whole context
/// when it sets no limit.
fn need(m: &Model, req: &Request) -> usize {
    let p = req.tokens.len();
    req.max_tokens.map_or(m.seq_limit, |n| (p + n.saturating_sub(1)).max(p).min(m.seq_limit))
}

/// Whether positions `base..base + n` are free beside the `busy` (slot,
/// base, end) reservations; each of those holds whole 64-position tiles.
fn fits(n_ctx: usize, base: usize, n: usize, busy: &[(usize, usize, usize)]) -> bool {
    base + n <= n_ctx && busy.iter().all(|&(_, lo, hi)| base + n <= lo || base >= hi.next_multiple_of(64))
}

/// The lowest 64-aligned base where `n` positions are free.
fn first_fit(n_ctx: usize, n: usize, busy: &[(usize, usize, usize)]) -> Option<usize> {
    let mut starts: Vec<usize> = std::iter::once(0).chain(busy.iter().map(|b| b.2.next_multiple_of(64))).collect();
    starts.sort_unstable();
    starts.into_iter().find(|&b| fits(n_ctx, b, n, busy))
}

/// Decode steps until `a` ends at the latest (its reservation is full).
fn steps_left(m: &Model, a: &Active) -> usize {
    (a.end - a.base).saturating_sub(m.slot_history(a.slot).len())
}

impl Engine {
    /// `emit` receives text as it is produced; returning false cancels.
    pub fn generate(&mut self, req: &Request, emit: &mut dyn FnMut(&str) -> bool) -> Result<Stats> {
        let prompt = &req.tokens;
        ensure!(!prompt.is_empty(), "empty prompt");
        ensure!(
            prompt.len() < self.model.seq_limit,
            "prompt is {} tokens but the context holds {} (raise --ctx)",
            prompt.len(),
            self.model.seq_limit
        );
        // Reuse the longest cached prefix; at least one token must be evaluated.
        let cached = self.model.reuse(prompt, prompt.len() - 1)?;
        let t0 = Instant::now();
        let logits = self.model.eval_prompt(0, prompt, cached)?;
        let mut st = Stream::new(req.clone(), cached, t0.elapsed());
        if st.max() > 0 {
            let scale = self.model.logit_mul();
            let mut next = st.sampler.sample(&logits, 1.0, &st.seen);
            // later tokens are sampled straight from the readback
            while st.accept(&self.tok, next, emit) && self.model.n_past() < self.model.seq_limit {
                next = st.sampler.sample(self.model.eval_raw(&[next])?, scale, &st.seen);
            }
        }
        Ok(st.finish(emit))
    }

    /// Run generations side by side until none is left: each new job
    /// reserves the cache positions it needs (`need`), its prompt is
    /// evaluated on its own, then it joins the decode batch, whose streams
    /// evaluate one token each per step, as one batch. `poll` hands over
    /// newly arrived jobs; `idle` says nothing is running, and an empty answer
    /// then ends the call.
    ///
    /// Jobs start in order. When the first waiting one does not fit, a later
    /// one may start only if it is sure to end (by its token limit) before the
    /// first could start anyway, so it never delays it.
    pub fn serve_batch(&mut self, poll: &mut dyn FnMut(&Engine, bool) -> Vec<Job>) {
        let mut waiting: VecDeque<Job> = VecDeque::new();
        let mut active: Vec<Active> = Vec::new();
        loop {
            waiting.extend(poll(self, active.is_empty() && waiting.is_empty()));
            if active.is_empty() && waiting.is_empty() {
                return;
            }
            self.admit(&mut waiting, &mut active);
            // a stream stops where its reservation ends
            let (full, go): (Vec<_>, Vec<_>) = active.drain(..).partition(|a| steps_left(&self.model, a) == 0);
            full.into_iter().for_each(Active::done);
            active = go;
            if active.is_empty() {
                continue;
            }
            let picks = match self.step(&mut active) {
                Ok(p) => p,
                Err(e) => {
                    for a in active.drain(..) {
                        (a.job.done)(Err(anyhow::anyhow!("{e:#}")));
                    }
                    continue;
                }
            };
            let mut keep = Vec::with_capacity(active.len());
            for (mut a, next) in active.drain(..).zip(picks) {
                if a.st.accept(&self.tok, next, &mut *a.job.emit) {
                    a.next = next;
                    keep.push(a);
                } else {
                    a.done();
                }
            }
            active = keep;
        }
    }

    /// Start the waiting jobs that may start (see `serve_batch`).
    fn admit(&mut self, waiting: &mut VecDeque<Job>, active: &mut Vec<Active>) {
        while let Some(job) = waiting.front() {
            let n = need(&self.model, &job.req);
            let Some(at) = self.place(&job.req.tokens, n, active.iter().map(|a| (a.slot, a.base, a.end))) else { break };
            let job = waiting.pop_front().expect("front");
            if let Some(a) = self.start(at, n, job) {
                active.push(a);
            }
        }
        let Some(head) = waiting.front() else { return };
        // the soonest step the head fits if every stream runs to its limit
        let head_need = need(&self.model, &head.req);
        let mut ends: Vec<usize> = active.iter().map(|a| steps_left(&self.model, a)).collect();
        ends.sort_unstable();
        ends.dedup();
        let Some(by) = ends.into_iter().find(|&t| {
            let left = active.iter().filter(|a| steps_left(&self.model, a) > t).map(|a| (a.slot, a.base, a.end));
            self.place(&head.req.tokens, head_need, left).is_some()
        }) else {
            return;
        };
        let mut i = 1;
        while i < waiting.len() {
            let req = &waiting[i].req;
            let n = need(&self.model, req);
            // steps it may run: until its reservation is full
            if n.saturating_sub(req.tokens.len()) <= by
                && let Some(at) = self.place(&req.tokens, n, active.iter().map(|a| (a.slot, a.base, a.end)))
            {
                let job = waiting.remove(i).expect("index");
                if let Some(a) = self.start(at, n, job) {
                    active.push(a);
                }
            } else {
                i += 1;
            }
        }
    }

    /// Where a prompt needing `n` positions can go beside the `busy` (slot,
    /// base, end) reservations: (slot, base). In place at a free slot whose
    /// cache already holds a useful part of it, else at the lowest free
    /// position (slot 0 there if that is 0).
    fn place(&self, prompt: &[u32], n: usize, busy: impl Iterator<Item = (usize, usize, usize)>) -> Option<(usize, usize)> {
        let m = &self.model;
        let busy: Vec<(usize, usize, usize)> = busy.collect();
        let free_slot = |s: usize| !busy.iter().any(|b| b.0 == s);
        let fits = |base: usize| fits(m.n_ctx, base, n, &busy);
        const USEFUL: usize = 16;
        let live = (0..m.n_slots)
            .filter(|&s| free_slot(s) && fits(m.slot_base(s)))
            .map(|s| (m.live_prefix(s, prompt, prompt.len().saturating_sub(1)), s))
            .filter(|x| x.0 >= USEFUL)
            .max_by_key(|&(c, s)| (c, s == 0, usize::MAX - s));
        if let Some((_, s)) = live {
            return Some((s, m.slot_base(s)));
        }
        let base = first_fit(m.n_ctx, n, &busy)?;
        if base == 0 {
            return free_slot(0).then_some((0, 0));
        }
        // a side slot: one already there, else the one holding least
        (1..m.n_slots).filter(|&s| free_slot(s)).min_by_key(|&s| (m.slot_base(s) != base, m.slot_history(s).len())).map(|s| (s, base))
    }

    /// Whether `n` streams decode faster as one batch than one by one. A
    /// mixture of experts on the GPU gains nothing at 2 (each token reads its
    /// own experts); Qwen 4's dense GPU part is shared, so it gains at 2.
    fn batch_pays(&self, n: usize) -> bool {
        !matches!(self.model.hp.ffn, Ffn::Experts { .. }) || n >= 3 || self.model.hp.family == crate::arch::Family::Qwen4
    }

    /// Evaluate every stream's next token and sample the one after it.
    fn step(&mut self, active: &mut [Active]) -> Result<Vec<u32>> {
        if active.len() == 1 || !self.batch_pays(active.len()) {
            let mut picks = Vec::with_capacity(active.len());
            for a in active.iter_mut() {
                let pick = if a.slot == 0 {
                    // exactly the single-stream path
                    let scale = self.model.logit_mul();
                    let raw = self.model.eval_raw(&[a.next])?;
                    a.st.sampler.sample(raw, scale, &a.st.seen)
                } else {
                    self.model.eval_step(&[(a.slot, a.next)])?;
                    let (raw, scale) = self.model.step_logits(1);
                    a.st.sampler.sample(raw, scale, &a.st.seen)
                };
                picks.push(pick);
            }
            return Ok(picks);
        }
        let items: Vec<(usize, u32)> = active.iter().map(|a| (a.slot, a.next)).collect();
        self.model.eval_step(&items)?;
        let (raw, scale) = self.model.step_logits(items.len());
        let v = self.model.hp.n_vocab;
        Ok(active
            .par_iter_mut()
            .enumerate()
            .map(|(i, a)| {
a.st.sampler.sample(&raw[i * v..(i + 1) * v], scale, &a.st.seen)
            })
            .collect())
    }

    /// Place a job at `(slot, base)` with `n` positions, evaluate its prompt
    /// and take its first token; None when it is already done.
    fn start(&mut self, (slot, base): (usize, usize), n: usize, mut job: Job) -> Option<Active> {
        let prompt = &job.req.tokens;
        let res = (|| -> Result<(usize, Vec<f32>, Duration)> {
            ensure!(!prompt.is_empty(), "empty prompt");
            self.model.place_slot(slot, base, base + n)?;
            let cached = self.model.reuse_slot(slot, prompt, prompt.len() - 1)?;
            let t0 = Instant::now();
            let logits = self.model.eval_prompt(slot, prompt, cached)?;
            Ok((cached, logits, t0.elapsed()))
        })();
        let (cached, logits, prompt_time) = match res {
            Ok(x) => x,
            Err(e) => {
                (job.done)(Err(e));
                return None;
            }
        };
        let mut st = Stream::new(std::mem::take(&mut job.req), cached, prompt_time);
        let mut next = None;
        if st.max() > 0 {
            let t = st.sampler.sample(&logits, 1.0, &st.seen);
            next = st.accept(&self.tok, t, &mut *job.emit).then_some(t);
        }
        let a = Active { slot, base, end: base + n, st, job, next: next.unwrap_or(0) };
        if next.is_none() {
            a.done();
            return None;
        }
        Some(a)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_fit_reservations() {
        // empty cache: from 0, the whole context at most
        assert_eq!(first_fit(8192, 8192, &[]), Some(0));
        assert_eq!(first_fit(8192, 8193, &[]), None);
        // after a stream at 0..1570: the next tile
        let busy = [(0, 0, 1570)];
        assert_eq!(first_fit(8192, 430, &busy), Some(1600));
        // a hole below a later reservation is used when big enough
        let busy = [(1, 1024, 2000), (2, 2048, 8000)];
        assert_eq!(first_fit(8192, 1024, &busy), Some(0));
        assert_eq!(first_fit(8192, 1025, &busy), None);
        assert_eq!(first_fit(8192, 192, &busy), Some(0));
        let busy = [(0, 0, 100), (1, 1024, 2000)];
        assert_eq!(first_fit(8192, 896, &busy), Some(128));
        assert_eq!(first_fit(8192, 897, &busy), Some(2048));
        // never past the end
        assert_eq!(first_fit(4096, 2100, &[(0, 0, 2000)]), None);
    }
}
