//! Prompt -> streamed text, shared by the CLI and the HTTP server.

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
struct Active {
    slot: usize,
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

impl Engine {
    /// `emit` receives text as it is produced; returning false cancels.
    pub fn generate(&mut self, req: &Request, emit: &mut dyn FnMut(&str) -> bool) -> Result<Stats> {
        let prompt = &req.tokens;
        ensure!(!prompt.is_empty(), "empty prompt");
        ensure!(
            prompt.len() < self.model.n_ctx,
            "prompt is {} tokens but the context holds {} (raise --ctx)",
            prompt.len(),
            self.model.n_ctx
        );
        // Reuse the longest cached prefix; at least one token must be evaluated.
        let cached = self.model.reuse(prompt, prompt.len() - 1)?;
        let t0 = Instant::now();
        let mut logits = self.model.eval_prompt(0, prompt, cached)?;
        let mut st = Stream::new(req.clone(), cached, t0.elapsed());
        if st.max() > 0 {
            loop {
                let next = st.sampler.sample(&mut logits, &st.seen);
                if !st.accept(&self.tok, next, emit) || self.model.n_past() >= self.model.n_ctx {
                    break;
                }
                logits = self.model.eval(&[next])?;
            }
        }
        Ok(st.finish(emit))
    }

    /// Run generations side by side until none is left: each new job's prompt
    /// is evaluated on its own in a free sequence slot, then the job joins the
    /// decode batch, whose streams evaluate one token each per step, as one
    /// batch. `poll` hands over newly arrived jobs; `idle` says nothing is
    /// running, and an empty answer then ends the call. Jobs start in order:
    /// one that waits for a slot holds back those behind it.
    pub fn serve_batch(&mut self, poll: &mut dyn FnMut(&Engine, bool) -> Vec<Job>) {
        let mut waiting: VecDeque<Job> = VecDeque::new();
        let mut active: Vec<Active> = Vec::new();
        loop {
            waiting.extend(poll(self, active.is_empty() && waiting.is_empty()));
            if active.is_empty() && waiting.is_empty() {
                return;
            }
            while let Some(slot) = waiting.front().and_then(|j| self.pick_slot(&j.req.tokens, &active)) {
                let job = waiting.pop_front().expect("front");
                if let Some(a) = self.start(slot, job) {
                    active.push(a);
                }
            }
            // a stream stops where the cache it may use ends
            let room: Vec<usize> = active.iter().map(|a| self.room(a.slot, &active)).collect();
            let (full, go): (Vec<_>, Vec<_>) = active.drain(..).zip(room).partition(|(a, room)| self.model.slot_history(a.slot).len() >= *room);
            full.into_iter().for_each(|(a, _)| a.done());
            active = go.into_iter().map(|x| x.0).collect();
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

    /// Evaluate every stream's next token and sample the one after it.
    fn step(&mut self, active: &mut [Active]) -> Result<Vec<u32>> {
        if let [a] = active
            && a.slot == 0
        {
            // alone in slot 0: exactly the single-stream path
            let mut logits = self.model.eval(&[a.next])?;
            return Ok(vec![a.st.sampler.sample(&mut logits, &a.st.seen)]);
        }
        let items: Vec<(usize, u32)> = active.iter().map(|a| (a.slot, a.next)).collect();
        self.model.eval_step(&items)?;
        let (raw, scale) = self.model.step_logits(items.len());
        let v = self.model.hp.n_vocab;
        Ok(active
            .par_iter_mut()
            .enumerate()
            .map(|(i, a)| {
                let mut logits: Vec<f32> = raw[i * v..(i + 1) * v].iter().map(|&l| l * scale).collect();
                a.st.sampler.sample(&mut logits, &a.st.seen)
            })
            .collect())
    }

    /// Positions slot `s` may fill while `active` run: slot 0 stops below the
    /// side slots in use.
    fn room(&self, s: usize, active: &[Active]) -> usize {
        let m = &self.model;
        if s > 0 {
            return m.slot_cap(s);
        }
        active.iter().filter(|a| a.slot > 0).map(|a| m.slot_base(a.slot)).min().unwrap_or(m.n_ctx)
    }

    /// A free slot for `prompt`, if one has room for it and a token more: the
    /// one already holding the longest part of it, slot 0 on a tie.
    fn pick_slot(&self, prompt: &[u32], active: &[Active]) -> Option<usize> {
        let m = &self.model;
        let busy = |s: usize| active.iter().any(|a| a.slot == s);
        let slot0 = active.iter().find(|a| a.slot == 0).map(|_| m.slot_history(0).len());
        (0..m.n_slots)
            .filter(|&s| !busy(s))
            .filter(|&s| match s {
                0 => prompt.len() < self.room(0, active),
                // a side slot must not hold positions slot 0 is using
                _ => prompt.len() < m.slot_cap(s) && slot0.is_none_or(|n| n <= m.slot_base(s)),
            })
            .max_by_key(|&s| (m.slot_history(s).iter().zip(prompt).take_while(|(a, b)| a == b).count(), s == 0, usize::MAX - s))
    }

    /// Evaluate a job's prompt in `slot` and take its first token; None when
    /// it is already done.
    fn start(&mut self, slot: usize, mut job: Job) -> Option<Active> {
        let prompt = &job.req.tokens;
        let res = (|| -> Result<(usize, Vec<f32>, Duration)> {
            ensure!(!prompt.is_empty(), "empty prompt");
            let cached = self.model.reuse_slot(slot, prompt, prompt.len() - 1)?;
            let t0 = Instant::now();
            let logits = self.model.eval_prompt(slot, prompt, cached)?;
            Ok((cached, logits, t0.elapsed()))
        })();
        let (cached, mut logits, prompt_time) = match res {
            Ok(x) => x,
            Err(e) => {
                (job.done)(Err(e));
                return None;
            }
        };
        let mut st = Stream::new(std::mem::take(&mut job.req), cached, prompt_time);
        let mut next = None;
        if st.max() > 0 {
            let t = st.sampler.sample(&mut logits, &st.seen);
            next = st.accept(&self.tok, t, &mut *job.emit).then_some(t);
        }
        let a = Active { slot, st, job, next: next.unwrap_or(0) };
        if next.is_none() {
            a.done();
            return None;
        }
        Some(a)
    }
}
