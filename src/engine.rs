//! Prompt -> streamed text, shared by the CLI and the HTTP server.

use crate::model::Model;
use crate::sampler::{Params, Sampler};
use crate::tokenizer::{Tokenizer, Utf8Stream};
use anyhow::{ensure, Result};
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
        // Reuse the shared prefix of the cache; at least one token must be evaluated.
        let shared = self
            .model
            .history
            .iter()
            .zip(prompt)
            .take_while(|(a, b)| a == b)
            .count()
            .min(prompt.len() - 1);
        let cached = self.model.truncate(shared);

        let mut sampler = Sampler::new(req.params.clone());
        let t0 = Instant::now();
        let mut logits = self.model.eval(&prompt[cached..])?;
        let prompt_time = t0.elapsed();

        let mut seen = prompt.clone();
        let mut utf8 = Utf8Stream::default();
        let mut pending = String::new();
        let mut count = 0;
        let mut reason = "length";
        let max = req.max_tokens.unwrap_or(usize::MAX);
        let t1 = Instant::now();
        let mut cancelled = false;
        while count < max {
            let next = sampler.sample(&mut logits, &seen);
            count += 1;
            if self.tok.stop.contains(&next) {
                reason = "stop";
                break;
            }
            seen.push(next);
            pending.push_str(&utf8.push(&self.tok.token_bytes(next)));

            // Cut at a stop string; hold back a tail that may still become one.
            if let Some(at) = req.stop.iter().filter(|s| !s.is_empty()).filter_map(|s| pending.find(s.as_str())).min() {
                pending.truncate(at);
                reason = "stop";
                break;
            }
            let hold = req
                .stop
                .iter()
                .flat_map(|s| s.char_indices().skip(1).map(|(i, _)| &s[..i]))
                .filter(|prefix| pending.ends_with(prefix))
                .map(str::len)
                .max()
                .unwrap_or(0);
            let ready = pending.len() - hold;
            if ready > 0 {
                let chunk: String = pending.drain(..ready).collect();
                if !emit(&chunk) {
                    cancelled = true;
                    break;
                }
            }
            if count == max || self.model.n_past() >= self.model.n_ctx {
                break;
            }
            logits = self.model.eval(&[next])?;
        }
        if !cancelled {
            if reason == "length" {
                pending.push_str(&utf8.finish());
            }
            if !pending.is_empty() {
                emit(&pending);
            }
        }
        Ok(Stats {
            prompt_tokens: prompt.len(),
            cached_tokens: cached,
            prompt_time,
            gen_tokens: count,
            gen_time: t1.elapsed(),
            done_reason: reason,
        })
    }
}
