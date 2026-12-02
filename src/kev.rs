//! Kev's record encoding and pointer head, for the Ollama `kev` GGUFs
//! (`qwen35.decision.type = kev`).
//!
//! ```text
//!   <|fim_prefix|> state
//!   <|fim_middle|> instructions <|box_start|> option <|box_end|> ... <|fim_suffix|>
//! ```
//!
//! One pass per question. The head `cls.output` (hidden -> 2*dp, with bias)
//! holds two projections: rows `0..dp` are Q, applied to the hidden state at
//! the final `<|fim_suffix|>`; rows `dp..2dp` are K, applied to the hidden
//! state at each option's `<|box_end|>`. An option's logit is
//! `(K h_opt . Q h_decide) / sqrt(dp) / T`.

use crate::engine::Engine;
use crate::repack::dequantize_row;
use anyhow::{ensure, Context, Result};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

pub struct Kev {
    /// (2*dp) x n_embd, row-major
    w: Vec<f32>,
    b: Vec<f32>,
    dp: usize,
    n_embd: usize,
    /// choice, score, noul
    temp: [f32; 3],
    decide: u32,
    box_end: u32,
}

/// The head of the resident model, if it is a kev (read once per model name).
pub fn of(engine: &Engine, name: &str) -> Result<Option<Arc<Kev>>> {
    static CACHE: OnceLock<Mutex<HashMap<String, Option<Arc<Kev>>>>> = OnceLock::new();
    let mut c = CACHE.get_or_init(Default::default).lock().unwrap();
    if let Some(k) = c.get(name) {
        return Ok(k.clone());
    }
    let k = load(engine)?.map(Arc::new);
    c.insert(name.to_string(), k.clone());
    Ok(k)
}

fn load(engine: &Engine) -> Result<Option<Kev>> {
    let g = &engine.model.gguf;
    let arch = g.s("general.architecture").unwrap_or("");
    if g.s(&format!("{arch}.decision.type")) != Some("kev") {
        return Ok(None);
    }
    let t = g.tensor("cls.output.weight").context("kev GGUF without cls.output.weight")?;
    let (cols, rows) = (t.dims[0] as usize, t.dims[1] as usize);
    ensure!(rows % 2 == 0 && cols == engine.model.hp.n_embd, "cls.output.weight is {cols}x{rows}");
    let (be, bb) = t.ty.block();
    let rb = cols / be * bb;
    let data = g.data(t);
    let mut w = vec![0f32; rows * cols];
    for r in 0..rows {
        dequantize_row(t.ty, &data[r * rb..(r + 1) * rb], &mut w[r * cols..(r + 1) * cols])?;
    }
    let bt = g.tensor("cls.output.bias").context("kev GGUF without cls.output.bias")?;
    let mut b = vec![0f32; rows];
    dequantize_row(bt.ty, g.data(bt), &mut b)?;
    let temp = |k: &str| g.f(&format!("{arch}.decision.temperature.{k}")).unwrap_or(1.0);
    let id = |s: &str| engine.tok.encode(s, true).ok().filter(|t| t.len() == 1).map(|t| t[0]).with_context(|| format!("{s} is not one token"));
    Ok(Some(Kev {
        w,
        b,
        dp: rows / 2,
        n_embd: cols,
        temp: [temp("choice"), temp("score"), temp("noul")],
        decide: id("<|fim_suffix|>")?,
        box_end: id("<|box_end|>")?,
    }))
}

fn sanitize(s: &str) -> String {
    s.replace("<|", "<\u{a6}").replace("|>", "\u{a6}>")
}

/// Kev's `render`: strings as they are, objects as `key: value` lines, arrays
/// as `- item` lines, nested with two-space indents.
pub fn render(v: &Value) -> String {
    render_at(v, 0)
}

fn scalar(v: &Value) -> String {
    match v {
        Value::Null => String::new(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => s.clone(),
        other => render_at(other, 0),
    }
}

fn render_at(v: &Value, indent: usize) -> String {
    let pad = "  ".repeat(indent);
    match v {
        Value::Array(a) => a.iter().map(|x| format!("{pad}- {}", render_at(x, indent + 1).trim_start())).collect::<Vec<_>>().join("\n"),
        Value::Object(m) => m
            .iter()
            .map(|(k, x)| match x {
                Value::Array(_) | Value::Object(_) => format!("{pad}{k}:\n{}", render_at(x, indent + 1)),
                _ => format!("{pad}{k}: {}", scalar(x)),
            })
            .collect::<Vec<_>>()
            .join("\n"),
        other => scalar(other),
    }
}

/// The record text for one question: `options` are each option's display text.
pub fn record(state: &Value, instructions: &str, options: &[String]) -> String {
    let mut s = format!("<|fim_prefix|>{}<|fim_middle|>{}", sanitize(&render(state)), sanitize(instructions.trim()));
    for o in options {
        s.push_str("<|box_start|>");
        s.push_str(&sanitize(o));
        s.push_str("<|box_end|>");
    }
    s.push_str("<|fim_suffix|>");
    s
}

impl Kev {
    /// Logits of the options of one question. `kind`: 0 choice, 1 score, 2 noul.
    /// Returns (logits, tokens evaluated).
    pub fn scores(&self, engine: &mut Engine, state: &Value, instructions: &str, options: &[String], kind: usize) -> Result<(Vec<f64>, usize)> {
        let tokens = engine.tok.encode(&record(state, instructions, options), true)?;
        ensure!(tokens.len() < engine.model.n_ctx, "prompt is {} tokens but the context holds {} (raise --ctx)", tokens.len(), engine.model.n_ctx);
        let mut rows: Vec<usize> = tokens.iter().enumerate().filter(|(_, t)| **t == self.box_end).map(|(i, _)| i).collect();
        ensure!(rows.len() == options.len(), "expected {} option markers, found {}", options.len(), rows.len());
        ensure!(tokens.last() == Some(&self.decide), "the record does not end in the decision token");
        rows.push(tokens.len() - 1);
        // a recurrent model restarts from zero unless the prompt extends the cache
        let shared = engine.model.history.iter().zip(&tokens).take_while(|(a, b)| a == b).count().min(tokens.len() - 1);
        let mut cached = engine.model.truncate(shared);
        if rows.iter().any(|&r| r < cached) {
            // a marker inside the cached prefix has no hidden state to read back
            cached = engine.model.truncate(0);
        }
        let local: Vec<usize> = rows.iter().map(|r| r - cached).collect();
        let hidden = engine.model.eval_hidden(&tokens[cached..], &local)?;
        let proj = |h: &[f32], base: usize| -> Vec<f32> {
            (0..self.dp)
                .map(|i| {
                    let r = base + i;
                    self.b[r] + self.w[r * self.n_embd..(r + 1) * self.n_embd].iter().zip(h).map(|(a, b)| a * b).sum::<f32>()
                })
                .collect()
        };
        let q = proj(&hidden[options.len()], 0);
        let scale = 1.0 / (self.dp as f64).sqrt() / self.temp[kind] as f64;
        let z = (0..options.len()).map(|k| proj(&hidden[k], self.dp).iter().zip(&q).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() * scale).collect();
        Ok((z, tokens.len()))
    }
}
