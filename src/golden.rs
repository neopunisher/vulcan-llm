//! Golden logits: a numeric regression check of the whole forward pass.
//!
//! A fixed token sequence is teacher-forced through the model: the first
//! `prefill` tokens as one batched eval (the batch kernels; every position's
//! hidden state is projected by the single-token output matmul), the rest one
//! token per eval (the decode kernels, fused QKV store, flash-decode splits).
//! The file keeps the top-k (token, logit) of every position; a check fails
//! when one of those logits moves by more than the tolerance, or the top-1
//! token changes where the golden's top-2 margin is at least the tolerance.

use crate::engine::Engine;
use crate::{load, ModelArgs};
use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;
use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

/// Default for `--write --tol`. Measured on nine models: repeat runs are bit
/// for bit identical; equivalent paths with other summation orders move dense
/// models' logits by up to 1.9e-2 (Q/K/V summed before the store 7.5e-3, the decode
/// kernels in place of the batch ones 1.9e-2 on Qwen3); deliberate bugs (norm
/// eps, a dropped flash-attention key, a RoPE angle) by 0.12 to 11. Granite MoE
/// is the exception: a reordered sum can flip a near-tied expert choice and
/// move a logit by ~0.35.
pub const DEFAULT_TOL: f32 = 0.03;

#[derive(Deserialize)]
struct Golden {
    model: String,
    #[allow(dead_code)]
    source: String,
    kv: String,
    prefill: usize,
    tol: f32,
    tokens: Vec<u32>,
    /// per position i: the top-k (token, logit) after tokens[..=i], best first
    top: Vec<Vec<(u32, f32)>>,
}

/// Feed `tokens` to a fresh context and hand `f` the logits after every one.
fn teacher_force(e: &mut Engine, tokens: &[u32], prefill: usize, mut f: impl FnMut(usize, &[f32]) -> Result<()>) -> Result<()> {
    ensure!(e.model.n_past() == 0, "context not empty");
    let rows: Vec<usize> = (0..prefill).collect();
    for (i, h) in e.model.eval_hidden(&tokens[..prefill], &rows)?.iter().enumerate() {
        f(i, &e.model.project(h)?)?;
    }
    for (i, &t) in tokens.iter().enumerate().skip(prefill) {
        f(i, &e.model.eval(&[t])?)?;
    }
    Ok(())
}

fn top_k(l: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut v: Vec<(u32, f32)> = l.iter().enumerate().map(|(i, &x)| (i as u32, x)).collect();
    let by = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    v.select_nth_unstable_by(k - 1, by);
    v.truncate(k);
    v.sort_by(by);
    v
}

#[allow(clippy::too_many_arguments)]
pub fn write(m: &ModelArgs, out: &Path, text: &Path, n: usize, prefill: usize, k: usize, tol: f32, source: &str) -> Result<()> {
    let text = std::fs::read_to_string(text).with_context(|| format!("reading {}", text.display()))?;
    let mut e = load(m, 1)?;
    let mut tokens = e.tok.prompt(&text)?;
    ensure!(tokens.len() >= n, "the text has {} tokens, fewer than -n {n}", tokens.len());
    tokens.truncate(n);
    ensure!(n <= e.model.n_ctx, "-n {n} exceeds the context");
    ensure!((1..n).contains(&prefill), "--prefill must be between 1 and n - 1");
    ensure!(k >= 2 && k <= e.model.hp.n_vocab, "--top-k must be at least 2");
    let t0 = Instant::now();
    let mut top = Vec::with_capacity(n);
    teacher_force(&mut e, &tokens, prefill, |i, l| {
        ensure!(l.iter().all(|x| x.is_finite()), "non-finite logit at position {i}");
        top.push(top_k(l, k));
        Ok(())
    })?;
    let secs = t0.elapsed().as_secs_f32();
    let margin = top.iter().map(|t| t[0].1 - t[1].1).fold(f32::INFINITY, f32::min);
    let ties = top.iter().filter(|t| t[0].1 - t[1].1 < tol).count();

    // one position per line keeps the file diffable
    let mut s = String::from("{\n");
    writeln!(s, "  \"model\": {},", j(&e.model.name))?;
    writeln!(s, "  \"source\": {},", j(&source))?;
    writeln!(s, "  \"kv\": {},", j(&m.kv))?;
    writeln!(s, "  \"prefill\": {prefill},")?;
    writeln!(s, "  \"tol\": {},", j(&tol))?;
    writeln!(s, "  \"tokens\": {},", j(&tokens))?;
    s.push_str("  \"top\": [\n");
    for (i, t) in top.iter().enumerate() {
        writeln!(s, "    {}{}", j(t), if i + 1 < top.len() { "," } else { "" })?;
    }
    s.push_str("  ]\n}\n");
    if let Some(dir) = out.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(out, s).with_context(|| format!("writing {}", out.display()))?;
    println!(
        "wrote {}: {} positions ({prefill} prefill, {} decode), top-{k}, tol {tol:.1e}, smallest top-2 margin {margin:.2e}, {ties} near-ties, {secs:.1} s",
        out.display(),
        n,
        n - prefill
    );
    Ok(())
}

pub fn check(m: &ModelArgs, file: &Path, tol: Option<f32>, prefill: Option<usize>) -> Result<()> {
    let g: Golden = serde_json::from_str(&std::fs::read_to_string(file).with_context(|| format!("reading {}", file.display()))?)
        .with_context(|| format!("parsing {}", file.display()))?;
    ensure!(g.top.len() == g.tokens.len() && (1..g.tokens.len()).contains(&g.prefill), "{}: inconsistent golden file", file.display());
    ensure!(g.top.iter().all(|t| t.len() >= 2), "{}: fewer than 2 logits per position", file.display());
    ensure!(m.kv == g.kv, "the golden was written with --kv {}, this run uses --kv {}", g.kv, m.kv);
    let tol = tol.unwrap_or(g.tol);
    let prefill = prefill.unwrap_or(g.prefill);
    ensure!((1..g.tokens.len()).contains(&prefill), "--prefill must be between 1 and {}", g.tokens.len() - 1);
    let mut e = load(m, 1)?;
    if e.model.name != g.model {
        eprintln!("warning: golden is for {}, checking {}", g.model, e.model.name);
    }
    let n = g.tokens.len();
    // per side (prefill, decode): largest |Δlogit| and its position
    let mut worst = [(0f32, 0usize); 2];
    let mut bad: Vec<String> = Vec::new();
    let (mut ties, mut top1_ok) = (0usize, 0usize);
    let t0 = Instant::now();
    teacher_force(&mut e, &g.tokens, prefill, |i, l| {
        let gt = &g.top[i];
        let mut d = 0f32;
        for &(id, v) in gt {
            let x = (l[id as usize] - v).abs();
            d = if x.is_nan() { f32::INFINITY } else { d.max(x) };
        }
        let side = &mut worst[(i >= prefill) as usize];
        if d > side.0 {
            *side = (d, i);
        }
        if d > tol {
            bad.push(format!("position {i}: |Δlogit| {d:.3e} > {tol:.1e}"));
        }
        let arg = l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |x| x.0 as u32);
        if gt[0].1 - gt[1].1 < tol {
            ties += 1;
        } else if arg == gt[0].0 {
            top1_ok += 1;
        } else {
            bad.push(format!("position {i}: top-1 {arg} ({:.4}), golden {} ({:.4}, margin {:.3e})", l[arg as usize], gt[0].0, gt[0].1, gt[0].1 - gt[1].1));
        }
        Ok(())
    })?;
    let secs = t0.elapsed().as_secs_f32();
    let line = format!(
        "{} {}: max |Δlogit| prefill {:.2e} (pos {}), decode {:.2e} (pos {}), tol {tol:.1e}; top-1 {top1_ok}/{} ({ties} near-ties skipped); {secs:.1} s",
        if bad.is_empty() { "PASS" } else { "FAIL" },
        g.model,
        worst[0].0,
        worst[0].1,
        worst[1].0,
        worst[1].1,
        n - ties
    );
    println!("{line}");
    if !bad.is_empty() {
        for b in bad.iter().take(8) {
            eprintln!("  {b}");
        }
        if bad.len() > 8 {
            eprintln!("  ... {} more", bad.len() - 8);
        }
        bail!("golden check failed for {} ({} mismatches)", g.model, bad.len());
    }
    Ok(())
}

fn j<T: serde::Serialize + ?Sized>(v: &T) -> String {
    serde_json::to_string(v).expect("serializable")
}
