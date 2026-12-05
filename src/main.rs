mod arch;
mod cpu;
mod decide;
mod engine;
mod gguf;
mod golden;
mod kev;
mod lfm2;
mod model;
mod moe_cpu;
mod qwen35;
mod repack;
mod requant;
mod sampler;
mod server;
mod tokenizer;
mod vk;

use anyhow::{bail, ensure, Context, Result};
use clap::{Args, Parser, Subcommand};
use engine::{Engine, Request, Stats};
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;
use tokenizer::{Message, Tokenizer};

const DEFAULT_MODELS: &str = "/mnt/seagate/Code/models";

/// LLM inference on a Radeon R9 380 with hand-written Vulkan kernels.
#[derive(Parser)]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Args)]
struct ModelArgs {
    /// GGUF path, or part of a file name in $VULCAN_MODELS
    model: String,
    /// Context length in tokens
    #[arg(short, long, default_value_t = 2048)]
    ctx: usize,
    /// Cap VRAM use (MiB); the rest of the model spills to system RAM
    #[arg(long)]
    vram_limit: Option<u64>,
    /// Don't run any of the model on the CPU, even when it does not fit in VRAM
    #[arg(long)]
    gpu_only: bool,
    /// System RAM (MiB) for saved KV-cache prefixes that later prompts can restore; 0 = off
    #[arg(long, default_value_t = 512)]
    prefix_cache: u64,
    /// KV cache precision: f16, or q8 (8-bit, about half the memory)
    #[arg(long, default_value = "f16", value_parser = ["f16", "q8"])]
    kv: String,
}

#[derive(Args)]
struct SampleArgs {
    /// 0 = greedy
    #[arg(long, default_value_t = 0.8)]
    temp: f32,
    #[arg(long, default_value_t = 40)]
    top_k: usize,
    #[arg(long, default_value_t = 0.95)]
    top_p: f32,
    #[arg(long, default_value_t = 0.05)]
    min_p: f32,
    #[arg(long, default_value_t = 1.0)]
    repeat_penalty: f32,
    #[arg(long)]
    seed: Option<u64>,
}

impl SampleArgs {
    fn params(&self) -> sampler::Params {
        sampler::Params {
            temperature: self.temp,
            top_k: self.top_k,
            top_p: self.top_p,
            min_p: self.min_p,
            repeat_penalty: self.repeat_penalty,
            seed: self.seed,
            ..Default::default()
        }
    }
}

#[derive(Subcommand)]
enum Cmd {
    /// One prompt, or an interactive chat when no prompt is given
    Run {
        #[command(flatten)]
        m: ModelArgs,
        prompt: Option<String>,
        /// Plain completion: no chat template
        #[arg(long)]
        raw: bool,
        /// Maximum tokens to generate
        #[arg(short)]
        n: Option<usize>,
        #[command(flatten)]
        s: SampleArgs,
    },
    /// HTTP API: Ollama-style /api/* and OpenAI-style /v1/chat/completions
    Serve {
        #[command(flatten)]
        m: ModelArgs,
        #[arg(long, default_value = "127.0.0.1:11434")]
        addr: String,
        /// Model name reported on /v1 (like llama-server's --alias)
        #[arg(long)]
        alias: Option<String>,
        /// Most requests decoded together as one batch (each also needs room
        /// in the context for its prompt and max_tokens)
        #[arg(long, default_value_t = 8)]
        parallel: usize,
    },
    /// Measure prompt and generation speed
    Bench {
        #[command(flatten)]
        m: ModelArgs,
        #[arg(short, long, default_value_t = 512)]
        prompt_tokens: usize,
        #[arg(short, default_value_t = 128)]
        n: usize,
        /// Per-kernel GPU time
        #[arg(long)]
        profile: bool,
    },
    /// Check GPU matrix kernels against a CPU reference
    Selftest {
        #[command(flatten)]
        m: ModelArgs,
    },
    /// Bandwidth of the single-token matmul per matrix and slice count
    Matbench {
        #[command(flatten)]
        m: ModelArgs,
        /// Time the batched (prefill) kernel instead
        #[arg(long)]
        batch: bool,
        /// Tokens per batch for --batch
        #[arg(long, default_value_t = model::N_BATCH)]
        nt: usize,
    },
    /// Rewrite a GGUF with its 2-D Q4_K / Q6_K / Q4_0 matrices as Q8_0 (for testing the Q8_0 kernel)
    Requant { input: PathBuf, output: PathBuf },
    /// Print token ids
    Tokenize { model: String, text: String },
    /// Teacher-forced top-5 log-probabilities after the prompt and after each
    /// forced token, one JSON line per step (for comparing against llama.cpp)
    #[command(hide = true)]
    Logprobs {
        #[command(flatten)]
        m: ModelArgs,
        prompt: String,
        /// comma-separated token ids to feed after the prompt
        #[arg(long, default_value = "")]
        force: String,
        /// decode the forced tokens in N identical streams as one batch
        /// (eval_step), reporting the first: checks the batched decode path
        #[arg(long, default_value_t = 1)]
        streams: usize,
    },
    /// Greedy decode of several prompts as one batch (eval_step), against each
    /// prompt decoded alone; prints agreement and step speed
    #[command(hide = true)]
    Batchtest {
        #[command(flatten)]
        m: ModelArgs,
        /// stream counts to test
        #[arg(long, value_delimiter = ',', default_value = "1,2,4,8")]
        streams: Vec<usize>,
        #[arg(short, default_value_t = 64)]
        n: usize,
    },
    /// Compile the matmul kernels only (for RADV_DEBUG=shaders)
    #[command(hide = true)]
    CompileMatmuls,
    /// Time the CPU routed-expert FFN over every layer (no GPU)
    #[command(hide = true)]
    ExpBench {
        model: String,
        #[arg(long, default_value_t = 1)]
        tokens: usize,
        #[arg(long, default_value_t = 20)]
        iters: usize,
        /// route only to the first N experts of each layer (a cached working set)
        #[arg(long, default_value_t = usize::MAX)]
        hot: usize,
    },
    /// Teacher-forced next-token agreement and KL of the q8 KV cache against f16, over a text file
    KvCmp {
        #[command(flatten)]
        m: ModelArgs,
        file: PathBuf,
        /// tokens of the file to evaluate
        #[arg(short, default_value_t = 512)]
        n: usize,
    },
    /// Golden logits: record (--write) or check (--check) the top-k logits of a
    /// fixed teacher-forced token sequence, half batched prefill, half 1-token decode
    Golden {
        #[command(flatten)]
        m: ModelArgs,
        /// Write a new golden file
        #[arg(long, conflicts_with = "check", required_unless_present = "check")]
        write: Option<PathBuf>,
        /// Check against a golden file; fails on a logit or top-1 mismatch
        #[arg(long)]
        check: Option<PathBuf>,
        /// Text to tokenize (--write only)
        #[arg(long, default_value = "tests/golden/passage.txt")]
        text: PathBuf,
        /// Tokens to evaluate (--write only)
        #[arg(short, default_value_t = 256)]
        n: usize,
        /// Leading tokens evaluated as one batched prefill, the rest one at a time
        /// [default: 140; with --check, the file's: another split compares batch and decode kernels]
        #[arg(long)]
        prefill: Option<usize>,
        /// Logits kept per position (--write only)
        #[arg(long, default_value_t = 8)]
        top_k: usize,
        /// Largest allowed |Δlogit|: stored by --write, overrides the file's with --check
        #[arg(long)]
        tol: Option<f32>,
        /// Free-form provenance stored in the file, e.g. the commit (--write only)
        #[arg(long, default_value = "")]
        source: String,
    },
    /// Next-token log-probabilities after a raw prompt, as JSON (to compare with
    /// llama-server's `n_probs`)
    #[command(hide = true)]
    Top {
        #[command(flatten)]
        m: ModelArgs,
        text: String,
        #[arg(short, default_value_t = 10)]
        k: usize,
    },
    /// Qwen3.5 reference decoder on the CPU: top, gen
    #[command(hide = true)]
    Qwen35 { #[arg(trailing_var_arg = true, allow_hyphen_values = true)] args: Vec<String> },
    /// LFM2 decision models on the CPU: selftest, top, decide (see docs/lfm2-notes.md)
    #[command(hide = true)]
    Lfm2 { #[arg(trailing_var_arg = true, allow_hyphen_values = true)] args: Vec<String> },
}

fn resolve(model: &str) -> Result<PathBuf> {
    let direct = PathBuf::from(model);
    if direct.is_file() {
        return Ok(direct);
    }
    let dir = std::env::var("VULCAN_MODELS").unwrap_or_else(|_| DEFAULT_MODELS.into());
    let needle = model.to_lowercase();
    let mut hits: Vec<_> = std::fs::read_dir(&dir)
        .with_context(|| format!("reading {dir}"))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "gguf") && !gguf::is_continuation(p))
        .filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().to_lowercase().contains(&needle)))
        .collect();
    hits.sort();
    match hits.len() {
        1 => Ok(hits.remove(0)),
        0 => bail!("no model matching '{model}' in {dir}"),
        _ => bail!("'{model}' is ambiguous: {hits:?}"),
    }
}

/// `n_slots`: streams the model can decode together (see `Model::eval_step`).
fn load(a: &ModelArgs, n_slots: usize) -> Result<Engine> {
    let path = resolve(&a.model)?;
    let name = gguf::model_stem(&path).to_lowercase();
    let t0 = Instant::now();
    let g = gguf::Gguf::open(&path)?;
    let tok = Tokenizer::from_gguf(&g)?;
    let mut model = model::Model::load(g, name, &model::LoadOptions { n_ctx: a.ctx, kv_q8: a.kv == "q8", n_slots, vram_limit_mib: a.vram_limit, gpu_only: a.gpu_only })?;
    model.prefix_cache.budget = a.prefix_cache << 20;
    eprintln!(
        "{} on {} ({} CUs): {} layers, ctx {}{}, {} MiB VRAM + {} MiB system RAM{}, loaded in {:.1}s",
        model.name,
        model.gpu.name,
        model.gpu.cu_count,
        model.hp.n_layer,
        model.n_ctx,
        match (model.n_slots > 1, model.seq_limit < model.n_ctx) {
            (true, true) => format!(" (up to {} streams of {} tokens)", model.n_slots, model.seq_limit),
            (true, false) => format!(" (up to {} streams)", model.n_slots),
            (false, true) => format!(" ({} per sequence)", model.seq_limit),
            (false, false) => String::new(),
        },
        model.vram_bytes >> 20,
        model.host_bytes >> 20,
        if model.cpu_layers > 0 {
            format!(" + {} MiB on the CPU (a share of the FFN of {} layers)", model.cpu_bytes >> 20, model.cpu_layers)
        } else {
            String::new()
        },
        t0.elapsed().as_secs_f32()
    );
    if model.host_bytes > 0 {
        eprintln!("warning: part of the model is outside VRAM; expect it to be much slower");
    }
    Ok(Engine { model, tok })
}

fn print_stats(s: &Stats) {
    let rate = |n: usize, d: std::time::Duration| n as f64 / d.as_secs_f64().max(1e-9);
    let fresh = s.prompt_tokens - s.cached_tokens;
    eprintln!(
        "\n[prompt {fresh} tok ({} cached) {:.1} tok/s | gen {} tok {:.1} tok/s | {}]",
        s.cached_tokens,
        rate(fresh, s.prompt_time),
        s.gen_tokens,
        rate(s.gen_tokens, s.gen_time),
        s.done_reason
    );
}

fn print_chunk(t: &str) -> bool {
    let mut o = std::io::stdout().lock();
    o.write_all(t.as_bytes()).and_then(|_| o.flush()).is_ok()
}

fn run(mut e: Engine, prompt: Option<String>, raw: bool, n: Option<usize>, params: sampler::Params) -> Result<()> {
    if let Some(p) = prompt {
        let tokens = if raw {
            e.tok.prompt(&p)?
        } else {
            e.tok.chat(&[Message { role: "user".into(), content: p }])?
        };
        let s = e.generate(&Request { tokens, params, max_tokens: n, stop: vec![] }, &mut print_chunk)?;
        print_stats(&s);
        return Ok(());
    }
    ensure!(!raw, "--raw needs a prompt");
    eprintln!("chat mode: /reset clears history, /bye or Ctrl-D quits");
    let mut history: Vec<Message> = Vec::new();
    let mut lines = std::io::stdin().lock().lines();
    loop {
        eprint!("\n>>> ");
        let Some(line) = lines.next() else { break };
        let line = line?;
        match line.trim() {
            "" => continue,
            "/bye" => break,
            "/reset" => {
                history.clear();
                continue;
            }
            _ => {}
        }
        history.push(Message { role: "user".into(), content: line });
        let tokens = e.tok.chat(&history)?;
        let mut answer = String::new();
        let req = Request { tokens, params: params.clone(), max_tokens: n, stop: vec![] };
        match e.generate(&req, &mut |t| {
            answer.push_str(t);
            print_chunk(t)
        }) {
            Ok(s) => {
                print_stats(&s);
                history.push(Message { role: "assistant".into(), content: answer });
            }
            Err(err) => {
                eprintln!("error: {err:#}");
                history.pop();
            }
        }
    }
    Ok(())
}

fn bench(mut e: Engine, n_prompt: usize, n_gen: usize, profile: bool) -> Result<()> {
    ensure!(n_prompt >= 1 && n_gen >= 1 && n_prompt + n_gen <= e.model.seq_limit, "prompt + n must fit in --ctx");
    let vocab = e.model.hp.n_vocab as u32;
    let prompt: Vec<u32> = (0..n_prompt as u32).map(|i| (1000 + i * 7919) % vocab.min(100_000)).collect();
    e.model.eval(&prompt[..n_prompt.min(model::N_BATCH)])?; // warm-up: clocks and first-use costs
    e.model.truncate(0);
    if profile {
        e.model.enable_profile()?;
    }
    let t = Instant::now();
    e.model.eval(&prompt)?;
    let tp = t.elapsed().as_secs_f64();
    println!("prompt: {n_prompt} tokens in {tp:.2}s = {:.1} tok/s", n_prompt as f64 / tp);
    if !profile {
        e.model.enable_timing()?;
    }
    let mut sampler = sampler::Sampler::new(sampler::Params::default());
    let scale = e.model.logit_mul();
    let mut t_sample = std::time::Duration::ZERO;
    let mut seen = prompt.clone();
    let t = Instant::now();
    for i in 0..n_gen {
        let logits = e.model.eval_raw(&[prompt[i % n_prompt]])?;
        let ts = Instant::now();
        let next = sampler.sample(logits, scale, &seen);
        seen.push(next);
        t_sample += ts.elapsed();
    }
    let tg = t.elapsed().as_secs_f64();
    println!("gen:    {n_gen} tokens in {tg:.2}s = {:.1} tok/s", n_gen as f64 / tg);
    if !profile {
        let tm = &e.model.timing;
        let per = |d: std::time::Duration| d.as_secs_f64() * 1e3 / n_gen as f64;
        println!(
            "per token: wall {:.2} ms = gpu busy {:.2} + cpu ffn {:.2} (gpu ffn share {:.2} alongside) + cpu inputs {:.2} + record {:.2} + submit/wait gap {:.2} + logits copy {:.2} + sampling {:.2} ms",
            tg * 1e3 / n_gen as f64,
            tm.gpu_ms / tm.submits.max(1) as f64,
            per(tm.cpu_ffn),
            tm.gpu_par_ms / tm.submits.max(1) as f64,
            per(tm.inputs),
            per(tm.record),
            per(tm.wait) - tm.gpu_ms / tm.submits.max(1) as f64,
            per(tm.logits),
            per(t_sample)
        );
    }
    if let Some(p) = e.model.profile_ms() {
        let total: f64 = p.values().sum();
        let mut rows: Vec<_> = p.iter().collect();
        rows.sort_by(|a, b| b.1.total_cmp(a.1));
        println!("\nGPU time by kernel ({total:.0} ms total, prompt + gen):");
        for (name, ms) in rows {
            println!("  {name:<18} {ms:>9.1} ms  {:>5.1}%", ms / total * 100.0);
        }
    }
    Ok(())
}

/// Log-softmax of every position of `tokens` (fed one at a time) under the given KV precision.
fn kv_logprobs(m: &ModelArgs, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
    let mut e = load(m, 1)?;
    let mut out = Vec::with_capacity(tokens.len());
    for &t in tokens {
        let l = e.model.eval(&[t])?;
        let mx = l.iter().cloned().fold(f32::MIN, f32::max);
        let lse = mx + l.iter().map(|&x| (x - mx).exp()).sum::<f32>().ln();
        out.push(l.iter().map(|&x| x - lse).collect());
    }
    Ok(out)
}

fn kv_cmp(mut m: ModelArgs, file: &std::path::Path, n: usize) -> Result<()> {
    let text = std::fs::read_to_string(file)?;
    let tok = Tokenizer::from_gguf(&gguf::Gguf::open(&resolve(&m.model)?)?)?;
    let mut tokens = tok.encode(&text, false)?;
    tokens.truncate(n.min(m.ctx - 1));
    m.kv = "f16".into();
    let a = kv_logprobs(&m, &tokens)?;
    m.kv = "q8".into();
    let b = kv_logprobs(&m, &tokens)?;
    let argmax = |v: &[f32]| v.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).unwrap().0;
    let (mut agree, mut kl, mut nll_a, mut nll_b) = (0usize, 0f64, 0f64, 0f64);
    for i in 0..tokens.len() {
        agree += (argmax(&a[i]) == argmax(&b[i])) as usize;
        kl += a[i].iter().zip(&b[i]).map(|(&p, &q)| (p.exp() * (p - q)) as f64).sum::<f64>();
        if i + 1 < tokens.len() {
            nll_a -= a[i][tokens[i + 1] as usize] as f64;
            nll_b -= b[i][tokens[i + 1] as usize] as f64;
        }
    }
    let n = tokens.len() as f64;
    println!(
        "{} positions: top-1 agreement {:.2}%, mean KL(f16||q8) {:.5} nats, perplexity f16 {:.3} vs q8 {:.3}",
        tokens.len(),
        agree as f64 / n * 100.0,
        kl / n,
        (nll_a / (n - 1.0)).exp(),
        (nll_b / (n - 1.0)).exp()
    );
    Ok(())
}

fn batchtest(mut e: Engine, streams: &[usize], n_gen: usize) -> Result<()> {
    let m = &mut e.model;
    let vocab = m.hp.n_vocab as u32;
    let most = streams.iter().copied().max().unwrap_or(1);
    // VULCAN_BATCHTEST_SAME: every stream gets the first prompt, so every row
    // of a step must match bit for bit (a check of the per-slot state)
    let same = std::env::var_os("VULCAN_BATCHTEST_SAME").is_some();
    let prompts: Vec<Vec<u32>> = (0..most).map(|i| if same { 0 } else { i }).map(|i| (0..(60 + 41 * i) as u32).map(|j| (500 + j * 7919 + i as u32 * 104729) % vocab.min(100_000)).collect()).collect();
    let argmax = |l: &[f32]| l.iter().enumerate().fold((0, f32::MIN), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0 as u32;
    // the gap between the best and second-best logit, where greedy outputs part
    let margin = |l: &[f32]| {
        let mut v: Vec<f32> = l.to_vec();
        v.sort_by(|a, b| b.total_cmp(a));
        v[0] - v[1]
    };
    let mut alone = Vec::new();
    for p in &prompts {
        m.truncate(0);
        let mut l = m.eval(p)?;
        let mut out = Vec::new();
        let mut margins = Vec::new();
        let mut first = Vec::new();
        for k in 0..n_gen {
            let t = argmax(&l);
            out.push(t);
            margins.push(margin(&l));
            l = m.eval(&[t])?;
            if k == 0 {
                first = l.clone();
            }
        }
        alone.push((out, margins, first));
    }
    for &ns in streams {
        let mut next = Vec::new();
        // each stream gets an equal share of the cache
        let share = m.n_ctx / ns / 64 * 64;
        for (s, p) in prompts[..ns].iter().enumerate() {
            m.truncate_slot(s, 0);
            ensure!(p.len() + n_gen <= share, "-c {} is too small for {ns} streams of {} tokens", m.n_ctx, p.len() + n_gen);
            m.place_slot(s, s * share, (s + 1) * share)?;
            let l = m.eval_slot(s, p)?;
            next.push(argmax(&l));
        }
        let mut outs: Vec<Vec<u32>> = vec![Vec::new(); ns];
        // the first step's largest logit difference from alone, per stream;
        // the first step where rows of identical streams disagree
        let mut first_diff = vec![0f32; ns];
        // and the change in log-probability of alone's top token, in nats
        let mut first_lp = vec![0f32; ns];
        let mut rows_part = None;
        m.enable_timing()?;
        let t0 = Instant::now();
        for step in 0..n_gen {
            let items: Vec<(usize, u32)> = next.iter().copied().enumerate().collect();
            for (s, &t) in next.iter().enumerate() {
                outs[s].push(t);
            }
            m.eval_step(&items)?;
            let (raw, scale) = m.step_logits(ns);
            let v = vocab as usize;
            if step == 0 {
                for (s, d) in first_diff.iter_mut().enumerate() {
                    *d = raw[s * v..(s + 1) * v].iter().zip(&alone[s].2).map(|(a, b)| (a * scale - b).abs()).fold(0.0, f32::max);
                }
                let lse = |l: &mut dyn Iterator<Item = f32>| -> (f32, Vec<f32>) {
                    let v: Vec<f32> = l.collect();
                    let mx = v.iter().cloned().fold(f32::MIN, f32::max);
                    (mx + v.iter().map(|x| (x - mx).exp()).sum::<f32>().ln(), v)
                };
                for (s, d) in first_lp.iter_mut().enumerate() {
                    let (la, a) = lse(&mut alone[s].2.iter().copied());
                    let (lb, b) = lse(&mut raw[s * v..(s + 1) * v].iter().map(|x| x * scale));
                    let top = argmax(&a) as usize;
                    *d = ((a[top] - la) - (b[top] - lb)).abs();
                }
            }
            if same && rows_part.is_none() && (1..ns).any(|s| raw[s * v..(s + 1) * v] != raw[..v]) {
                rows_part = Some(step);
            }
            for (s, t) in next.iter_mut().enumerate() {
                *t = argmax(&raw[s * vocab as usize..(s + 1) * vocab as usize]);
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        let mut report = Vec::new();
        for s in 0..ns {
            let (want, margins, _) = &alone[s];
            match outs[s].iter().zip(want).position(|(a, b)| a != b) {
                None => report.push("same".to_string()),
                Some(k) => report.push(format!("differs at {k} (margin alone {:.4})", margins[k])),
            }
        }
        let tm = &m.timing;
        let per = |d: std::time::Duration| d.as_secs_f64() * 1e3 / n_gen as f64;
        println!(
            "{ns} streams: {:.2} ms/step (gpu {:.2}, inputs {:.2}, record {:.2}), {:.1} tok/s aggregate; vs alone: {}",
            dt * 1e3 / n_gen as f64,
            tm.gpu_ms / n_gen as f64,
            per(tm.inputs),
            per(tm.record),
            (ns * n_gen) as f64 / dt,
            report.join(", ")
        );
        let fd: Vec<String> = first_diff.iter().map(|d| format!("{d:.3}")).collect();
        println!("  first step max |Δlogit| vs alone: {}", fd.join(" "));
        let fl: Vec<String> = first_lp.iter().map(|d| format!("{d:.3}")).collect();
        println!("  first step |Δ logprob| of alone's top token: {}", fl.join(" "));
        if same {
            println!("  identical streams: {}", rows_part.map_or("rows equal at every step".to_string(), |k| format!("rows part at step {k}")));
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Run { m, prompt, raw, n, s } => run(load(&m, 1)?, prompt, raw, n, s.params()),
        Cmd::Serve { m, addr, alias, parallel } => {
            let default = resolve(&m.model)?;
            let opts = (m.ctx, m.vram_limit, m.gpu_only, m.prefix_cache, m.kv.clone());
            let slots = parallel.clamp(1, model::MAX_SLOTS);
            let loader = move |p: &std::path::Path| {
                let a = ModelArgs { model: p.to_string_lossy().into_owned(), ctx: opts.0, vram_limit: opts.1, gpu_only: opts.2, prefix_cache: opts.3, kv: opts.4.clone() };
                load(&a, slots)
            };
            server::serve(default, alias, &addr, Box::new(loader))
        }
        Cmd::Bench { m, prompt_tokens, n, profile } => bench(load(&m, 1)?, prompt_tokens, n, profile),
        Cmd::Selftest { m } => {
            let worst = load(&m, 1)?.model.selftest()?;
            ensure!(worst < 1e-2, "selftest FAILED (worst relative error {worst:.2e})");
            println!("selftest passed (worst relative error {worst:.2e})");
            Ok(())
        }
        Cmd::Matbench { m, batch, nt } => {
            let mut e = load(&m, 1)?;
            if batch { e.model.matbench_batch(nt) } else { e.model.matbench() }
        }
        Cmd::Batchtest { m, streams, n } => {
            let most = streams.iter().copied().max().unwrap_or(1);
            batchtest(load(&m, most)?, &streams, n)
        }
        Cmd::CompileMatmuls => model::compile_matmuls(),
        Cmd::Top { m, text, k } => {
            let mut e = load(&m, 1)?;
            let tokens = e.tok.prompt(&text)?;
            let logits = e.model.eval(&tokens)?;
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let lse = max as f64 + logits.iter().map(|&l| ((l - max) as f64).exp()).sum::<f64>().ln();
            let mut ids: Vec<usize> = (0..logits.len()).collect();
            ids.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
            let top: Vec<_> = ids[..k.min(ids.len())]
                .iter()
                .map(|&i| serde_json::json!({"id": i, "logit": logits[i], "logprob": logits[i] as f64 - lse}))
                .collect();
            println!("{}", serde_json::json!({"tokens": tokens, "top": top}));
            Ok(())
        }
        Cmd::Lfm2 { args } => lfm2::cli(&args),
        Cmd::Qwen35 { args } => qwen35::cli(&args),
        Cmd::Requant { input, output } => requant::requant(&input, &output),
        Cmd::KvCmp { m, file, n } => kv_cmp(m, &file, n),
        Cmd::Logprobs { m, prompt, force, streams } => {
            let mut eng = load(&m, streams)?;
            let forced: Vec<u32> = force.split(',').filter(|t| !t.is_empty()).map(|t| t.trim().parse()).collect::<std::result::Result<_, _>>()?;
            let toks = eng.tok.prompt(&prompt)?;
            let mut logits = eng.model.eval(&toks)?;
            if streams > 1 {
                let share = eng.model.n_ctx / streams / 64 * 64;
                ensure!(toks.len() + forced.len() <= share.min(eng.model.seq_limit), "-c {} is too small for {streams} streams", eng.model.n_ctx);
                for s in 1..streams {
                    eng.model.place_slot(s, s * share, (s + 1) * share)?;
                    eng.model.eval_slot(s, &toks)?;
                }
            }
            for step in 0..=forced.len() {
                let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let lse = max + logits.iter().map(|&l| ((l - max) as f64).exp()).sum::<f64>().ln() as f32;
                let mut idx: Vec<usize> = (0..logits.len()).collect();
                idx.select_nth_unstable_by(4, |&a, &b| logits[b].total_cmp(&logits[a]));
                idx.truncate(5);
                idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
                let top: Vec<String> = idx.iter().map(|&i| format!("[{i},{:.5}]", logits[i] - lse)).collect();
                println!("{{\"step\":{step},\"top\":[{}],\"lse\":{lse}}}", top.join(","));
                if step < forced.len() {
                    logits = if streams > 1 {
                        let items: Vec<(usize, u32)> = (0..streams).map(|s| (s, forced[step])).collect();
                        eng.model.eval_step(&items)?;
                        let (raw, scale) = eng.model.step_logits(1);
                        raw.iter().map(|&l| l * scale).collect()
                    } else {
                        eng.model.eval(&[forced[step]])?
                    };
                }
            }
            Ok(())
        }
        Cmd::ExpBench { model, tokens, iters, hot } => moe_cpu::bench(&gguf::Gguf::open(&resolve(&model)?)?, tokens, iters, hot),
        Cmd::Golden { m, write, check, text, n, prefill, top_k, tol, source } => match (write, check) {
            (Some(out), _) => golden::write(&m, &out, &text, n, prefill.unwrap_or(140), top_k, tol.unwrap_or(golden::DEFAULT_TOL), &source),
            (None, Some(file)) => golden::check(&m, &file, tol, prefill),
            (None, None) => unreachable!("clap requires --write or --check"),
        },
        Cmd::Tokenize { model, text } => {
            let tok = Tokenizer::from_gguf(&gguf::Gguf::open(&resolve(&model)?)?)?;
            println!("{:?}", tok.prompt(&text)?);
            Ok(())
        }
    }
}
