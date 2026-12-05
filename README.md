<p align="center"><img src=".github/banner.svg" alt="vulcan: LLM inference for one AMD R9 380" width="100%"></p>

# vulcan

LLM inference for one specific card, an AMD Radeon R9 380 (GCN, 4 GB), with
hand-written Vulkan compute shaders. No ggml, no llama.cpp at run time.

```bash
cargo build --release
```

```bash
./target/release/vulcan run Llama-3.2-3B "Why is the sky blue?"
```

```bash
./target/release/vulcan serve Llama-3.2-3B
```

A model argument is a GGUF path or part of a file name in `$VULCAN_MODELS`
(default `/mnt/seagate/Code/models`).

| Command | Does |
|---------|------|
| `run <model> [prompt]` | one answer, or a chat when no prompt is given (`--raw`, `--temp`, `-n`, `--seed`) |
| `serve <model>` | HTTP API (default `127.0.0.1:11434`, `--addr`): Ollama-style `/api/generate`, `/api/chat`, `/api/tags`, `/api/show`, `/api/ps`, `/api/version`, and OpenAI-style `/v1/chat/completions` (streamed or not), `/v1/models`, `/health` as llama-server serves them. `<model>` loads at start under `--alias`; every other GGUF in its folder (or `$VULCAN_MODELS`) is listed by lower-case file name and swapped in when a request names it, one resident at a time |
| `bench <model>` | prompt and generation speed (`--profile` for GPU time per kernel) |
| `matbench <model>` | single-token matmul bandwidth per matrix and slice count (`--batch`: the 32-token prompt kernel, in GFLOPS) |
| `selftest <model>` | GPU matrix kernels against a CPU reference decoder |
| `tokenize <model> <text>` | token ids |
| `kv-cmp <model> <file>` | next-token agreement, KL and perplexity of the 8-bit KV cache against f16, teacher-forced over a text file (`-n` tokens) |

`-c` sets the context length (default 2048). `--vram-limit` caps VRAM use.
`--prefix-cache` sets the system RAM (MiB, default 512, 0 = off) for saved
KV-cache prefixes (see Design). `--kv q8` stores the KV cache in 8 bits with
one f32 scale per 32 values (1.125 bytes per value instead of 2); see Speed for
what it costs.

When a model does not fit in VRAM (Llama 3.1 8B, DeepSeek-R1 7B), a share of
every layer's FFN (the last hidden units: rows of gate and up, the matching
columns of down) goes to system RAM, and during generation the CPU computes
that share (AVX2, all cores, `src/cpu.rs`) while the GPU computes the rest of
the same layer; the two partial sums are added on the GPU. DDR4 gives the CPU
~30 GB/s where the GPU gets ~10 GB/s over PCIe, and splitting every layer
hides the GPU's FFN time under the CPU's instead of running them back to back.
Prompt batches run both shares on the GPU, reading the same copy.
`--gpu-only` turns this off. Weights also use the 256 MiB host-visible window
of VRAM, a separate heap that RADV reports beside the main one.

## Status (`/.well-known/llm-upstream-status`)

Requests that need the model queue first come, first served. `GET
/.well-known/llm-upstream-status` reports, without waiting on a running
generation, the running and waiting requests (id, kind, endpoint, model,
state), the resident model, the one loading, the models on disk, and the
model loads the queue will cause in order, each with the last measured load
time of that model. No prompts or outputs appear in it. The format is
`llm-upstream-status/1` from opensourcellmrouter's `docs/upstream-status.md`;
the router finds the endpoint by itself and shows it on its dashboard.

## Decisions (`/v1/systemone`)

Typed answers, not text: Jev / System One's wire format (`noul`, `choice`,
`score` questions over a `state`), plus cev's additions. The model never
generates; each question is a chat prompt listing its options under one-token
codes (A, B, ...) and the answer is the next-token logits over those codes. The
state is the shared prompt prefix, evaluated once; after it, every question and
option rotation of a request is evaluated in one pass as a tree of branches
(see Design).

```bash
curl -s localhost:11434/v1/systemone -d '{
  "state": {"ticket": "The app crashes when I tap Log in"},
  "questions": {
    "team": {"type": "choice", "instructions": "Which team?", "criteria": {"billing": "Payments", "tech": "Bugs and crashes"}},
    "refund": {"type": "noul", "instructions": "Is a refund requested?"},
    "severity": {"type": "score", "instructions": "How severe?", "criteria": ["Cosmetic", "Degraded", "Blocking"]}}}'
```

| Route | |
|-------|-|
| `POST /v1/systemone` | decide. Extras: `model`, `task` per question, `namespace`, `no_store`, `debias` (`none`/`calibrate`/`permute`/`full`, default `full`); response adds `request_id`, `latency_ms`, `x_cev.decision_id` |
| `POST /v1/feedback` | `{decision_id \| request_id+question_id, label?, weight?, comment?, metadata?}` |
| `POST /v1/examples` | decide, then learn from `labels` |
| `GET /v1/decisions[/{id}]`, `/v1/tasks[/{task}]`, `/v1/stats`, `/v1/export` | log, adapter status, NDJSON training rows; `DELETE /v1/tasks/{task}` drops an adapter |

Debiasing (contextual calibration against "N/A" evidence, plus cyclic option
rotations) is cev's. Online adapters (`z' = z·e^-τ + b` per namespace and task)
are served only once they beat the base answers prequentially. Decisions and
labels append to `$VULCAN_DECISION_LOG` (default
`~/.local/share/vulcan/decisions.ndjson`, `off` for memory only) and are replayed
at start. With a Qwen3.5 decision GGUF from the Ollama registry (`kev:0.8b-q8_0`, saved
under `$VULCAN_MODELS`), `/v1/systemone` uses the model's own readout instead
of option codes: kev's pointer head over `<|box_end|>` and `<|fim_suffix|>`
hidden states (`src/kev.rs`), with no debiasing. Qwen3.5 runs on the GPU
(`conv`, `delta` shaders; Q8_0 weights); `vulcan qwen35 cmp <model> <text>`
checks it against the CPU decoder in `src/qwen35.rs`.

Not done: the probe weights of cev's adapter (no hidden-state access),
images and audio, more than 26 options, and the Qwen3.5 / LFM2 decision models
(`nimble-v3`, `kev`, `d3`, `d1`, ...) that need new architectures.

## Small-model testbed

Four independent copies of Llama 3.2 1B Instruct (Q4_K_M, quantized from the
f16 GGUF with llama.cpp's `llama-quantize`), each its own `vulcan serve`
process with its own KV cache and prefix cache, for cache-invalidation
experiments. `scripts/testbed.sh` starts them and
`scripts/vulcan-testbed.service` runs it under systemd --user:

| Copy | Address |
|---|---|
| 1 | `http://127.0.0.1:18101` |
| 2 | `http://127.0.0.1:18102` |
| 3 | `http://127.0.0.1:18103` |
| 4 | `http://127.0.0.1:18104` |

Each serves the full API above (alias `small`): `/v1/chat/completions`,
`/api/generate`, `/api/ps`, `/health`, and so on. The usage block's
`prompt_tokens_details.cached_tokens` says how much of a prompt came from
the cache.

```bash
curl -s 127.0.0.1:18101/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hi."}],"max_tokens":16,"temperature":0}'
```

```bash
systemctl --user stop vulcan-testbed.service     # stop all four
systemctl --user start vulcan-testbed.service    # start (after llama-server, see below)
journalctl --user -u vulcan-testbed.service -f   # logs
```

Install: `install -m 755 target/release/vulcan ~/.local/bin/vulcan-testbed`
and `cp scripts/vulcan-testbed.service ~/.config/systemd/user/`, then
`systemctl --user daemon-reload`. Environment variables (`TESTBED_MODEL`,
`TESTBED_PORTS`, `TESTBED_ARGS`, default `-c 2048 --kv q8`, and
`TESTBED_VRAM`) change the model, ports, serve flags and VRAM per copy.

VRAM: each copy splits what is free when it starts. Beside `llama-server`
(Llama 3.2 3B at 8192 context, ~2.9 GB) that is ~234 MiB each, so most of
each copy's weights sit in system RAM and part of its FFN runs on the CPU:
21 tok/s for one copy alone, 6.6 tok/s each with all four generating. On a
card to itself, all four fit in VRAM (869 MiB each with f16 KV, 841 MiB with
q8; a fifth spills). There one copy runs at 125 tok/s, and four at once at
about 33.7 tok/s each, 134 tok/s combined. They take turns on the GPU and
each reads its own weights, so combined throughput is only 7% above a single
copy. Benchmarks that need the whole card stop both services inside the GPU
lock and start `llama-server` first, then the testbed, when done.

Qwen2.5 0.5B does not load: its 896-wide matrices are not a multiple of the
256-column blocks the kernels use. Llama 3.2 1B (117 tok/s generation, 965
prompt) was faster than Qwen2.5 1.5B (96 / 706) in either quant.

## Speed

Same card (R9 380, RADV), same file (Llama-3.2-3B-Instruct Q4_K_M), one process
on the GPU at a time, greedy, 512-token prompt and 128 generated tokens.
vulcan: `vulcan bench <model> -p 512 -n 128`. llama.cpp: its Vulkan backend
(`llama-server`, `-ngl 99`, build c5023daf6 from Nov 2025), read from the
`timings` of `/completion`.

| | prompt | generation |
|---|---:|---:|
| llama.cpp (Vulkan) | 278 tok/s | 41.3 tok/s |
| vulcan | 367 tok/s | 52.5 tok/s |
| | **+32%** | **+27%** |

Two vulcan runs agreed within 0.5%, three llama.cpp runs within 1.5%. The
llama.cpp build is old, so a current one may close part of the gap. Generation
is memory-bound: vulcan's matmul reaches about 165 GB/s of the card's 182.

Other numbers, no llama.cpp comparison (it cannot load these):

- Qwen3.5 kev 0.8B (Q8_0): 1021 tok/s prompt, 106 tok/s generation.
- `POST /v1/systemone`, three questions (3, 2 and 3 options) about one
  ticket on Llama-3.2-3B, `"debias": "full"` (8 option rotations): 0.97 s once
  the "N/A" baselines are cached (1.25 s before batching), 2.2 s on the first
  call that computes them (4.0 s before). Answers match the unbatched path to
  1e-5. It is prefill-bound: the gain is from evaluating fewer, unpadded tokens.
- `--kv q8` (8-bit KV cache, one scale per 32 values), from `kv-cmp` over
  1000 tokens of this README: top-1 agreement with f16 KV 97.9-98.8% and mean
  KL 0.0002-0.0016 nats on Llama 3.2 1B/3B, Qwen2.5 3B, Qwen3 4B, Phi-3 and
  Gemma 3 4B; perplexity within 0.3% (Gemma 3 +0.8%). About 2% slower at a
  1.5k-token context; the cache takes 56% of the f16 size.
- Prefix cache: a 1048-token chat prompt that comes back after a different one
  costs 0.8 s instead of 4.3 s (1047 tokens restored from system RAM).

## Qwen 4 (35B-A3B)

`vulcan run /path/to/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` (split files are
read in place; give the first part). The file is 31 GB, about 56B parameters
with the n-gram embedding table, so it is placed in three parts:

- **GPU (2.8 GB):** everything dense. That covers the 40 layers' Gated DeltaNet and
  attention mixers, the 4-stream hyper-connection mixers
  (`shaders/hc_norm.comp`, `hc_mix.comp`), the router, the shared expert, the
  per-layer n-gram embedding's gate and dilated conv (`ple.comp`,
  `ple_conv.comp`) and the output head.
- **CPU:** the 256 routed experts per layer (Q4_K, ~20 GB) are read in place from
  the mapped GGUF, with AVX2 int8 dot products on Q8_K-quantized activations
  (`src/moe_cpu.rs`), while the GPU runs the shared expert. The n-gram table
  rows (IQ4_NL) are hashed and dequantized on the CPU, 16 rows per token.
- **Expert cache (`src/model/expert_cache.rs`):** the VRAM left over (810
  MiB, 12 experts per layer) holds each layer's most used experts, by use
  counts that decay per token. Routing within one text is skewed (a layer's
  top 16 experts take about half its choices). In decode, the cached experts
  a token picks run on the GPU alongside the CPU's share. A background thread
  repacks newcomers between tokens; their copies ride the next token's parallel
  command buffers. `VULCAN_Q4_CACHE=<slots>` sets the size, 0 turns it off.

Speed (`bench -p 512 -n 128`, interleaved runs): 73 tok/s prompt, 20.9 tok/s
generation (17.2 with the cache off; the cache costs ~5% of prompt speed).
Hit rate 45–52% of routed experts. A decode token is ~26 ms of GPU work and
~17 ms of CPU experts, run back to back since each layer needs the previous
one. Upstream llama.cpp on the CPU did 1–5 tok/s on the same box.

Accuracy: teacher-forced over four prompts against llama.cpp (CPU), top-1
agreement 90/96 and median |Δ log p| 0.11 nats. llama.cpp's own repacked vs
plain CPU paths differ by 0.1–0.3 nats on this model: near-tied expert
choices make it sensitive to summation order.

Limits:

- Context ≤ 2048. The full-attention layers use QSA (top-512 groups of 4
  tokens), which is exactly dense attention up to 2048 tokens; beyond that
  it is not implemented.
- It needs the whole card, so `llama-server.service` (Llama 3.2 3B) can't
  run beside it.
- Expert speed depends on the page cache. On a cold or crowded cache, expert
  reads go to disk and generation drops toward 11 tok/s.
- MTP heads (speculative decoding) are not used.

Diagnostics: `VULCAN_Q4_STATS=1` prints routing skew and the cache hit rate
at exit. `VULCAN_Q4_DUMP=1` prints intermediates like `llama-eval-callback`.
The hidden `vulcan exp-bench <model> [--hot N]` times the CPU experts alone.
`vulcan logprobs <model> <prompt> --force ids` prints teacher-forced top-5
log-probabilities for comparisons.

## Supported

- Architectures: `llama`, `qwen2`, `qwen3`, `qwen35`, `qwen4exp` (Qwen 4,
  see above), `phi3`, `gemma3` (text only), `nemotron`, `granitemoe`.
- Weights: `Q4_K`, `Q6_K`, `Q4_0`, `Q8_0` matrices; `F16`/`BF16`/`F32`
  matrices (as f16 or f32); `F32` vectors; `IQ4_NL` for Qwen 4's n-gram
  table. Split GGUFs (`-00001-of-0000N`).
- Tokenizers: byte-level BPE (Llama 3, Qwen2/3.5/4, Granite) and SentencePiece.

Anything else is rejected at load time with the reason.

## Design

- **One wave per 64 rows.** Weights are repacked at load (`src/repack.rs`, no
  requantization) so a 64-lane wave reads its blocks as one contiguous burst,
  while activations are read once per wave through the scalar cache.
- **Single token and batch kernels.** Generation is limited by memory bandwidth;
  prompt processing is limited by arithmetic, so up to 32 tokens share each
  weight read. Narrow matrices are cut into column slices to keep all 28 CUs busy.
  The batch kernel (`shaders/matmul_batch.comp`) is one `v_mac_f32` per weight
  and token with the activation in an SGPR; it is bound by the latency of those
  scalar loads, so it is specialised on the column count (offsets become
  immediates, freeing SGPRs for loads in flight) and stays at 64 VGPRs.
- **Mixture of experts** is routed on the GPU. A prompt batch groups tokens by
  expert so each expert's weights are read once per group.
- **KV cache** is f16 in VRAM, laid out per attention kernel.
- **Flash-decode attention** (`shaders/flash.comp`): scores, online softmax and
  the weighted sum of V in one pass, one wave per (position split, KV head,
  token) serving every query head of its GQA group, so each cached row is read
  once per group. Long contexts are split across waves and merged by
  `flash_combine.comp`.
- **Branches.** Continuations of one prefix are packed one after another in
  the KV cache and evaluated in shared batches; each token carries two
  (start, length) gaps of cache positions that flash attention skips and RoPE
  does not count, so it sees only the prefix, its stem and itself. Decisions
  use it as a tree: evidence, then each question's stem, then its option
  rotations (`Model::eval_tree`). Only the option codes' output rows are
  needed, so their logits are dot products on the CPU.
- **Prefix cache.** When a request is about to drop 128 or more cached tokens,
  the KV cache for them is first copied to system RAM; a later prompt that
  shares at least 16 more tokens with a saved prefix than with the live cache
  gets it copied back over PCIe (tens of ms per 1000 tokens) instead of
  prefilling it. Least recently used snapshots go first. Not for hybrid
  (recurrent) models, whose state cannot be truncated.
- **Fused residual + norm** (`shaders/addnorm.comp`): the sliced matmul's
  partial sums, the residual add and the next RMSNorm/LayerNorm in one
  dispatch, since each barrier-separated stage costs the GPU ~10 µs of idle.

## Limits

- No tool calls or JSON-schema output (llama-server without `--jinja` has neither).

- One request at a time (first come, first served; no batching across requests), one model resident at a time. Swapping costs the load
  time: 2–6 s from the page cache, disk speed otherwise (~20 s per 2 GB from
  the USB Seagate).
- The server has no authentication. It rejects browser requests from non-local
  origins; keep it bound to localhost.
- Output matches llama.cpp token for token on the test prompts, except where two
  tokens are within rounding error of each other.
