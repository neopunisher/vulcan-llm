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
| `serve <model>` | HTTP API (default `127.0.0.1:11434`, `--addr`): Ollama-style `/api/generate`, `/api/chat`, `/api/tags`, `/api/show`, `/api/ps`, `/api/version`, and OpenAI-style `/v1/chat/completions` (streamed or not), `/v1/models`, `/health` as llama-server serves them. `<model>` loads at start under `--alias`; every other GGUF in its folder (or `$VULCAN_MODELS`) is listed by lower-case file name and swapped in when a request names it, one resident at a time. Generations run side by side, decoded as one batch (`--parallel`, see Design) |
| `bench <model>` | prompt and generation speed (`--profile` for GPU time per kernel) |
| `matbench <model>` | single-token matmul bandwidth per matrix and slice count (`--batch`: the prompt kernel at `--nt` tokens, default 32, in GFLOPS and GB/s; at 2 to 8 tokens also the few-token kernel at every waves-per-workgroup count, `*` marking the chosen plan) |
| `selftest <model>` | GPU matrix kernels against a CPU reference decoder |
| `tokenize <model> <text>` | token ids |
| `kv-cmp <model> <file>` | next-token agreement, KL and perplexity of the 8-bit KV cache against f16, teacher-forced over a text file (`-n` tokens) |
| `golden <model> --write/--check <file>` | numeric regression check of the forward pass (see Golden logits) |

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
Prompt batches run both shares on the GPU, reading the same copy; a decode
step of several streams (up to 8) keeps the CPU's share on the CPU, which
reads each weight once for all of them (`cpu::matmat`).
`--gpu-only` turns this off. Weights also use the 256 MiB host-visible window
of VRAM, a separate heap that RADV reports beside the main one.

## Status (`/.well-known/llm-upstream-status`)

Requests that need the model queue first come, first served. Generations on
the resident model run together, up to `--parallel`; a decision request or a
model swap waits for them and runs alone. `GET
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

Llama 3.2 1B (117 tok/s generation, 965 prompt) was faster than Qwen2.5 1.5B
(96 / 706) in either quant. Qwen2.5 0.5B did not load when the testbed was
chosen (its 896-wide rows are not whole 256-column blocks); it does now, see
Speed.

## Golden logits

A numeric regression check of the whole forward pass. Run it before merging
a branch that touches a kernel or `src/model.rs`, and after merging two:

```bash
cargo build --release
scripts/golden.sh            # one PASS/FAIL line per model, non-zero exit on any failure
```

It needs the card to itself (stop `llama-server` and the testbed, inside the
GPU lock). For every `tests/golden/<model>.json` it teacher-forces the first
256 tokens of `tests/golden/passage.txt`: 140 as one batched prefill (the
batch kernels), 116 one token at a time (single-token matmuls, the fused QKV
store, flash-decode splits). A model fails when any of the golden's top-8
logits at any position moves by more than the tolerance, or the top-1 token
changes where the golden's top-2 margin is at least the tolerance.

```bash
vulcan golden <model> --check tests/golden/<model>.json   # one model
vulcan golden <model> --write tests/golden/<model>.json   # new golden (also --tol, --prefill, -n)
scripts/golden.sh --write [model...]                      # rewrite all, or add models by GGUF name
```

Goldens cover Llama 3.2 1B and 3B, Llama 3.1 8B (the CPU share of the FFN),
Qwen2.5 3B, Qwen3 4B, Phi-3 mini (Q4_0), Gemma 3 4B, Nemotron Mini 4B and
Granite 3.1 3B (MoE). The tolerance is 0.03 on every model, from measurements
on this card:

| | max \|Δlogit\| |
|---|---|
| repeat run | 0 (bit for bit, all nine, Granite too) |
| `VULCAN_NO_FUSE_STORE=1` (same math, other order) | 0, Qwen2.5 7.5e-3 |
| `--check --prefill 1`: decode kernels where the golden has batch ones | 2.3e-3 to 1.9e-2 (Qwen3); Granite 0.35 |
| bug: norm eps ×10 | 0.50 to 1.9, FAIL (4 of 6 tried); Gemma 3, Qwen2.5 (eps 1e-6) 1.1e-2, pass |
| bug: a flash-decode split drops one key | 0.12 to 9.3, FAIL (6 of 6 tried) |
| bug: first RoPE pair rotated by the second's angle | 0.72 to 11, FAIL (9 of 9) |
| bug: last RoPE pair rotated by the one before's angle | 2.5e-3 to 1.1e-2, pass (Granite fails) |

The last row is a bug that 256 positions barely exercise: the check sees
only what this sequence does. Granite is the twitchy one: its runs repeat
exactly, but a change of summation order can flip a near-tied choice of
experts and move logits by up to 0.35 (it does with the decode kernels in
place of the batch ones). A Granite-only failure with every dense model
passing is likely that; look at it, then rewrite its golden if the change is
intended. `--tol` on `--check` (`GOLDEN_ARGS="--tol 0.5"` for the script)
overrides the file's tolerance.

Regenerate goldens only on purpose (an intended numeric change, a new model),
from a commit that passes, and commit them with it; `source` in each file
records the commit. A full check evaluates for ~35 s in all; loading the nine
models (13 GB from the USB disk) makes it 4 to 5.5 minutes (230 and 330 s measured), ~30 s for the
six small ones from the page cache.

## Speed

Same card (R9 380, RADV), same file (Llama-3.2-3B-Instruct Q4_K_M), one process
on the GPU at a time, greedy, 512-token prompt and 128 generated tokens.
vulcan: `vulcan bench <model> -p 512 -n 128`. llama.cpp: its Vulkan backend
(`llama-server`, `-ngl 99`, build c5023daf6 from Nov 2025), read from the
`timings` of `/completion`.

| | prompt | generation |
|---|---:|---:|
| llama.cpp (Vulkan) | 278 tok/s | 41.3 tok/s |
| vulcan | 376 tok/s | 58.5 tok/s |
| | **+35%** | **+42%** |

Two vulcan runs agreed within 0.5%, three llama.cpp runs within 1.5%. The
llama.cpp build is old, so a current one may close part of the gap. Generation
is memory-bound: vulcan's matmul reaches about 165 GB/s of the card's 182.

Qwen2.5 0.5B Instruct, measured the same way (vulcan: mean of 3 runs;
llama.cpp: 3 runs after a warm-up):

| | Q4_K_M prompt | Q4_K_M generation | Q4_0 prompt | Q4_0 generation |
|---|---:|---:|---:|---:|
| llama.cpp (Vulkan) | 2090 tok/s | 113 tok/s | 2298 tok/s | 136 tok/s |
| vulcan | 1531 tok/s | 164 tok/s | 1557 tok/s | 181 tok/s |
| | −27% | **+45%** | −32% | **+33%** |

Its Q4_K_M file stores the 896-wide matrices as Q5_0 (loaded as Q8_0) and the
output projection as Q8_0, so it moves more bytes per token than the Q4_0
file. Prompt processing is slower than llama.cpp's on this model (not yet
looked into; the batch kernel was tuned on 3B shapes). Next-token log-probs on six prompts agree
with llama.cpp to 0.006 for the top token and 0.035 over the top 10, and 64
greedy tokens are identical on all six, in both quants.

Other numbers, no llama.cpp comparison (it cannot load these):

- Qwen3.5 kev 0.8B (Q8_0): 1086 tok/s prompt, 125 tok/s generation.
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
- Concurrent requests (`serve -c 8192`, streamed `/v1/chat/completions`,
  greedy, 128 tokens each, prompts of 116–532 tokens seen before):

  | streams | Llama 3.2 3B: total tok/s | per stream | kev 0.8B: total tok/s | per stream |
  |---:|---:|---:|---:|---:|
  | 1 | 59 | 59 | 118 | 119 |
  | 2 | 85 | 43 | 202 | 102 |
  | 4 | 151 | 39 | 313 | 81 |
  | 8 | 216 | 28 | 430 | 55 |

  One request at a time (before) gave 58 and 92–108 tok/s in total at every
  count. Every stream's text matches the same prompt run alone. Four new
  (uncached) prompts at once: Llama first tokens after 0.3/1.0/2.0/3.3 s
  (was 0.3/3.1/6.2/9.7), all done in 6.6 s (was 12.0); kev 0.13–1.2 s (was
  up to 4.4), done in 2.8 s (was 5.5). Prompts are still evaluated one at a
  time, and the other streams pause while one is.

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

Concurrent streams (`serve --parallel`, like the other models) decode as one
batch: the GPU's dense part is read once per step for all of them, and each
stream's cache hits run on the GPU while the CPU takes the rest. The CPU
experts are the cost that grows, since streams on different topics pick
different experts. `batchtest`, total tok/s: 1 stream 21, 2 streams 29,
4 streams 41, 6–8 streams 51. Through the live server with real chat
prompts: 18.5, 23 (2 clients), 29 (4), 37 (8). Each stream slot holds its
own DeltaNet state and PLE conv history, so 8 slots leave the expert cache
5 experts per layer instead of 12; single-stream speed did not measurably
change. Batched output matches llama.cpp as well as a stream alone does
(`logprobs --streams N`: 90/96 top-1, median 0.08 nats), but differs from
it in the same chaotic way: different matmul kernels sum in another order.

Limits:

- Context ≤ 2048 per stream. The full-attention layers use QSA (top-512
  groups of 4 tokens), which is exactly dense attention up to 2048 tokens;
  beyond that it is not implemented. `-c` sizes the shared cache, so
  `-c 8192` holds four full-length streams (more if they are shorter).
- It needs the whole card: nothing else can use the GPU beside it.
- Expert speed depends on the page cache. On a cold or crowded cache, expert
  reads go to disk and generation drops toward 11 tok/s.
- MTP heads (speculative decoding) are not used.

Diagnostics: `VULCAN_Q4_STATS=1` prints routing skew and the cache hit rate
at exit. `VULCAN_Q4_DUMP=1` prints intermediates like `llama-eval-callback`.
The hidden `vulcan exp-bench <model> [--hot N]` times the CPU experts alone.
`vulcan logprobs <model> <prompt> --force ids [--streams N]` prints
teacher-forced top-5 log-probabilities for comparisons, decoding in N
identical batched streams when asked. The hidden `batchtest` compares
batched greedy decoding against each stream alone; with
`VULCAN_BATCHTEST_SAME=1` every stream gets the same prompt and the rows
must stay bit-identical, which checks the per-slot state exactly.

## Supported

- Architectures: `llama`, `qwen2`, `qwen3`, `qwen35`, `qwen4exp` (Qwen 4,
  see above), `phi3`, `gemma3` (text only), `nemotron`, `granitemoe`.
- Weights: `Q4_K`, `Q6_K`, `Q4_0`, `Q8_0` and `Q5_0` matrices; `F16`/`BF16`/`F32`
  matrices (as f16 or f32); `F32` vectors; `IQ4_NL` for Qwen 4's n-gram
  table. Split GGUFs (`-00001-of-0000N`). `Q5_0` is rewritten as `Q8_0` at load, exactly (each weight is
  d·(q−16), q < 32). `Q4_0`/`Q5_0`/`Q8_0` rows need not be a multiple of 256
  columns (Qwen2.5 0.5B is 896 wide): the partial last block of each row is
  stored after the full ones and read by a tail path that pipelines for
  whole-block matrices compile out (`TAIL` in `shaders/matmul*.comp`).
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
  Being arithmetic-bound, its time follows the width it is compiled for, not
  the tokens used, so it is built in steps of 2 to 16 and of 4 to 32, and a
  chunk takes the narrowest that holds it.
- **Few-token kernel.** 2 to 8 tokens (prompt tails, chat follow-ups, decision
  trees) are still arithmetic-bound on this card: 4 tokens are about 6 VALU
  operations per weight, which take longer than the weight read. They get
  their own kernel (`shaders/matmul_small.comp`), built at every width from 2
  to 8. A workgroup is 2 to 4 waves that split the columns of the same 64 rows
  and add their sums in LDS, exactly one 256-column block per wave, so there
  are enough waves without the batch kernel's many column slices and reduce
  passes, and the waves share one CU's scalar cache for the activations. The
  wave count is 4 where it divides the blocks, else 3 or 2 (Gemma 3's 2560
  columns are 10 blocks: 4 waves left half of the last slice idle and made 4
  tokens slower than the batch kernel). The 8 groups of a block are unrolled
  for 4-wave workgroups at up to 4 tokens only; 2- and 3-wave workgroups ran
  5% slower unrolled. Q4_0 is not dequantized: `d * (sum(q * x) - 8 *
  sum(x))`, with the activation sums computed once per workgroup. ms per eval
  of N tokens (median of 15), before (batch kernel at width 4, 8, 16) and after
  (few-token kernel to 8, then the batch kernel at the exact width):

  | N | 2 | 3 | 4 | 5 | 6 | 8 | 12 | 16 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | Llama 3.2 3B | 21.3 | 21.6 | 21.9 | 28.5 | 28.8 | 29.4 | 46.7 | 47.7 |
  | | 17.1 | 18.3 | 19.7 | 21.2 | 23.2 | 26.9 | 39.0 | 47.8 |
  | Qwen2.5 3B | 20.9 | 21.2 | 21.6 | 28.7 | 28.9 | 29.6 | 46.7 | 47.8 |
  | | 17.1 | 18.3 | 19.7 | 21.6 | 23.3 | 27.1 | 38.8 | 47.8 |
  | Phi-3 mini (Q4_0) | 23.9 | 24.2 | 24.5 | 35.0 | 35.4 | 36.0 | 59.0 | 60.3 |
  | | 17.7 | 18.1 | 19.6 | 22.8 | 25.3 | 31.2 | 47.7 | 60.3 |
  | Gemma 3 4B | 26.2 | 26.6 | 27.0 | 35.0 | 35.4 | 36.2 | 56.4 | 57.9 |
  | | 22.2 | 23.8 | 25.7 | 27.5 | 29.6 | 34.0 | 47.4 | 58.1 |
  | Granite 3.1 3B-A800M (MoE) | 16.9 | 17.9 | 18.4 | 20.0 | 21.1 | 22.0 | 27.2 | 30.9 |
  | | 16.2 | 17.4 | 18.0 | 19.2 | 20.6 | 21.8 | 26.3 | 30.8 |

  8 tokens still cost 1.6x one: the multiply-adds alone are 8 per weight, and
  an unrolled 8-token kernel no longer fits the instruction cache. `vulcan
  matbench <model> --batch --nt N` times every waves-per-workgroup and slice
  count per matrix, but alone: in a layer q/k/v and gate/up run concurrently,
  which favours many small workgroups over what wins in isolation (one slice
  of 8 waves, say), so check a plan end to end before trusting it.

  It adds its sums in a different order than the batch kernel, so results
  move in the last bits (selftest: relative error ~3e-7 against the CPU, like
  the batch kernel). Dense models' greedy output stays the same, but a
  mixture of experts can route a near-tie the other way: on granite a 6-token
  prompt tail moves layer-0 router logits by 2e-6 and the last layer's by
  1e-3, and 18 tokens later layer 8's 8th and 9th experts, 1.7e-4 apart,
  swap, after which the greedy text diverges. With the batch kernel instead
  the output is bit-identical to before.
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
- **Batched decoding across requests.** Generation reads every weight once
  per token whatever the batch, so concurrent streams are decoded as one
  batch: each step evaluates one token per stream (`Model::eval_step`), and 4
  tokens cost about what 1 does (Llama 3B: 23 vs 16 ms; kev: 12 vs 8 ms).
  Each request reserves a contiguous range of the KV cache when it starts:
  its prompt plus `max_tokens` (minus one: the last token is never
  evaluated), or the whole context when it sets no limit, so no stream ever
  gets less than it would alone. The range goes where the cache already
  holds a useful part of the prompt (16+ tokens), else at the lowest free
  position (first fit, 64-aligned). A request that does not fit waits; later
  ones may go ahead only if their limit makes them end before the first
  waiting one could start anyway (counting every running stream as running
  to its limit), so it is never delayed. A stream runs in a sequence slot
  (its recurrent state on hybrid models, and its row of logits); slot 0 is
  always at position 0, and a stream alone there takes the single-stream
  path unchanged. A token reaches its range through the branch gaps (the
  first gap jumps to the range, the second sets the causal count), so flash
  attention needs no change; the KV store maps the token's own position the
  same way. A new request's prompt is evaluated on its own, then joins the
  batch; each stream samples with its own parameters, on its own core.
  Batching pays from 2 streams on dense models, including those whose FFN
  is split with the CPU; a mixture of experts (Granite) reads each token's
  own experts, so 2 streams cost two single-token steps and are run that
  way, batched from 3. Qwen 4's dense part is shared, so it batches from 2. Its batched output can differ from a stream run
  alone: grouping tokens by expert changes the order of the sums (~2e-3), as
  in its prompt batches.
- **Prefix cache.** When a request is about to drop 128 or more cached tokens,
  the KV cache for them is first copied to system RAM; a later prompt that
  shares at least 16 more tokens with a saved prefix than with the live cache
  gets it copied back over PCIe (tens of ms per 1000 tokens) into whichever
  range it runs in, instead of prefilling it; so does a cached range that
  another request is about to overwrite. Least recently used snapshots go
  first. A hybrid (recurrent) model's state cannot be truncated, so its
  snapshots also hold the recurrent state and are restored only whole; each
  prompt of 65+ new tokens saves one at its last 32-token chunk boundary
  before its last token, where a repeat (or a chat's next turn) starts. The
  chunks are the ones evaluated anyway, so it costs only the copy (~2.5 ms
  for kev).
- **Fused residual + norm** (`shaders/addnorm.comp`): the sliced matmul's
  partial sums, the residual add and the next RMSNorm/LayerNorm in one
  dispatch, since each barrier-separated stage costs the GPU ~10 µs of idle.

## Limits

- No tool calls or JSON-schema output (llama-server without `--jinja` has neither).

- Generations run side by side up to `--parallel` (default 8), as long as
  each fits its prompt plus `max_tokens` (`num_predict`) in the context
  beside the others (`-c`); one that does not fit, or sets no limit (it
  reserves the whole context, as it may use it alone), waits for room. A new
  prompt is evaluated while the others pause. Decisions run alone. One model
  is resident at a time. Swapping costs the load time: 2–6 s from the page
  cache, disk speed otherwise (~20 s per 2 GB from the USB Seagate).
- The server has no authentication. It rejects browser requests from non-local
  origins; keep it bound to localhost.
- Output matches llama.cpp token for token on the test prompts, except where two
  tokens are within rounding error of each other.
