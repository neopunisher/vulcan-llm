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
| `matbench <model>` | single-token matmul bandwidth per matrix and slice count (`--batch`: the 32-token prompt kernel, in GFLOPS) |
| `selftest <model>` | GPU matrix kernels against a CPU reference decoder |
| `tokenize <model> <text>` | token ids |

`-c` sets the context length (default 2048). `--vram-limit` caps VRAM use.
`--prefix-cache` sets the system RAM (MiB, default 512, 0 = off) for saved
KV-cache prefixes (see Design).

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

## Supported

- Architectures: `llama`, `qwen2`, `qwen3`, `phi3`, `gemma3` (text only),
  `nemotron`, `granitemoe`.
- Weights: `Q4_K`, `Q6_K`, `Q4_0` matrices, `F32` vectors.
- Tokenizers: byte-level BPE (Llama 3, Qwen2, Granite) and SentencePiece.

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
  way, batched from 3. Its batched output can differ from a stream run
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
