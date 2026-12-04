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
| `matbench <model>` | single-token matmul bandwidth per matrix and slice count (`--batch`: the prompt kernel at `--nt` tokens, default 32, in GFLOPS and GB/s; at 2 to 8 tokens also the few-token kernel at every waves-per-workgroup count, `*` marking the chosen plan) |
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
