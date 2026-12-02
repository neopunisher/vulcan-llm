# LFM2 decision models (d1, d1-omni): findings

Status: **CPU reference decoder works** (`src/lfm2.rs`, `vulcan lfm2 ...`). GPU port not started.

## What Ollama ships

| Tag | Format | Size | Usable here |
|-----|--------|------|-------------|
| `d1:3b` = `d1:latest` | GGUF Q8_0 (`from: d1:3b-q8_0`) + mmproj (856 MB, not fetched) | 2.87 GB | yes |
| `d1:2b` | **MLX safetensors** (424 per-tensor layers, `runner: mlx`), not a GGUF | 3.85 GB | no GGUF; would need a safetensors loader and MLX's quantization layout |
| `d1-omni:600m` = `latest` | GGUF Q8_0 + mmproj BF16 (442 MB, vision/audio, not fetched) | 407 MB | yes (text path) |

Fetch: manifest `https://registry.ollama.ai/v2/library/<name>/manifests/<tag>` (send
`Accept: application/vnd.docker.distribution.manifest.v2+json`), the layer whose mediaType ends `.model` is the
GGUF at `/v2/library/<name>/blobs/<digest>`. Downloaded to `/mnt/seagate/Code/models/ollama-dl/`:
`d1-3b-q8_0.gguf`, `d1-omni-600m-q8_0.gguf` (network was fast, ~100 MB/s).

## Two different models on one trunk

`general.architecture = lfm2` in both, but:

| | d1:3b (`lfm2.decision.type = lfm2-d1`) | d1-omni:600m (`lfm2-d1-omni`) |
|---|---|---|
| base | LFM2.5-VL-3B | LFM2.5-Encoder-350M + decision head |
| attention | causal | **bidirectional** (`lfm2.attention.causal = false`) |
| layers | 30: `ccAccAcccAcccAcccAcccAccAccAcc` (c = short conv, A = GQA; 22 conv + 8 attn) | trunk 16: `cc A cc A cc A c A c A c A c c` pattern by `head_count_kv` (10 conv + 6 attn, attn at 2,5,8,10,12,14), plus 2 head blocks (16, 17) |
| d_model / heads / kv heads / head_dim | 2048 / 32 / 8 / 64 | 1024 / 16 / 8 / 64 |
| FFN | SwiGLU 10752 | SwiGLU 4608 (trunk); head blocks ReLU 4096 |
| vocab | 128000 (bos `<|startoftext|>`=124894, eos `<|im_end|>`=124900) | 65536 (bos 1, mask 16, eos 7) |
| LM head | tied `token_embd` (no `output.weight`) | none, `cls.*` instead |
| readout | next-token logits | scalar score per `<|mask|>` marker |

Common: RoPE base 1e6 (split-half / `rotate_half` pairing, rotates the whole head), RMS eps 1e-5,
`shortconv.l_cache = 3`, context 32768 (d1) / 128000 (omni), `general.file_type = 7` (Q8_0).
Layer kind is given by `lfm2.attention.head_count_kv[il]`: 0 = short-conv layer, n = attention with n KV heads.
The d1 GGUF has no `rope_freqs`, no per-layer-type key, no decision temperatures.

## Tensor layout (ggml dims are `[in, out]`, so `[1024, 3072]` is 3072 rows of 1024)

Types: matrices Q8_0 (type 8), everything 1-D (norms, biases, conv taps, `token_types`) F32 (type 0).

Global: `token_embd.weight` [d, vocab] Q8_0 (tied head), `token_embd_norm.weight` [d]
(this is HF's `embedding_norm`, applied **after the last block**, as the final RMSNorm).

Short-conv block `blk.N`: `attn_norm.weight` (the operator norm), `shortconv.in_proj.weight` [d, 3d],
`shortconv.conv.weight` [3, d] (element (channel c, tap k) at `c*3+k`), `shortconv.out_proj.weight` [d, d],
`ffn_norm.weight`, `ffn_gate.weight` (=w1) [d, ff], `ffn_up.weight` (=w3) [d, ff], `ffn_down.weight` (=w2) [ff, d].

Attention block: same norms/FFN, plus `attn_q.weight` [d, d], `attn_k.weight`, `attn_v.weight` [d, kv·64],
`attn_output.weight`, `attn_q_norm.weight` / `attn_k_norm.weight` [64] (RMSNorm per head, shared across heads,
applied before RoPE).

d1-omni only:
- `token_types.weight` [1024, 3]: one row per question type (0 choice, 1 score, 2 noul), added to every trunk hidden state before the head.
- `blk.16`, `blk.17` (counted in `block_count = 18`; `lfm2.decision.block_count = 2`): `attn_norm.{weight,bias}` (LayerNorm 1), `attn_qkv.{weight,bias}` [1024, 3072] fused q|k|v,
  `attn_output.{weight,bias}`, `ffn_norm.{weight,bias}` (LayerNorm 2), `ffn_up.{weight,bias}` [1024, 4096] (linear1),
  `ffn_down.{weight,bias}` [4096, 1024] (linear2). This is `nn.TransformerEncoderLayer(norm_first=True)`, ReLU, 16 heads of 64, no positions, no final LN.
- Scorer: `cls.norm.{weight,bias}` (LayerNorm) -> `cls.weight` [1024,1024] + `cls.bias` -> GELU (erf) -> `cls.output.weight` [1024] + `cls.output.bias` [1] -> one logit.
- The ordering `cls.norm`, `cls.weight`, `cls.output` follows rust-cev's `scorer.0/1/3`.

## Metadata keys beyond the usual

- `lfm2.decision.type` (`lfm2-d1` | `lfm2-d1-omni`), `lfm2.decision.block_count` (omni: 2).
- `lfm2.attention.layer_norm_epsilon` (omni: head LayerNorm eps 1e-5), `lfm2.attention.causal`.
- omni temperatures: `lfm2.decision.temperature.{choice,score,noul}` (base 1.0) and bucketed
  `choice.2` 1.747, `choice.3_5` 1.400, `choice.6_10` 1.175, `choice.11` (11+) 1.373, `noul.2` 1.666,
  `score.3_5` 1.730, `score.6_10` 1.0. Bucket by number of options; fall back to the base key. Logits are divided by it.
- `tokenizer.chat_template.systemone` (+ `tokenizer.chat_templates = ["systemone"]`): the decision prompt as a Jinja template
  (variables: `state`, `instructions`, `type`, `options[{key,label,description}]`, `images`, `sep`, `mark_state`, ...).
  Both files match rust-cev's prompts (`prompt/d1.rs`, `prompt/omni.rs`), see below.
- `tokenizer.ggml.pre = lfm2` is the Llama-3 pre-tokenizer regex (what llama.cpp does); vulcan's tokenizer needed a one-word addition for it.

## The decision readout

**d1** (causal LM): prompt `<|startoftext|><|im_start|>user\n{state}\n\n\nQUESTION:\n{instructions}...<|im_end|>\n<|im_start|>assistant\n`,
state a string verbatim or pretty JSON (indent 2); a null state drops the state and `QUESTION:`. Question blocks:
- choice: `\n\nOptions:\n{code} {description or key with _ -> space}` per line, `\n\nReply with the option code only.` Codes: the labels if all single letters, else `A`.., else `00`..
- noul: optional `\nYes: {d}\nNo: {d}` (when any option has a description), `\n\nReply with yes or no only.`
- score: `\n\n{i} {description}\n` per level, `\nReply with a single digit 0-N only.`

Read the last position's logits: choice = max over `code` / ` code` tokens; noul = max over `yes/Yes/YES` vs `no/No/NO`; score = digit tokens `0`..`9`.
Softmax over the selected logits gives the probabilities.

**d1-omni** (bidirectional, one pass per question): the record is
`<|startoftext|> <|reserved_7|> state <|reserved_8|> instructions {<|reserved_9|> <|mask|> option <|reserved_10|>}* <|reserved_11|>`,
option texts `key: description` (choice), `level i: description` (score), `false: no, the statement does not hold` / `true: yes, the statement holds` (noul, in `[false, true]` order).
State: string verbatim, else Python-style `json.dumps` (`", "` and `": "` separators). Token budget per the reference (`budget()`).
Hidden states at each `<|mask|>` (after head blocks) -> scorer -> one logit per option, divided by the temperature; softmax gives the probabilities. No hidden-state probes of cev's adapters are exposed yet but `Omni::trunk.encode` returns the trunk hidden states.

## Code

`src/lfm2.rs` (CPU only, f32 with on-the-fly dequantization of Q8_0/F16/BF16/F32 rows, rayon):

```rust
pub trait Readout {                      // what src/decide.rs should call
    fn name(&self) -> &str;
    fn max_options(&self, kind: Kind) -> usize;
    fn logits(&self, state: &Value, q: &Question) -> Result<Vec<f32>>;   // one per option; noul = [false, true]
    fn probs(&self, state: &Value, q: &Question) -> Result<Vec<f32>>;    // softmax of logits
}
pub struct D1<'a,'g>   { model: &Lfm2, tok: &Tokenizer }    // d1: LM logits of codes / yes-no / digits
pub struct Omni<'a,'g> { trunk: &Lfm2, head: DecisionHead, tok: &Tokenizer, .. }  // d1-omni
```
`Lfm2::forward(&mut State, ids)` is incremental for the causal model (conv layers keep their last 2 inputs, attention layers a KV cache),
`Lfm2::encode(ids)` is the whole-sequence bidirectional trunk (centred 3-tap conv `w0·x[t-1] + w1·x[t] + w2·x[t+1]`, no mask).

CLI (hidden): `vulcan lfm2 selftest <model>`, `vulcan lfm2 top <model> <text>` (top-10 next-token log-probs),
`vulcan lfm2 decide <model> '<{"state":..,"questions":{..}}>'`. Model arg: path or part of a file name under `$VULCAN_MODELS` (searched recursively).

Hooks outside the new file: `mod lfm2;`, a hidden `Lfm2` subcommand and its match arm in `src/main.rs`, and `| "lfm2"` in the pre-tokenizer match in `src/tokenizer.rs`.

## Verification

- **d1:3b vs llama.cpp** (build c5023daf6, CPU, same GGUF): next-token log-probs match. For "The capital of France is Paris, and the capital of Italy is": top-8 token ids identical (` Rome` -0.0103 vs -0.0104), tails within ~0.05. For a noul prompt: `yes` -0.0179 vs -0.018, `no` -4.475 vs -4.468, `Yes` -5.914 vs -5.896. For a 2-option choice prompt: B -0.2947 vs -0.293, A -1.5635 vs -1.567. Residual differences are llama.cpp quantizing activations to Q8_0 for its dot products; vulcan keeps f32 activations.
- d1:3b internal: chunked prefill == single pass, prefix hidden states independent of later tokens (both exactly 0 difference), greedy continuation " Rome, and the capital of".
- **d1-omni has no independent reference.** llama.cpp (this build) is causal-only for lfm2 and cannot load the head blocks. What was checked: the shared conv/attention/FFN code is the path validated on d1:3b (only the conv taps' alignment and the mask differ), and the end result is behaviourally right: `vulcan lfm2 selftest d1-omni` gives P(true)=0.993 for "is the sky blue", refund request 0.999 vs 0.014 for a happy customer, billing 1.000 for a double charge (still 0.966 when billing is listed last), score furious 0.999 vs calm 0.999 on level 0. That would not happen with a wrong head or misaligned markers, but small numerical errors (e.g. a wrong temperature bucket) would not show. The rust-cev implementation is the specification; a numerical diff against its outputs (or the HF checkpoint) is the missing check.
- Speed (12 cores, f32): d1-omni 6 questions in 2.2 s; d1:3b about 1.5 s per question (~50 token prompt).

## Not done / next

- **GPU port.** Not started. The CPU path is already fast enough for d1-omni (0.4 s/question). Needs Q8_0 matmul (the other session's `Fmt::Q80` has landed in `src/repack.rs`) plus new kernels: short conv (in_proj -> b·u -> 3-tap depthwise with a 2-row state -> c· -> out_proj), per-head q/k RMSNorm before RoPE, a non-causal attention flag, and for omni the LayerNorm/bias/ReLU head blocks and the scorer. d1:3b is 2.9 GB, fits in the 4 GB card with a small KV cache (only 8 attention layers x 8 kv heads x 64).
- Not wired into `src/decide.rs` / `serve` (per instructions). `Readout` is the seam; `decide.rs` also needs the per-model chat prompt, which `D1`/`Omni` build themselves, and the glue from its question types.
- Images and audio (needs the mmproj GGUFs and SigLIP2 / FastConformer), `d1:2b` (MLX safetensors), debiasing/permutation for d1 (cev applies it for causal LMs, `Debias::None` for omni).
- Quantizations other than Q8_0/F16/BF16/F32 are rejected with a message.
