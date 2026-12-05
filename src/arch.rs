//! What differs between the supported model families, read from GGUF metadata.

use crate::gguf::Gguf;
use crate::repack;
use anyhow::{bail, ensure, Context, Result};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Family {
    Llama,
    Qwen2,
    Qwen3,
    Nemotron,
    Phi3,
    Gemma3,
    GraniteMoe,
    /// Qwen3.5: Gated DeltaNet layers with a full-attention layer every `interval`
    Qwen35,
    /// Qwen 4 (`qwen4exp`): Qwen3.5's hybrid with hyper-connections (several
    /// residual streams), routed + shared experts, n-gram embeddings and sparse
    /// attention. See model/qwen4.rs.
    Qwen4,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Ffn {
    /// down(silu(gate(x)) * up(x))
    SiluGate,
    /// down(gelu(gate(x)) * up(x))
    GeluGate,
    /// down(relu(up(x))^2)
    ReluSquared,
    /// `up` holds both halves: down(silu(first) * second)
    FusedGate,
    /// top-k of n experts, each a SiluGate network
    Experts { n: usize, used: usize },
}

/// Gated DeltaNet layer geometry (Qwen3.5).
#[derive(Debug, Clone, Copy)]
pub struct Ssm {
    pub conv_k: usize,
    pub dk: usize,
    pub nk: usize,
    pub nv: usize,
    pub dv: usize,
    pub interval: usize,
}

impl Ssm {
    pub fn key_dim(&self) -> usize {
        self.nk * self.dk
    }
    pub fn value_dim(&self) -> usize {
        self.nv * self.dv
    }
    pub fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }
}

/// One set of rotary frequencies (radians per position) and the factor applied
/// to the rotated values.
#[derive(Debug, Clone)]
pub struct Rope {
    pub freq: Vec<f32>,
    pub scale: f32,
}

#[derive(Debug, Clone)]
pub struct Arch {
    pub family: Family,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub n_vocab: usize,
    pub n_ctx_train: usize,
    pub norm_eps: f32,
    /// LayerNorm with bias instead of RMSNorm
    pub layer_norm: bool,
    pub ffn: Ffn,
    /// RoPE pairs dimension i with i + rope_dim/2 (otherwise with i + 1)
    pub rope_split: bool,
    /// leading dimensions of each head that are rotated
    pub rope_dim: usize,
    pub ropes: Vec<Rope>,
    pub attn_scale: f32,
    pub embd_scale: f32,
    /// logits are divided by this
    pub logit_scale: f32,
    pub residual_scale: f32,
    /// sliding attention window of the local layers
    pub window: Option<usize>,
    /// recurrent layers, when the model is a hybrid
    pub ssm: Option<Ssm>,
    /// the attention query projection also yields a sigmoid gate on its output
    pub attn_gate: bool,
}

impl Arch {
    /// Whether layer `il` is attention (all layers, unless the model is a hybrid).
    pub fn is_attn(&self, il: usize) -> bool {
        self.ssm.is_none_or(|s| (il + 1) % s.interval == 0)
    }

    /// Which RoPE table and attention window layer `il` uses.
    pub fn layer(&self, il: usize) -> (usize, Option<usize>) {
        // Gemma 3: every sixth layer sees everything, with its own frequencies.
        if self.family == Family::Gemma3 && il % 6 != 5 { (1, self.window) } else { (0, None) }
    }

    pub fn from_gguf(g: &Gguf, n_ctx: usize) -> Result<Self> {
        let name = g.s("general.architecture").context("no architecture in GGUF")?;
        let family = match name {
            "llama" => Family::Llama,
            "qwen2" => Family::Qwen2,
            "qwen3" => Family::Qwen3,
            "nemotron" => Family::Nemotron,
            "phi3" => Family::Phi3,
            "gemma3" => Family::Gemma3,
            "granitemoe" => Family::GraniteMoe,
            "qwen35" => Family::Qwen35,
            "qwen4exp" => Family::Qwen4,
            o => bail!("unsupported architecture {o}"),
        };
        let key = |k: &str| format!("{name}.{k}");
        let u = |k: &str| g.u(&key(k)).map(|v| v as usize);
        let f = |k: &str| g.f(&key(k));

        let n_embd = u("embedding_length")?;
        let n_head = u("attention.head_count")?;
        let n_kv = u("attention.head_count_kv").unwrap_or(n_head);
        let head_dim = u("attention.key_length").unwrap_or(n_embd / n_head);
        let tok_embd = g.tensor("token_embd.weight").context("no token_embd.weight")?;
        let rope_dim = u("rope.dimension_count").unwrap_or(head_dim);
        let layer_norm = family == Family::Nemotron;
        let eps_key = if layer_norm { "attention.layer_norm_epsilon" } else { "attention.layer_norm_rms_epsilon" };
        let ffn = match family {
            Family::Nemotron => Ffn::ReluSquared,
            Family::Phi3 => Ffn::FusedGate,
            Family::Gemma3 => Ffn::GeluGate,
            Family::Qwen4 => Ffn::Experts { n: u("expert_count")?, used: u("expert_used_count")? },
            Family::GraniteMoe => {
                ensure!(u("expert_shared_feed_forward_length").unwrap_or(0) == 0, "shared experts are not supported");
                Ffn::Experts { n: u("expert_count")?, used: u("expert_used_count")? }
            }
            _ => Ffn::SiluGate,
        };

        // Per-dimension divisors of the frequencies, when the file carries them.
        let factors = |tensor: &str| -> Result<Option<Vec<f32>>> {
            let Some(t) = g.tensor(tensor) else { return Ok(None) };
            ensure!(t.n_elems() as usize == rope_dim / 2, "{tensor}: unexpected size");
            let mut v = vec![0.0; rope_dim / 2];
            repack::dequantize_row(t.ty, g.data(t), &mut v)?;
            Ok(Some(v))
        };
        let rope = |base: f32, freq_scale: f32, factors: Option<&[f32]>, scale: f32| Rope {
            freq: (0..rope_dim / 2)
                .map(|i| freq_scale * base.powf(-2.0 * i as f32 / rope_dim as f32) / factors.map_or(1.0, |v| v[i]))
                .collect(),
            scale,
        };
        let base = f("rope.freq_base").unwrap_or(10000.0);
        let scaling = g.s(&key("rope.scaling.type")).unwrap_or("none");
        let ropes = match family {
            Family::Gemma3 => {
                ensure!(matches!(scaling, "none" | "linear"), "unsupported RoPE scaling {scaling}");
                let factor = if scaling == "linear" { f("rope.scaling.factor").unwrap_or(1.0) } else { 1.0 };
                vec![rope(base, 1.0 / factor, None, 1.0), rope(10000.0, 1.0, None, 1.0)]
            }
            Family::Phi3 => {
                // LongRoPE: separate factors once the context outgrows the original.
                let original = u("rope.scaling.original_context_length").unwrap_or(usize::MAX);
                let which = if n_ctx > original { "rope_factors_long.weight" } else { "rope_factors_short.weight" };
                let v = factors(which)?;
                vec![rope(base, 1.0, v.as_deref(), f("rope.scaling.attn_factor").unwrap_or(1.0))]
            }
            _ => {
                let v = factors("rope_freqs.weight")?;
                ensure!(scaling == "none" || v.is_some(), "unsupported RoPE scaling {scaling}");
                vec![rope(base, 1.0, v.as_deref(), 1.0)]
            }
        };

        let a = Arch {
            family,
            n_layer: u("block_count")?,
            n_embd,
            n_ff: if family == Family::Qwen4 { u("expert_feed_forward_length")? } else { u("feed_forward_length")? },
            n_head,
            n_kv,
            head_dim,
            n_vocab: tok_embd.dims[1] as usize,
            n_ctx_train: u("context_length")?,
            norm_eps: f(eps_key).context("no norm epsilon")?,
            layer_norm,
            ffn,
            rope_split: !matches!(family, Family::Llama | Family::GraniteMoe),
            rope_dim,
            ropes,
            attn_scale: f("attention.scale").unwrap_or(1.0 / (head_dim as f32).sqrt()),
            embd_scale: match family {
                Family::Gemma3 => (n_embd as f32).sqrt(),
                _ => f("embedding_scale").unwrap_or(1.0),
            },
            logit_scale: f("logit_scale").unwrap_or(1.0),
            residual_scale: f("residual_scale").unwrap_or(1.0),
            // Phi-3 files carry a window that llama.cpp also ignores.
            window: if family == Family::Gemma3 { u("attention.sliding_window").ok() } else { None },
            ssm: if matches!(family, Family::Qwen35 | Family::Qwen4) {
                let nv = u("ssm.time_step_rank")?;
                Some(Ssm {
                    conv_k: u("ssm.conv_kernel")?,
                    dk: u("ssm.state_size")?,
                    nk: u("ssm.group_count")?,
                    nv,
                    dv: u("ssm.inner_size")? / nv,
                    interval: u("full_attention_interval")?,
                })
            } else {
                None
            },
            attn_gate: matches!(family, Family::Qwen35 | Family::Qwen4),
        };
        if let Some(m) = a.ssm {
            ensure!(m.dk == 128 && m.dv == 128, "delta-rule head sizes {}x{} unsupported (128x128 only)", m.dk, m.dv);
            ensure!(m.nv % m.nk == 0 && m.conv_k >= 2 && m.conv_k <= 8, "unsupported delta-rule shape");
        }
        ensure!(head_dim % 8 == 0 && head_dim <= 256, "head dimension {head_dim} unsupported");
        ensure!(rope_dim % 2 == 0 && rope_dim <= head_dim, "RoPE dimension {rope_dim} unsupported");
        ensure!(rope_dim == head_dim || a.rope_split, "partial adjacent-pair RoPE is not supported");
        ensure!(n_head % n_kv == 0 && n_embd % 4 == 0 && a.n_ff % 4 == 0, "unsupported shape");
        Ok(a)
    }
}
