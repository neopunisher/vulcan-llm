//! The two GGUF tokenizer families used by the supported models, matched to
//! llama.cpp: byte-level BPE ("gpt2") and SentencePiece ("llama"), plus each
//! model's chat format.

use crate::gguf::{Gguf, Value};
use anyhow::{bail, ensure, Context, Result};
use fancy_regex::Regex;
use std::collections::{BinaryHeap, HashMap};

const LLAMA3_PRE: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN2_PRE: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// Applied in order; each pattern splits the pieces left by the one before.
const REFACT_PRE: [&str; 2] =
    [r"\p{N}", r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"];

/// Qwen3.5: letters take combining marks, and punctuation runs absorb a trailing "/".
const QWEN35_PRE: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

const QWEN25_SYSTEM: &str = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";

/// SentencePiece's visible space.
const SPACE: char = '\u{2581}';

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Template {
    Llama3,
    ChatMl,
    DeepSeek,
    Gemma,
    Phi3,
    Granite,
    Nemotron,
}

enum Kind {
    Bpe {
        pre: Vec<Regex>,
        ranks: HashMap<(String, String), u32>,
        byte_to_char: [char; 256],
        char_to_byte: HashMap<char, u8>,
        /// a pre-token that is itself in the vocabulary is emitted whole, without merges (llama.cpp's ignore_merges)
        whole_words: bool,
    },
    Spm { scores: Vec<f32>, add_space_prefix: bool },
}

pub struct Tokenizer {
    tokens: Vec<String>,
    ids: HashMap<String, u32>,
    kind: Kind,
    /// special tokens, longest first, with whether untrusted text may match them
    specials: Vec<(String, u32, bool)>,
    hidden: Vec<bool>,
    template: Template,
    default_system: Option<&'static str>,
    bos: u32,
    add_bos: bool,
    pub stop: Vec<u32>,
}

pub struct Message {
    pub role: String,
    pub content: String,
}

fn byte_chars() -> [char; 256] {
    // GPT-2: printable bytes map to themselves, the rest to U+0100 onwards.
    let mut map = ['\0'; 256];
    let mut extra = 0u32;
    for b in 0..256u32 {
        let printable = matches!(b, 33..=126 | 161..=172 | 174..=255);
        map[b as usize] = char::from_u32(if printable {
            b
        } else {
            extra += 1;
            255 + extra
        })
        .unwrap();
    }
    map
}

/// Candidate SentencePiece merge: highest score first, then leftmost.
#[derive(PartialEq)]
struct Bigram {
    score: f32,
    left: usize,
    len: usize,
}

impl Eq for Bigram {}

impl Ord for Bigram {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.score.total_cmp(&o.score).then(o.left.cmp(&self.left))
    }
}

impl PartialOrd for Bigram {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let model = g.s("tokenizer.ggml.model").unwrap_or("?");
        let strs = |k: &str| -> Result<Vec<String>> {
            let a = g.get(k).and_then(Value::as_arr).with_context(|| format!("missing {k}"))?;
            Ok(a.iter().filter_map(|v| v.as_str().map(String::from)).collect())
        };
        let flag = |k: &str| g.get(k).and_then(Value::as_u64).map(|v| v != 0);
        let tokens = strs("tokenizer.ggml.tokens")?;
        let ids: HashMap<String, u32> = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let types = g.get("tokenizer.ggml.token_type").and_then(Value::as_arr).context("missing token types")?;
        let types: Vec<u64> = types.iter().filter_map(Value::as_u64).collect();
        ensure!(types.len() == tokens.len(), "token type count mismatch");

        let kind = match model {
            "gpt2" => {
                let pre = g.s("tokenizer.ggml.pre").unwrap_or("?");
                let patterns: Vec<&str> = match pre {
                    "llama-bpe" | "lfm2" => vec![LLAMA3_PRE],
                    "qwen2" => vec![QWEN2_PRE],
                    "qwen35" | "qwen4" => vec![QWEN35_PRE],
                    "refact" => REFACT_PRE.to_vec(),
                    o => bail!("unsupported pre-tokenizer {o}"),
                };
                let ranks = strs("tokenizer.ggml.merges")?
                    .iter()
                    .enumerate()
                    .filter_map(|(i, m)| m.split_once(' ').map(|(a, b)| ((a.to_string(), b.to_string()), i as u32)))
                    .collect();
                let byte_to_char = byte_chars();
                let char_to_byte = byte_to_char.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
                let pre = patterns.into_iter().map(Regex::new).collect::<std::result::Result<_, _>>()?;
                Kind::Bpe { pre, ranks, byte_to_char, char_to_byte, whole_words: g.s("tokenizer.ggml.pre") == Some("qwen4") }
            }
            "llama" => {
                let a = g.get("tokenizer.ggml.scores").and_then(Value::as_arr).context("missing token scores")?;
                let scores = a.iter().filter_map(Value::as_f32).collect::<Vec<_>>();
                ensure!(scores.len() == tokens.len(), "token score count mismatch");
                Kind::Spm { scores, add_space_prefix: flag("tokenizer.ggml.add_space_prefix").unwrap_or(true) }
            }
            o => bail!("unsupported tokenizer {o}"),
        };

        // 2 = unknown, 3 = control, 4 = user defined
        let mut specials: Vec<(String, u32, bool)> = (0..tokens.len())
            .filter(|&i| matches!(types[i], 2..=4) && !tokens[i].is_empty())
            .map(|i| (tokens[i].clone(), i as u32, types[i] == 4))
            .collect();
        specials.sort_by_key(|s| std::cmp::Reverse(s.0.len()));
        let hidden = types.iter().map(|&t| t == 3).collect();

        let jinja = g.s("tokenizer.chat_template").unwrap_or("");
        let template = if jinja.contains("<｜User｜>") {
            Template::DeepSeek
        } else if jinja.contains("<start_of_turn>") {
            Template::Gemma
        } else if jinja.contains("<|start_of_role|>") {
            Template::Granite
        } else if jinja.contains("<extra_id_1>") {
            Template::Nemotron
        } else if jinja.contains("<|im_start|>") {
            Template::ChatMl
        } else if jinja.contains("<|assistant|>") {
            Template::Phi3
        } else {
            Template::Llama3
        };
        let bos = g.u("tokenizer.ggml.bos_token_id").or_else(|_| g.u("tokenizer.ggml.eos_token_id"))? as u32;
        let mut stop = vec![g.u("tokenizer.ggml.eos_token_id")? as u32];
        let mut stop_names =
            vec!["<|end_of_text|>", "<|eom_id|>", "<|eot_id|>", "<|im_end|>", "<|endoftext|>", "<end_of_turn>", "<|end|>"];
        if template == Template::Nemotron {
            stop_names.push("<extra_id_1>");
        }
        stop.extend(stop_names.iter().filter_map(|n| ids.get(*n)));
        stop.sort_unstable();
        stop.dedup();
        Ok(Self {
            add_bos: flag("tokenizer.ggml.add_bos_token").unwrap_or(true),
            default_system: jinja.contains("You are Qwen").then_some(QWEN25_SYSTEM),
            tokens,
            ids,
            kind,
            specials,
            hidden,
            template,
            bos,
            stop,
        })
    }

    /// `parse_special` turns literal "<|eot_id|>"-style text into control
    /// tokens. Never set it for untrusted content.
    pub fn encode(&self, text: &str, parse_special: bool) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        self.encode_into(text, parse_special, true, &mut out)?;
        Ok(out)
    }

    /// `after_special`: the text starts the prompt or follows a special token.
    fn encode_into(&self, text: &str, parse_special: bool, mut after_special: bool, out: &mut Vec<u32>) -> Result<()> {
        let mut start = 0;
        let mut i = 0;
        while i < text.len() {
            let rest = &text[i..];
            let found = self.specials.iter().find(|(s, _, user)| (parse_special || *user) && rest.starts_with(s.as_str()));
            if let Some((s, id, _)) = found {
                self.encode_plain(&text[start..i], after_special, out)?;
                out.push(*id);
                after_special = true;
                i += s.len();
                start = i;
            } else {
                i += rest.chars().next().map_or(1, char::len_utf8);
            }
        }
        self.encode_plain(&text[start..], after_special, out)
    }

    fn encode_plain(&self, text: &str, after_special: bool, out: &mut Vec<u32>) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        match &self.kind {
            Kind::Bpe { pre, ranks, byte_to_char, whole_words, .. } => {
                let mut words = vec![text];
                for re in pre {
                    let mut next = Vec::new();
                    for w in words {
                        let mut end = 0;
                        for m in re.find_iter(w) {
                            let m = m?;
                            if m.start() > end {
                                next.push(&w[end..m.start()]);
                            }
                            next.push(m.as_str());
                            end = m.end();
                        }
                        if end < w.len() {
                            next.push(&w[end..]);
                        }
                    }
                    words = next;
                }
                for word in words {
                    if *whole_words {
                        let mapped: String = word.bytes().map(|b| byte_to_char[b as usize]).collect();
                        if let Some(&id) = self.ids.get(&mapped) {
                            out.push(id);
                            continue;
                        }
                    }
                    let mut parts: Vec<String> = word.bytes().map(|b| byte_to_char[b as usize].to_string()).collect();
                    while parts.len() > 1 {
                        let best = (0..parts.len() - 1)
                            .filter_map(|i| {
                                // borrow-free lookup keeps this simple; words are short
                                ranks.get(&(parts[i].clone(), parts[i + 1].clone())).map(|&r| (r, i))
                            })
                            .min();
                        let Some((_, i)) = best else { break };
                        let right = parts.remove(i + 1);
                        parts[i].push_str(&right);
                    }
                    for p in parts {
                        out.push(*self.ids.get(&p).with_context(|| format!("no token for piece {p:?}"))?);
                    }
                }
            }
            Kind::Spm { scores, add_space_prefix } => {
                let prefix = if *add_space_prefix && after_special { " " } else { "" };
                let s = format!("{prefix}{text}").replace(' ', &SPACE.to_string());
                // Symbols are byte ranges of `s` in a linked list, one per character to start.
                let start: Vec<usize> = s.char_indices().map(|(i, _)| i).collect();
                let n = start.len();
                let mut len: Vec<usize> = (0..n).map(|i| start.get(i + 1).copied().unwrap_or(s.len()) - start[i]).collect();
                let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
                let mut next: Vec<usize> = (1..=n).collect();
                let mut queue = BinaryHeap::new();
                let push = |queue: &mut BinaryHeap<Bigram>, l: usize, r: usize, len: &[usize]| {
                    if l >= n || r >= n {
                        return;
                    }
                    let size = len[l] + len[r];
                    if let Some(&id) = self.ids.get(&s[start[l]..start[l] + size]) {
                        queue.push(Bigram { score: scores[id as usize], left: l, len: size });
                    }
                };
                for i in 1..n {
                    push(&mut queue, i - 1, i, &len);
                }
                while let Some(b) = queue.pop() {
                    let l = b.left;
                    let r = next[l];
                    // stale if either side has been merged since it was queued
                    if len[l] == 0 || r >= n || len[l] + len[r] != b.len {
                        continue;
                    }
                    len[l] += len[r];
                    len[r] = 0;
                    next[l] = next[r];
                    if next[r] < n {
                        prev[next[r]] = l;
                    }
                    push(&mut queue, prev[l], l, &len);
                    push(&mut queue, l, next[l], &len);
                }
                let mut i = 0;
                while i < n {
                    let piece = &s[start[i]..start[i] + len[i]];
                    match self.ids.get(piece) {
                        Some(&id) => out.push(id),
                        None => {
                            for byte in piece.bytes() {
                                let name = format!("<0x{byte:02X}>");
                                out.push(*self.ids.get(&name).with_context(|| format!("no byte token {name}"))?);
                            }
                        }
                    }
                    i = next[i];
                }
            }
        }
        Ok(())
    }

    /// Raw bytes of a token (empty for control tokens).
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let i = id as usize;
        if i >= self.tokens.len() || self.hidden[i] {
            return Vec::new();
        }
        let t = &self.tokens[i];
        match &self.kind {
            Kind::Bpe { char_to_byte, .. } => {
                // added tokens such as "<think>" are stored as plain text
                if self.specials.iter().any(|s| s.1 == id) {
                    return t.as_bytes().to_vec();
                }
                t.chars().filter_map(|c| char_to_byte.get(&c).copied()).collect()
            }
            Kind::Spm { .. } => {
                let hex = t.strip_prefix("<0x").and_then(|h| h.strip_suffix('>'));
                match hex.and_then(|h| u8::from_str_radix(h, 16).ok()) {
                    Some(b) => vec![b],
                    None => t.replace(SPACE, " ").into_bytes(),
                }
            }
        }
    }

    /// A raw completion prompt, with BOS if the model wants one.
    pub fn prompt(&self, text: &str) -> Result<Vec<u32>> {
        let mut t = self.encode(text, true)?;
        if self.add_bos && t.first() != Some(&self.bos) {
            t.insert(0, self.bos);
        }
        Ok(t)
    }

    /// Chat prompt ending with an open assistant turn, in the model's own
    /// format. Only the template's markers become control tokens; message text
    /// cannot inject them.
    pub fn chat(&self, messages: &[Message]) -> Result<Vec<u32>> {
        // The template is assembled as (marker, true) and (text, false) pieces.
        let mut pieces: Vec<(String, bool)> = Vec::new();
        macro_rules! m {
            ($s:expr) => {
                pieces.push(($s.to_string(), true))
            };
        }
        macro_rules! t {
            ($s:expr) => {
                pieces.push(($s.to_string(), false))
            };
        }
        let has_system = messages.first().is_some_and(|m| m.role == "system");
        match self.template {
            Template::Llama3 => {
                for msg in messages {
                    m!("<|start_header_id|>");
                    t!(msg.role);
                    m!("<|end_header_id|>");
                    t!(format!("\n\n{}", msg.content.trim()));
                    m!("<|eot_id|>");
                }
                m!("<|start_header_id|>");
                t!("assistant");
                m!("<|end_header_id|>");
                t!("\n\n");
            }
            Template::ChatMl => {
                if let (false, Some(sys)) = (has_system, self.default_system) {
                    m!("<|im_start|>");
                    t!(format!("system\n{sys}"));
                    m!("<|im_end|>");
                    t!("\n");
                }
                for msg in messages {
                    m!("<|im_start|>");
                    t!(format!("{}\n{}", msg.role, msg.content));
                    m!("<|im_end|>");
                    t!("\n");
                }
                m!("<|im_start|>");
                t!("assistant\n");
            }
            Template::DeepSeek => {
                for msg in messages {
                    match msg.role.as_str() {
                        "system" => t!(msg.content),
                        "assistant" => {
                            m!("<｜Assistant｜>");
                            // earlier reasoning is dropped from the history
                            t!(msg.content.rsplit("</think>").next().unwrap_or(""));
                            m!("<｜end▁of▁sentence｜>");
                        }
                        _ => {
                            m!("<｜User｜>");
                            t!(msg.content);
                        }
                    }
                }
                m!("<｜Assistant｜>");
            }
            Template::Gemma => {
                // no system role: it is folded into the first user turn
                let mut system = String::new();
                for msg in messages {
                    if msg.role == "system" {
                        system = format!("{}\n\n", msg.content.trim());
                        continue;
                    }
                    m!("<start_of_turn>");
                    let role = if msg.role == "assistant" { "model" } else { &msg.role };
                    t!(format!("{role}\n{}{}", std::mem::take(&mut system), msg.content.trim()));
                    m!("<end_of_turn>");
                    t!("\n");
                }
                m!("<start_of_turn>");
                t!("model\n");
            }
            Template::Phi3 => {
                for msg in messages {
                    m!(match msg.role.as_str() {
                        "system" => "<|system|>",
                        "assistant" => "<|assistant|>",
                        _ => "<|user|>",
                    });
                    t!(format!("\n{}", msg.content));
                    m!("<|end|>");
                    t!("\n");
                }
                m!("<|assistant|>");
                t!("\n");
            }
            Template::Granite => {
                for msg in messages {
                    m!("<|start_of_role|>");
                    t!(msg.role);
                    m!("<|end_of_role|>");
                    t!(msg.content);
                    m!("<|end_of_text|>");
                    t!("\n");
                }
                m!("<|start_of_role|>");
                t!("assistant");
                m!("<|end_of_role|>");
            }
            Template::Nemotron => {
                let system = if has_system { messages[0].content.trim() } else { "" };
                m!("<extra_id_0>");
                t!(format!("System\n{system}\n\n"));
                for msg in messages.iter().skip(has_system as usize) {
                    m!("<extra_id_1>");
                    let role = if msg.role == "assistant" { "Assistant" } else { "User" };
                    t!(format!("{role}\n{}\n", msg.content.trim()));
                }
                m!("<extra_id_1>");
                t!("Assistant\n");
            }
        }
        let mut out = if self.add_bos { vec![self.bos] } else { Vec::new() };
        let mut after_special = true;
        for (s, trusted) in pieces.iter().filter(|r| !r.0.is_empty()) {
            if *trusted {
                out.push(*self.ids.get(s).with_context(|| format!("template token {s} is not in the vocabulary"))?);
            } else {
                self.encode_into(s, false, after_special, &mut out)?;
            }
            after_special = *trusted;
        }
        Ok(out)
    }
}

/// Reassembles UTF-8 characters that are split across tokens.
#[derive(Default)]
pub struct Utf8Stream(Vec<u8>);

impl Utf8Stream {
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.0.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.0) {
                Ok(s) => {
                    out.push_str(s);
                    self.0.clear();
                    return out;
                }
                Err(e) => {
                    let good = e.valid_up_to();
                    out.push_str(std::str::from_utf8(&self.0[..good]).unwrap());
                    match e.error_len() {
                        Some(n) => {
                            out.push('\u{FFFD}');
                            self.0.drain(..good + n);
                        }
                        None => {
                            self.0.drain(..good);
                            return out;
                        }
                    }
                }
            }
        }
    }

    pub fn finish(&mut self) -> String {
        let s = String::from_utf8_lossy(&self.0).into_owned();
        self.0.clear();
        s
    }
}
