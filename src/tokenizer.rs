//! Qwen3.5 / Qwen4 byte-level BPE, built from the tokenizer stored in the GGUF.

use crate::cuda::Res;
use crate::gguf::Model;
use fancy_regex::Regex;
use std::collections::HashMap;

/// Where the text is cut before BPE (llama.cpp's expression for the qwen35 and qwen4 pre-tokenizers).
const SPLIT: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

const CONTROL: i64 = 3;
const USER_DEFINED: i64 = 4;

pub struct Tokenizer {
    ids: HashMap<String, u32>,
    tokens: Vec<String>,
    ranks: HashMap<(String, String), u32>,
    /// Tokens matched literally in the input before anything else, longest first.
    special: Vec<(String, u32)>,
    split: Regex,
    /// GPT-2's printable stand-in for each byte, and the reverse.
    byte_char: [char; 256],
    char_byte: HashMap<char, u8>,
}

fn byte_chars() -> [char; 256] {
    let printable = |b: u32| (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
    let mut next = 256;
    std::array::from_fn(|b| {
        let code = if printable(b as u32) {
            b as u32
        } else {
            next += 1;
            next - 1
        };
        char::from_u32(code).expect("valid code point")
    })
}

impl Tokenizer {
    pub fn load(model: &Model) -> Res<Tokenizer> {
        let kind = model.str("tokenizer.ggml.model")?;
        let pre = model.str("tokenizer.ggml.pre")?;
        if kind != "gpt2" || !matches!(pre, "qwen35" | "qwen4") {
            return Err(format!("tokenizer {kind}/{pre} is not supported").into());
        }
        let tokens: Vec<String> = model.strings("tokenizer.ggml.tokens")?.into_iter().map(String::from).collect();
        let types = model.ints("tokenizer.ggml.token_type")?;
        let ids = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let mut special: Vec<(String, u32)> = tokens
            .iter()
            .zip(&types)
            .enumerate()
            .filter(|(_, (t, &k))| (k == CONTROL || k == USER_DEFINED) && !t.is_empty())
            .map(|(i, (t, _))| (t.clone(), i as u32))
            .collect();
        special.sort_by_key(|(t, _)| std::cmp::Reverse(t.len()));
        let ranks = model
            .strings("tokenizer.ggml.merges")?
            .into_iter()
            .enumerate()
            .filter_map(|(i, m)| m.split_once(' ').map(|(a, b)| ((a.to_string(), b.to_string()), i as u32)))
            .collect();
        let byte_char = byte_chars();
        let char_byte = byte_char.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        Ok(Tokenizer { ids, tokens, ranks, special, split: Regex::new(SPLIT)?, byte_char, char_byte })
    }

    /// BPE on one piece: merge the best-ranked neighbouring pair until none is left.
    fn bpe(&self, piece: &str, out: &mut Vec<u32>) -> Res<()> {
        let mut parts: Vec<String> = piece.bytes().map(|b| self.byte_char[b as usize].to_string()).collect();
        while parts.len() > 1 {
            let best = parts
                .windows(2)
                .enumerate()
                .filter_map(|(i, w)| self.ranks.get(&(w[0].clone(), w[1].clone())).map(|&r| (r, i)))
                .min();
            let Some((_, i)) = best else { break };
            let right = parts.remove(i + 1);
            parts[i].push_str(&right);
        }
        for p in parts {
            out.push(*self.ids.get(&p).ok_or_else(|| format!("{p:?} is not in the vocabulary"))?);
        }
        Ok(())
    }

    fn ordinary(&self, text: &str, cache: &mut HashMap<String, Vec<u32>>, out: &mut Vec<u32>) -> Res<()> {
        for m in self.split.find_iter(text) {
            let piece = m?.as_str();
            if let Some(ids) = cache.get(piece) {
                out.extend_from_slice(ids);
                continue;
            }
            let from = out.len();
            self.bpe(piece, out)?;
            cache.insert(piece.to_string(), out[from..].to_vec());
        }
        Ok(())
    }

    /// The id of a special token such as "<|im_end|>".
    pub fn special_id(&self, text: &str) -> Option<u32> {
        self.special.iter().find(|(t, _)| t == text).map(|(_, id)| *id)
    }

    pub fn encode(&self, text: &str) -> Res<Vec<u32>> {
        let mut out = Vec::new();
        let mut cache = HashMap::new();
        let mut plain = 0;
        let mut at = 0;
        while at < text.len() {
            let rest = &text[at..];
            // Special tokens all start with '<' in Qwen; other positions cannot match.
            if rest.starts_with('<') {
                if let Some((token, id)) = self.special.iter().find(|(t, _)| rest.starts_with(t.as_str())) {
                    self.ordinary(&text[plain..at], &mut cache, &mut out)?;
                    out.push(*id);
                    at += token.len();
                    plain = at;
                    continue;
                }
            }
            at += rest.chars().next().map_or(1, char::len_utf8);
        }
        self.ordinary(&text[plain..], &mut cache, &mut out)?;
        Ok(out)
    }

    /// The bytes of some tokens; a reply is only valid UTF-8 once all of a character's tokens have arrived.
    pub fn decode(&self, ids: &[u32]) -> Vec<u8> {
        let mut out = Vec::new();
        for &id in ids {
            let Some(t) = self.tokens.get(id as usize) else { continue };
            if self.special.iter().any(|(_, s)| *s == id) {
                out.extend_from_slice(t.as_bytes());
            } else {
                out.extend(t.chars().filter_map(|c| self.char_byte.get(&c)));
            }
        }
        out
    }
}
