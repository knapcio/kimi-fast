use std::path::Path;
use tokenizers::Decoder;
use tokenizers::decoders::DecoderWrapper;

pub struct KimiTokenizer {
    inner: tokenizers::Tokenizer,
    stop_ids: Vec<u32>,
    special_ids: Vec<u32>,
}

impl KimiTokenizer {
    /// Opens `tokenizer.json` or `tokenizer-compat/tokenizer.json` from `dir`.
    pub fn open_dir(dir: &Path) -> Result<Self, String> {
        let fast = dir.join("tokenizer.json");
        let path = if fast.is_file() {
            fast
        } else {
            let compat = dir.join("tokenizer-compat").join("tokenizer.json");
            if compat.is_file() { compat } else { fast }
        };
        let inner = tokenizers::Tokenizer::from_file(&path)
            .map_err(|e| format!("failed to open {}: {e}", path.display()))?;
        Ok(Self::from_tokenizer(inner))
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let inner = tokenizers::Tokenizer::from_bytes(bytes)
            .map_err(|e| format!("failed to parse tokenizer json: {e}"))?;
        Ok(Self::from_tokenizer(inner))
    }

    fn from_tokenizer(inner: tokenizers::Tokenizer) -> Self {
        let mut stop_ids = Vec::new();
        for tok in [
            "<|end_of_msg|>",
            "[EOS]",
            "<|im_end|>",
            "<|endoftext|>",
            "</s>",
        ] {
            if let Some(id) = inner.token_to_id(tok)
                && !stop_ids.contains(&id)
            {
                stop_ids.push(id);
            }
        }
        let mut special_ids: Vec<u32> = inner
            .get_added_tokens_decoder()
            .into_iter()
            .filter_map(|(id, tok)| tok.special.then_some(id))
            .collect();
        special_ids.sort_unstable();
        Self {
            inner,
            stop_ids,
            special_ids,
        }
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| format!("tokenize failed: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    pub fn decode_raw(&self, ids: &[u32]) -> String {
        self.inner.decode(ids, false).unwrap_or_default()
    }

    pub fn decode_clean(&self, ids: &[u32]) -> String {
        self.inner.decode(ids, true).unwrap_or_default()
    }

    /// Returns the raw decoded string piece and exact byte representation for a single token ID.
    /// Returns `bytes = None` when the token has no byte representation (unmapped ID, special token, or empty piece).
    pub fn token_piece_and_bytes(&self, id: u32) -> (String, Option<Vec<u8>>) {
        let Some(raw) = self.inner.id_to_token(id) else {
            return (String::new(), None);
        };
        let decoded = self.decode_raw(&[id]);
        let piece = if !decoded.is_empty() {
            decoded
        } else {
            raw.clone()
        };
        if raw.is_empty() || self.special_ids.binary_search(&id).is_ok() {
            return (piece, None);
        }
        let bytes = match self.inner.get_decoder() {
            Some(dec) => recover_piece_bytes(dec, &raw),
            None => Some(piece.as_bytes().to_vec()),
        };
        let bytes = bytes.filter(|b| !b.is_empty());
        (piece, bytes)
    }

    pub fn stop_ids(&self) -> &[u32] {
        &self.stop_ids
    }
}

fn gpt2_char_to_byte(c: char) -> Option<u8> {
    let u = c as u32;
    if (0x21..=0x7E).contains(&u) || (0xA1..=0xAC).contains(&u) || (0xAE..=0xFF).contains(&u) {
        return Some(u as u8);
    }
    if (0x100..0x144).contains(&u) {
        let idx = u - 0x100;
        if idx < 33 {
            return Some(idx as u8);
        }
        if idx < 67 {
            return Some((0x7F + (idx - 33)) as u8);
        }
        return Some(0xAD);
    }
    None
}

fn flatten_decoders<'a>(dec: &'a DecoderWrapper, out: &mut Vec<&'a DecoderWrapper>) {
    match dec {
        DecoderWrapper::Sequence(seq) => {
            for child in seq.get_decoders() {
                flatten_decoders(child, out);
            }
        }
        other => out.push(other),
    }
}

fn decode_byte_level_pieces(pieces: &[String]) -> Vec<u8> {
    let mut out = Vec::new();
    for p in pieces {
        if let Some(bs) = p
            .chars()
            .map(gpt2_char_to_byte)
            .collect::<Option<Vec<u8>>>()
        {
            out.extend_from_slice(&bs);
        } else {
            out.extend_from_slice(p.as_bytes());
        }
    }
    out
}

fn decode_byte_fallback_pieces(pieces: &[String]) -> Vec<u8> {
    let mut out = Vec::new();
    for p in pieces {
        if p.len() == 6
            && p.starts_with("<0x")
            && p.ends_with('>')
            && let Ok(b) = u8::from_str_radix(&p[3..5], 16)
        {
            out.push(b);
            continue;
        }
        out.extend_from_slice(p.as_bytes());
    }
    out
}

fn recover_piece_bytes(dec: &DecoderWrapper, raw: &str) -> Option<Vec<u8>> {
    let mut steps = Vec::new();
    flatten_decoders(dec, &mut steps);
    let Some(byte_idx) = steps.iter().position(|d| {
        matches!(
            d,
            DecoderWrapper::ByteLevel(_) | DecoderWrapper::ByteFallback(_)
        )
    }) else {
        return Some(dec.decode(vec![raw.to_string()]).ok()?.into_bytes());
    };

    let mut pieces = vec![raw.to_string()];
    for step in &steps[..byte_idx] {
        pieces = step.decode_chain(pieces).ok()?;
    }

    let mut bytes = match steps[byte_idx] {
        DecoderWrapper::ByteLevel(_) => decode_byte_level_pieces(&pieces),
        DecoderWrapper::ByteFallback(_) => decode_byte_fallback_pieces(&pieces),
        _ => unreachable!(),
    };

    for step in &steps[byte_idx + 1..] {
        match step {
            DecoderWrapper::Fuse(_) => {}
            DecoderWrapper::Strip(s) if s.content.is_ascii() => {
                let b = s.content as u8;
                let mut lead = 0usize;
                while lead < s.start && lead < bytes.len() && bytes[lead] == b {
                    lead += 1;
                }
                if lead > 0 {
                    bytes.drain(..lead);
                }
                let mut tail = 0usize;
                while tail < s.stop && bytes.len() > tail && bytes[bytes.len() - 1 - tail] == b {
                    tail += 1;
                }
                if tail > 0 {
                    bytes.truncate(bytes.len() - tail);
                }
            }
            DecoderWrapper::ByteLevel(_) => {
                if let Ok(s) = std::str::from_utf8(&bytes) {
                    bytes = decode_byte_level_pieces(&[s.to_string()]);
                }
            }
            DecoderWrapper::ByteFallback(_) => {
                if let Ok(s) = std::str::from_utf8(&bytes) {
                    bytes = decode_byte_fallback_pieces(&[s.to_string()]);
                }
            }
            other => {
                if let Ok(s) = std::str::from_utf8(&bytes)
                    && let Ok(chained) = other.decode_chain(vec![s.to_string()])
                {
                    bytes = chained.into_iter().collect::<String>().into_bytes();
                }
            }
        }
    }
    Some(bytes)
}

/// Incremental UTF-8-safe streaming token decoder.
pub struct StreamDecoder<'a> {
    tok: &'a KimiTokenizer,
    raw: bool,
    window: Vec<u32>,
    emitted: usize,
    pending_utf8: usize,
}

impl<'a> StreamDecoder<'a> {
    pub fn new(tok: &'a KimiTokenizer, raw: bool) -> Self {
        Self {
            tok,
            raw,
            window: Vec::with_capacity(64),
            emitted: 0,
            pending_utf8: 0,
        }
    }

    pub fn push(&mut self, id: u32) -> String {
        self.window.push(id);
        let full = if self.raw {
            self.tok.decode_raw(&self.window)
        } else {
            self.tok.decode_clean(&self.window)
        };
        if full.len() <= self.emitted || !full.is_char_boundary(self.emitted) {
            return String::new();
        }
        let delta = &full[self.emitted..];
        if delta.ends_with('\u{FFFD}') && self.pending_utf8 < 4 {
            self.pending_utf8 += 1;
            return String::new();
        }
        self.pending_utf8 = 0;
        let out = delta.to_string();
        self.emitted = full.len();
        // Bound decode window to O(1) even on whitespace-free output (JSON/base64/CJK).
        if self.window.len() >= 64 {
            if out.ends_with(|c: char| c.is_ascii_whitespace()) {
                self.window.clear();
                self.emitted = 0;
            } else if let Some(&last) = self.window.last() {
                let anchor = if self.raw {
                    self.tok.decode_raw(&[last])
                } else {
                    self.tok.decode_clean(&[last])
                };
                if !anchor.ends_with('\u{FFFD}') {
                    self.window.clear();
                    self.window.push(last);
                    self.emitted = anchor.len();
                } else if self.window.len() >= 128 {
                    self.window.clear();
                    self.emitted = 0;
                }
            }
        }
        out
    }

    pub fn finish(&mut self) -> String {
        self.pending_utf8 = 0;
        if self.window.is_empty() {
            self.emitted = 0;
            return String::new();
        }
        let full = if self.raw {
            self.tok.decode_raw(&self.window)
        } else {
            self.tok.decode_clean(&self.window)
        };
        let out = if full.len() > self.emitted && full.is_char_boundary(self.emitted) {
            full[self.emitted..].to_string()
        } else {
            String::new()
        };
        self.window.clear();
        self.emitted = 0;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn bounds_window_on_whitespace_free_output_and_resets_pending_utf8() {
        let tok_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
            "model": {
                "type": "WordLevel",
                "unk_token": "<unk>",
                "vocab": { "<unk>": 0, "a": 1, "b": 2 }
            }
        });
        let tok = KimiTokenizer::from_bytes(&serde_json::to_vec(&tok_json).unwrap()).unwrap();
        let mut dec = StreamDecoder::new(&tok, true);
        let mut out = String::new();
        for i in 0..250 {
            out.push_str(&dec.push(if i % 2 == 0 { 1 } else { 2 }));
            assert!(
                dec.window.len() <= 64,
                "decode window grew unbounded: {}",
                dec.window.len()
            );
        }
        out.push_str(&dec.finish());
        assert_eq!(out.len(), 250);
        assert_eq!(dec.pending_utf8, 0);
        dec.pending_utf8 = 3;
        assert_eq!(dec.finish(), "");
        assert_eq!(dec.pending_utf8, 0);
    }

    #[test]
    fn recovers_exact_split_utf8_bytes_for_byte_level_byte_fallback_and_unmapped_null() {
        // 1. ByteLevel: GPT-2 byte characters for 'é' (0xC3 = 'Ã', 0xA9 = '©') recover [195], [169].
        let bl_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 3, "content": "<|end_of_msg|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
            "model": {
                "type": "WordLevel",
                "unk_token": "<unk>",
                "vocab": { "<unk>": 0, "\u{00C3}": 1, "\u{00A9}": 2, "<|end_of_msg|>": 3, "\u{0120}hi": 4 }
            }
        });
        let bl_tok = KimiTokenizer::from_bytes(&serde_json::to_vec(&bl_json).unwrap()).unwrap();
        let (p1, b1) = bl_tok.token_piece_and_bytes(1);
        let (p2, b2) = bl_tok.token_piece_and_bytes(2);
        assert_eq!(p1, "\u{FFFD}");
        assert_eq!(p2, "\u{FFFD}");
        assert_eq!(b1.as_deref(), Some(&[0xC3u8][..]));
        assert_eq!(b2.as_deref(), Some(&[0xA9u8][..]));
        let mut combined = b1.unwrap();
        combined.extend(b2.unwrap());
        assert_eq!(String::from_utf8(combined).unwrap(), "é");
        assert_eq!(bl_tok.decode_raw(&[1, 2]), "é");

        let (p_hi, b_hi) = bl_tok.token_piece_and_bytes(4);
        assert_eq!(p_hi, " hi");
        assert_eq!(b_hi.as_deref(), Some(b" hi".as_slice()));

        // Special & unmapped IDs return bytes = None (JSON null).
        let (p_eos, b_eos) = bl_tok.token_piece_and_bytes(3);
        assert_eq!(p_eos, "<|end_of_msg|>");
        assert_eq!(b_eos, None);
        assert_eq!(bl_tok.token_piece_and_bytes(999_999), (String::new(), None));

        // 2. ByteFallback inside Sequence([Replace, ByteFallback, Fuse, Strip]).
        let bf_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "},
                    {"type": "ByteFallback"},
                    {"type": "Fuse"},
                    {"type": "Strip", "content": " ", "start": 1, "stop": 0}
                ]
            },
            "model": {
                "type": "WordLevel",
                "unk_token": "<unk>",
                "vocab": { "<unk>": 0, "<0xC3>": 1, "<0xA9>": 2, "\u{2581}ok": 3 }
            }
        });
        let bf_tok = KimiTokenizer::from_bytes(&serde_json::to_vec(&bf_json).unwrap()).unwrap();
        assert_eq!(bf_tok.token_piece_and_bytes(1), ("\u{FFFD}".into(), Some(vec![0xC3])));
        assert_eq!(bf_tok.token_piece_and_bytes(2), ("\u{FFFD}".into(), Some(vec![0xA9])));
        assert_eq!(bf_tok.token_piece_and_bytes(3), ("ok".into(), Some(b"ok".to_vec())));
    }
}
