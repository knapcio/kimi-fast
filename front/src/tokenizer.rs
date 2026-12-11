use crate::chat::encoding::{ChatCache, PromptError, encode_full};
use crate::chat::{ChatMessage, END_OF_MSG, OPEN, RenderOptions, RenderedPrompt, ReservedMarkers};
use std::path::Path;
use tokenizers::Decoder;
use tokenizers::decoders::DecoderWrapper;

/// Front-only message rendering and token ID reuse, disabled by default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IncrementalTokenize {
    Off,
    On,
    Check,
}

pub struct KimiTokenizer {
    inner: tokenizers::Tokenizer,
    reserved: ReservedMarkers,
    chat_cache: Option<ChatCache>,
    stop_ids: Vec<u32>,
    special_ids: Vec<u32>,
}

impl KimiTokenizer {
    /// Opens `tokenizer.json` or `tokenizer-compat/tokenizer.json` from `dir`.
    pub fn open_dir(dir: &Path) -> Result<Self, String> {
        Self::open_dir_with_mode(dir, IncrementalTokenize::Off)
    }

    pub fn open_dir_with_mode(dir: &Path, mode: IncrementalTokenize) -> Result<Self, String> {
        let fast = dir.join("tokenizer.json");
        let path = if fast.is_file() {
            fast
        } else {
            let compat = dir.join("tokenizer-compat").join("tokenizer.json");
            if compat.is_file() { compat } else { fast }
        };
        if mode == IncrementalTokenize::Off {
            return tokenizers::Tokenizer::from_file(&path)
                .map(Self::from_tokenizer)
                .map_err(|e| format!("failed to open {}: {e}", path.display()));
        }
        let bytes = std::fs::read(&path)
            .map_err(|e| format!("failed to open {}: {e}", path.display()))?;
        Self::from_bytes_with_mode(&bytes, mode)
            .map_err(|e| format!("failed to open {}: {e}", path.display()))
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        Self::from_bytes_with_mode(bytes, IncrementalTokenize::Off)
    }

    pub(crate) fn from_bytes_with_mode(
        bytes: &[u8],
        mode: IncrementalTokenize,
    ) -> Result<Self, String> {
        let inner = tokenizers::Tokenizer::from_bytes(bytes)
            .map_err(|e| format!("failed to parse tokenizer json: {e}"))?;
        let mut tok = Self::from_tokenizer(inner);
        if mode != IncrementalTokenize::Off {
            if consistent_added_tokens(bytes) && tok.can_encode_frames() {
                tok.chat_cache = Some(ChatCache::new(mode == IncrementalTokenize::Check));
            } else {
                eprintln!("kimi-serve: tokenizer requires whole-prompt encoding");
            }
        }
        Ok(tok)
    }

    pub(crate) fn edv_special_ids(&self) -> Vec<u32> {
        // Tokenizers can register the chat delimiters as ordinary added tokens.
        let mut ids = self.special_ids.clone();
        ids.extend_from_slice(&self.stop_ids);
        ids.extend([OPEN, crate::chat::CLOSE, crate::chat::SEP, END_OF_MSG]
            .iter()
            .filter_map(|s| self.inner.token_to_id(s)));
        ids.sort_unstable();
        ids.dedup();
        ids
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
            reserved: ReservedMarkers::new(Self::marker_strings(&inner)),
            chat_cache: None,
            inner,
            stop_ids,
            special_ids,
        }
    }

    #[cfg(test)]
    pub(crate) fn reused_message_ids(&self) -> Option<usize> {
        self.chat_cache.as_ref().map(ChatCache::reused_message_ids)
    }

    pub(crate) fn chat_prompt(
        &self,
        messages: &[ChatMessage],
        opts: RenderOptions<'_>,
    ) -> Result<(RenderedPrompt, Vec<u32>), PromptError> {
        let opts = RenderOptions {
            reserved: Some(&self.reserved),
            ..opts
        };
        match &self.chat_cache {
            Some(cache) => cache.encode(self, messages, &opts),
            None => encode_full(self, messages, &opts),
        }
    }

    /// Every frame starts with OPEN. The tokenizer extracts this literal before normalization,
    /// so independent encodes see the same splits if no longer literal can straddle the join.
    fn can_encode_frames(&self) -> bool {
        use tokenizers::models::ModelWrapper;
        let tok = &self.inner;
        let added = tok.get_added_tokens_decoder();
        let literal = |marker| {
            added.values().any(|a| {
                a.content == marker && !a.normalized && !a.single_word && !a.lstrip && !a.rstrip
            })
        };
        literal(OPEN)
            && literal(END_OF_MSG)
            && !added.values().any(|a| {
                !a.normalized
                    && (a.content.contains("><")
                        || (a.content != OPEN && a.content.starts_with(OPEN)))
            })
            && !tok.get_encode_special_tokens()
            && tok.get_truncation().is_none()
            && tok.get_padding().is_none()
            && matches!(tok.get_model(), ModelWrapper::BPE(bpe) if bpe.dropout.unwrap_or(0.0) == 0.0)
            && tok.get_pre_tokenizer().is_none_or(split_local)
            && tok.get_post_processor().is_none_or(preserves_single_ids)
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

    /// Added-token strings that look like markup (no whitespace, at least one ASCII punctuation
    /// character). Each of them encodes to its own control token wherever it appears in text.
    pub fn reserved_markers(&self) -> Vec<String> {
        Self::marker_strings(&self.inner)
    }

    fn marker_strings(inner: &tokenizers::Tokenizer) -> Vec<String> {
        let mut out: Vec<String> = inner
            .get_added_tokens_decoder()
            .into_values()
            .map(|tok| tok.content)
            .filter(|c| {
                !c.is_empty()
                    && !c.chars().any(char::is_whitespace)
                    && c.chars().any(|ch| ch.is_ascii_punctuation())
            })
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }
}

// The matcher can retain an earlier declaration after the decoder map replaces it.
// Inspect the original declarations, skipping the large model vocabulary.
fn consistent_added_tokens(bytes: &[u8]) -> bool {
    #[derive(serde::Deserialize, PartialEq)]
    struct Declaration {
        id: u32,
        #[serde(flatten)]
        token: tokenizers::AddedToken,
    }
    #[derive(serde::Deserialize)]
    struct Config {
        added_tokens: Vec<Declaration>,
    }
    let Ok(config) = serde_json::from_slice::<Config>(bytes) else {
        return false;
    };
    let mut seen = std::collections::HashMap::new();
    config.added_tokens.iter().all(|d| {
        seen.insert(d.token.content.as_str(), d)
            .is_none_or(|previous| previous == d)
    })
}

fn split_local(pre: &tokenizers::PreTokenizerWrapper) -> bool {
    use tokenizers::PreTokenizerWrapper::*;
    match pre {
        Sequence(seq) => seq.as_ref().iter().all(split_local),
        ByteLevel(_) | Split(_) | Whitespace(_) | WhitespaceSplit(_) => true,
        _ => false,
    }
}

// Encoding uses add_special_tokens=false. A single-sequence template must keep exactly
// one copy of sequence A. Offset trimming and type IDs do not affect prompt IDs.
fn preserves_single_ids(post: &tokenizers::PostProcessorWrapper) -> bool {
    use tokenizers::PostProcessorWrapper::*;
    match post {
        ByteLevel(_) | Bert(_) | Roberta(_) => true,
        Sequence(seq) => seq.as_ref().iter().all(preserves_single_ids),
        Template(t) => {
            let Ok(value) = serde_json::to_value(t) else {
                return false;
            };
            let Some(pieces) = value["single"].as_array() else {
                return false;
            };
            pieces
                .iter()
                .filter_map(|p| p.get("Sequence"))
                .map(|s| s["id"].as_str())
                .eq([Some("A")])
        }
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

/// Trailing U+FFFD characters held back because they may be an incomplete UTF-8 sequence that
/// later tokens complete (one for lossy byte-level decoding, up to three for byte-fallback).
const STREAM_MAX_PENDING_FFFD: usize = 3;
/// Consecutive pushes tolerated whose decode rewrites already-returned text before the decoder
/// resynchronizes (a byte-fallback group is invalid only until its character completes).
const STREAM_MAX_DIVERGED_PUSHES: usize = 4;
/// Window length at which the decoder starts looking for a point to restart its window.
const STREAM_WINDOW_SOFT: usize = 64;
/// Window length at which the decoder restarts unconditionally.
const STREAM_WINDOW_HARD: usize = 128;
/// How far back from the newest token a restart point is searched for.
const STREAM_RESTART_SCAN: usize = 16;

/// Incremental UTF-8-safe streaming token decoder.
///
/// Each push decodes a bounded window of recent tokens and returns the part of the decoded
/// text that is final. Trailing replacement characters are held back until the following
/// tokens show whether they were an incomplete character, so the concatenated output equals
/// the one-shot decode of all tokens for lossy byte-level decoders.
pub struct StreamDecoder<'a> {
    tok: &'a KimiTokenizer,
    raw: bool,
    window: Vec<u32>,
    /// Decoded text of the current window already returned to the caller.
    emitted: String,
    diverged: usize,
}

impl<'a> StreamDecoder<'a> {
    pub fn new(tok: &'a KimiTokenizer, raw: bool) -> Self {
        Self {
            tok,
            raw,
            window: Vec::with_capacity(STREAM_WINDOW_SOFT),
            emitted: String::new(),
            diverged: 0,
        }
    }

    fn decode(&self, ids: &[u32]) -> String {
        if self.raw {
            self.tok.decode_raw(ids)
        } else {
            self.tok.decode_clean(ids)
        }
    }

    pub fn push(&mut self, id: u32) -> String {
        self.window.push(id);
        let full = self.decode(&self.window);
        let start = if full.starts_with(self.emitted.as_str()) {
            self.diverged = 0;
            self.emitted.len()
        } else if self.diverged < STREAM_MAX_DIVERGED_PUSHES {
            self.diverged += 1;
            return String::new();
        } else {
            // Already-returned text cannot be taken back: continue from the same byte offset.
            self.diverged = 0;
            ceil_char_boundary(&full, self.emitted.len())
        };
        let end = final_text_len(&full).max(start);
        let mut out = full[start..end].to_string();
        self.emitted.clear();
        self.emitted.push_str(&full[..end]);
        // Bound the decode window even on whitespace-free output (JSON/base64/CJK).
        if self.window.len() >= STREAM_WINDOW_SOFT
            && !self.restart_window(&full)
            && self.window.len() >= STREAM_WINDOW_HARD
        {
            // No restart point among the newest tokens: the held-back replacement characters
            // stand for bytes that no later token can complete.
            out.push_str(&full[end..]);
            self.window.clear();
            self.emitted.clear();
        }
        out
    }

    /// Shortens the window to a suffix that decodes to the same text as the tail of `full`,
    /// keeping every token that the held-back text depends on. Returns false if none was found.
    fn restart_window(&mut self, full: &str) -> bool {
        let pending = &full[self.emitted.len()..];
        if pending.is_empty() && full.ends_with(|c: char| c.is_ascii_whitespace()) {
            self.window.clear();
            self.emitted.clear();
            return true;
        }
        let lowest = self.window.len().saturating_sub(STREAM_RESTART_SCAN).max(1);
        for i in (lowest..self.window.len()).rev() {
            if !self.starts_utf8_sequence(self.window[i]) {
                continue;
            }
            let rest = self.decode(&self.window[i..]);
            if rest.len() >= pending.len() && full.ends_with(rest.as_str()) {
                self.window.drain(..i);
                self.emitted.clear();
                self.emitted.push_str(&rest[..rest.len() - pending.len()]);
                return true;
            }
        }
        false
    }

    /// True if the token's bytes begin a new UTF-8 sequence, i.e. decoding can restart there.
    fn starts_utf8_sequence(&self, id: u32) -> bool {
        self.tok
            .token_piece_and_bytes(id)
            .1
            .is_some_and(|b| !matches!(b[0], 0x80..=0xBF))
    }

    pub fn finish(&mut self) -> String {
        self.diverged = 0;
        if self.window.is_empty() {
            self.emitted.clear();
            return String::new();
        }
        let full = self.decode(&self.window);
        let start = if full.starts_with(self.emitted.as_str()) {
            self.emitted.len()
        } else {
            ceil_char_boundary(&full, self.emitted.len())
        };
        let out = full[start..].to_string();
        self.window.clear();
        self.emitted.clear();
        out
    }
}

/// Length of `text` without the trailing replacement characters that may still change.
fn final_text_len(text: &str) -> usize {
    let mut end = text.len();
    for _ in 0..STREAM_MAX_PENDING_FFFD {
        match text[..end].strip_suffix('\u{FFFD}') {
            Some(rest) => end = rest.len(),
            None => break,
        }
    }
    end
}

fn ceil_char_boundary(text: &str, mut idx: usize) -> usize {
    if idx >= text.len() {
        return text.len();
    }
    while !text.is_char_boundary(idx) {
        idx += 1;
    }
    idx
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
        assert_eq!(dec.diverged, 0);
        dec.diverged = 3;
        assert_eq!(dec.finish(), "");
        assert_eq!(dec.diverged, 0);
    }

    const SPECIAL: &[u8] = b"<|end_of_msg|>";

    /// ByteLevel tokenizer whose vocabulary holds the given byte strings plus one special token.
    struct ByteVocab {
        tok: KimiTokenizer,
        ids: std::collections::HashMap<Vec<u8>, u32>,
    }

    impl ByteVocab {
        fn new<'b>(pieces: impl IntoIterator<Item = &'b [u8]>) -> Self {
            let byte_char = |b: u8| {
                (0u32..0x144)
                    .filter_map(char::from_u32)
                    .find(|&c| gpt2_char_to_byte(c) == Some(b))
                    .unwrap()
            };
            let mut ids = std::collections::HashMap::new();
            ids.insert(SPECIAL.to_vec(), 1u32);
            let mut vocab = serde_json::Map::new();
            vocab.insert("<unk>".into(), json!(0));
            vocab.insert(String::from_utf8(SPECIAL.to_vec()).unwrap(), json!(1));
            for p in pieces {
                if !ids.contains_key(p) {
                    let id = ids.len() as u32 + 1;
                    ids.insert(p.to_vec(), id);
                    vocab.insert(p.iter().map(|&b| byte_char(b)).collect(), json!(id));
                }
            }
            let tok_json = json!({
                "version": "1.0",
                "truncation": null,
                "padding": null,
                "added_tokens": [
                    {"id": 1, "content": "<|end_of_msg|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
                ],
                "normalizer": null,
                "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
                "post_processor": null,
                "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
                "model": {"type": "WordLevel", "unk_token": "<unk>", "vocab": vocab}
            });
            let tok = KimiTokenizer::from_bytes(&serde_json::to_vec(&tok_json).unwrap()).unwrap();
            Self { tok, ids }
        }

        fn ids(&self, pieces: &[&[u8]]) -> Vec<u32> {
            pieces.iter().map(|p| self.ids[*p]).collect()
        }
    }

    struct StreamRun {
        pushed: String,
        finished: String,
        max_window: usize,
    }

    /// Streams `ids` and checks that pushes plus `finish()` equal the one-shot decode.
    fn stream_matches_one_shot(tok: &KimiTokenizer, ids: &[u32], raw: bool) -> StreamRun {
        let mut dec = StreamDecoder::new(tok, raw);
        let mut pushed = String::new();
        let mut max_window = 0;
        for &id in ids {
            pushed.push_str(&dec.push(id));
            max_window = max_window.max(dec.window.len());
        }
        let finished = dec.finish();
        let expected = if raw {
            tok.decode_raw(ids)
        } else {
            tok.decode_clean(ids)
        };
        assert_eq!(format!("{pushed}{finished}"), expected, "raw={raw} ids={ids:?}");
        StreamRun {
            pushed,
            finished,
            max_window,
        }
    }

    fn chunks(bytes: &[u8], width: usize) -> Vec<&[u8]> {
        bytes.chunks(width).collect()
    }

    #[test]
    fn stream_decoder_joins_emoji_split_over_four_byte_tokens() {
        let pieces: Vec<&[u8]> = vec![b"a", b"\xF0", b"\x9F", b"\x99", b"\x82", b"b"];
        let v = ByteVocab::new(pieces.iter().copied());
        let ids = v.ids(&pieces);
        let mut dec = StreamDecoder::new(&v.tok, true);
        let outs: Vec<String> = ids.iter().map(|&id| dec.push(id)).collect();
        assert_eq!(outs, ["a", "", "", "", "\u{1F642}", "b"]);
        assert_eq!(dec.finish(), "");
        for raw in [true, false] {
            let run = stream_matches_one_shot(&v.tok, &ids, raw);
            assert_eq!(run.pushed, "a\u{1F642}b");
        }
    }

    #[test]
    fn stream_decoder_keeps_output_flowing_when_every_token_straddles_a_character() {
        let text = "\u{1F642}\u{4E2D}\u{1F680}\u{6587}\u{1F642}\u{1F642}\u{4E2D}\u{6587}\u{1F680}";
        for width in [2, 3, 5] {
            let pieces = chunks(text.as_bytes(), width);
            let v = ByteVocab::new(pieces.iter().copied());
            let ids = v.ids(&pieces);
            assert!(ids.len() >= 6);
            for raw in [true, false] {
                let run = stream_matches_one_shot(&v.tok, &ids, raw);
                assert_eq!(run.pushed, text, "width={width}: output stalled or lost");
                assert!(!run.pushed.contains('\u{FFFD}'));
            }
            // Every completed character is emitted on the push that completes it.
            let mut dec = StreamDecoder::new(&v.tok, true);
            let mut done = 0usize;
            let mut out = String::new();
            for (i, &id) in ids.iter().enumerate() {
                out.push_str(&dec.push(id));
                done += pieces[i].len();
                let complete = (0..=done).rev().find(|&n| text.is_char_boundary(n)).unwrap();
                assert_eq!(out, text[..complete], "width={width} after token {i}");
            }
        }
    }

    #[test]
    fn stream_decoder_handles_three_byte_cjk() {
        let text = "\u{4E2D}\u{6587}\u{5B57}";
        for width in [1, 2, 4] {
            let pieces = chunks(text.as_bytes(), width);
            let v = ByteVocab::new(pieces.iter().copied());
            let ids = v.ids(&pieces);
            for raw in [true, false] {
                assert_eq!(stream_matches_one_shot(&v.tok, &ids, raw).pushed, text);
            }
        }
    }

    #[test]
    fn stream_decoder_emits_invalid_bytes_as_replacement_without_stalling() {
        let lone_continuations: Vec<&[u8]> = [&[0x80u8][..]; 9]
            .into_iter()
            .chain([&b"x"[..]])
            .collect();
        let cases: Vec<(Vec<&[u8]>, String)> = vec![
            (vec![b"\xFF", b"ok"], "\u{FFFD}ok".into()),
            (vec![b"\xE4\xB8", b"x"], "\u{FFFD}x".into()),
            (lone_continuations, format!("{}x", "\u{FFFD}".repeat(9))),
        ];
        for (pieces, expected) in cases {
            let v = ByteVocab::new(pieces.iter().copied());
            let ids = v.ids(&pieces);
            for raw in [true, false] {
                let run = stream_matches_one_shot(&v.tok, &ids, raw);
                assert_eq!(run.pushed, expected);
                assert_eq!(run.finished, "");
            }
        }
        // A trailing incomplete sequence is flushed by finish().
        let pieces: Vec<&[u8]> = vec![b"ab", b"\xF0\x9F"];
        let v = ByteVocab::new(pieces.iter().copied());
        let run = stream_matches_one_shot(&v.tok, &v.ids(&pieces), true);
        assert_eq!((run.pushed.as_str(), run.finished.as_str()), ("ab", "\u{FFFD}"));
    }

    #[test]
    fn stream_decoder_window_stays_bounded_on_long_whitespace_free_runs() {
        let cjk = "\u{4E2D}".repeat(400);
        let emoji = "\u{1F642}".repeat(300);
        for (bytes, width) in [(cjk.as_bytes(), 2), (emoji.as_bytes(), 3), (emoji.as_bytes(), 1)] {
            let pieces = chunks(bytes, width);
            let v = ByteVocab::new(pieces.iter().copied());
            let ids = v.ids(&pieces);
            assert!(ids.len() > STREAM_WINDOW_HARD * 2);
            for raw in [true, false] {
                let run = stream_matches_one_shot(&v.tok, &ids, raw);
                assert_eq!(run.pushed.as_bytes(), bytes);
                assert!(run.max_window <= STREAM_WINDOW_SOFT, "window {}", run.max_window);
            }
        }
        // Only continuation bytes: no token can restart decoding, the hard cap still applies.
        let pieces: Vec<&[u8]> = vec![b"\x80"; 300];
        let v = ByteVocab::new(pieces.iter().copied());
        let run = stream_matches_one_shot(&v.tok, &v.ids(&pieces), true);
        assert!(run.max_window <= STREAM_WINDOW_HARD, "window {}", run.max_window);
    }

    #[test]
    fn stream_decoder_matches_one_shot_on_random_byte_streams() {
        let alphabet: [&[u8]; 10] = [
            b"a", b" ", b"\xC5\x81", b"\xE4\xB8\xAD", b"\xF0\x9F\x99\x82", b"\xFF", b"\x80",
            b"\xE4\xB8", b"\xF0\x9F", SPECIAL,
        ];
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = |n: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % n as u64) as usize
        };
        for _ in 0..40 {
            let mut pieces: Vec<Vec<u8>> = Vec::new();
            for _ in 0..(50 + next(250)) {
                let unit = alphabet[next(alphabet.len())];
                if unit == SPECIAL {
                    pieces.push(unit.to_vec());
                    continue;
                }
                for &b in unit {
                    let extend = next(3) != 0;
                    match pieces.last_mut() {
                        Some(last) if extend && last.as_slice() != SPECIAL && last.len() < 4 => {
                            last.push(b)
                        }
                        _ => pieces.push(vec![b]),
                    }
                }
            }
            let v = ByteVocab::new(pieces.iter().map(Vec::as_slice));
            let refs: Vec<&[u8]> = pieces.iter().map(Vec::as_slice).collect();
            let ids = v.ids(&refs);
            for raw in [true, false] {
                let run = stream_matches_one_shot(&v.tok, &ids, raw);
                assert!(run.max_window <= STREAM_WINDOW_HARD);
            }
        }
    }

    #[test]
    fn stream_decoder_byte_fallback_cjk_matches_one_shot() {
        let mut vocab = serde_json::Map::new();
        vocab.insert("<unk>".into(), json!(0));
        for b in 0..=255u32 {
            vocab.insert(format!("<0x{b:02X}>"), json!(b + 1));
        }
        let bf_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": {"type": "Sequence", "decoders": [{"type": "ByteFallback"}, {"type": "Fuse"}]},
            "model": {"type": "WordLevel", "unk_token": "<unk>", "vocab": vocab}
        });
        let tok = KimiTokenizer::from_bytes(&serde_json::to_vec(&bf_json).unwrap()).unwrap();
        let text = "a\u{4E2D}\u{6587}\u{1F642}\u{1F642}b";
        let ids: Vec<u32> = text.bytes().map(|b| u32::from(b) + 1).collect();
        assert_eq!(stream_matches_one_shot(&tok, &ids, true).pushed, text);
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
