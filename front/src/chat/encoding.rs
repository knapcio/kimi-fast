use super::{ChatMessage, Frame, RenderOptions, RenderedPrompt, render_with};
#[cfg(any(test, not(feature = "KIMI_VISION")))]
use super::render_kimi_k3;
use crate::tokenizer::KimiTokenizer;
use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasher, Hash, Hasher, RandomState};
use std::io::{self, Write};
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, RwLock};

const CACHE_BYTES: usize = 32 << 20;
const CACHE_ENTRIES: usize = 4096;

// A single frame can expand substantially when ordered JSON arguments are serialized.
const MAX_KEY_BYTES: usize = 4 << 20;

// Reserve space before serialization across all concurrent requests. A miss holds only
// the vector's actual capacity until insertion. Drop also refunds failed requests.
struct KeyReservation<'a> {
    available: &'a AtomicUsize,
    held: usize,
}

impl<'a> KeyReservation<'a> {
    fn acquire(available: &'a AtomicUsize) -> Option<Self> {
        let previous = available
            .fetch_update(Relaxed, Relaxed, |free| {
                (free > 0).then(|| free.saturating_sub(MAX_KEY_BYTES))
            })
            .ok()?;
        Some(Self {
            available,
            held: previous.min(MAX_KEY_BYTES),
        })
    }

    fn retain(&mut self, bytes: usize) {
        self.available.fetch_add(self.held - bytes, Relaxed);
        self.held = bytes;
    }
}

impl Drop for KeyReservation<'_> {
    fn drop(&mut self) {
        self.available.fetch_add(self.held, Relaxed);
    }
}

struct KeyWriter {
    bytes: Vec<u8>,
    limit: usize,
}

impl Write for KeyWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.len() > self.limit - self.bytes.len() {
            return Err(io::ErrorKind::WriteZero.into());
        }
        let needed = self.bytes.len() + buf.len();
        if needed > self.bytes.capacity() {
            let capacity = needed
                .max(self.bytes.capacity() * 2)
                .max(128)
                .min(self.limit);
            self.bytes.reserve_exact(capacity - self.bytes.len());
        }
        self.bytes.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[derive(PartialEq, Eq)]
struct CacheKey {
    hash: u64,
    bytes: Vec<u8>,
}

impl Hash for CacheKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.hash);
    }
}

struct Entry {
    text: Box<str>,
    ids: Box<[u32]>,
    argument_bytes: usize,
}

impl Entry {
    fn bytes(&self, key: &CacheKey) -> usize {
        key.bytes.capacity() + self.text.len() + std::mem::size_of_val(&*self.ids)
    }
}

#[derive(Default)]
struct Entries {
    by_key: HashMap<Arc<CacheKey>, Arc<Entry>>,
    fifo: VecDeque<Arc<CacheKey>>,
    bytes: usize,
}

impl Entries {
    fn lookup(&self, key: &CacheKey) -> Option<Arc<Entry>> {
        self.by_key.get(key).cloned()
    }

    fn insert(&mut self, key: CacheKey, entry: Entry) {
        let bytes = entry.bytes(&key);
        if bytes > CACHE_BYTES || self.by_key.contains_key(&key) {
            return;
        }
        while self.bytes + bytes > CACHE_BYTES || self.fifo.len() >= CACHE_ENTRIES {
            let oldest = self.fifo.pop_front().unwrap();
            let removed = self.by_key.remove(&oldest).unwrap();
            self.bytes -= removed.bytes(&oldest);
        }
        let key = Arc::new(key);
        self.fifo.push_back(key.clone());
        self.by_key.insert(key, Arc::new(entry));
        self.bytes += bytes;
    }
}

pub(crate) struct ChatCache {
    entries: RwLock<Entries>,
    hashes: RandomState,
    available_key_bytes: AtomicUsize,
    #[cfg(test)]
    reused_ids: AtomicUsize,
    check: bool,
}

#[derive(Debug)]
pub(crate) enum PromptError {
    Render(String),
    Tokenize(String),
}

type Encoded = (RenderedPrompt, Vec<u32>);

pub(crate) fn encode_full(
    tok: &KimiTokenizer,
    messages: &[ChatMessage],
    opts: &RenderOptions<'_>,
) -> Result<Encoded, PromptError> {
    #[cfg(feature = "KIMI_VISION")]
    let (prompt, ids) = {
        let mut cuts = Vec::new();
        let prompt = render_with(messages, opts, |out, frame, markers, budget| {
            if matches!(frame, Frame::ImagePart(_) | Frame::ImageMessageEnd) {
                cuts.push(out.len());
            }
            frame.render(out, markers, budget)
        })
        .map_err(PromptError::Render)?;
        if cuts.is_empty() {
            let ids = tok.encode(&prompt.text).map_err(PromptError::Tokenize)?;
            return Ok((prompt, ids));
        }
        let mut ids = Vec::new();
        let mut start = 0;
        for end in cuts.into_iter().chain(std::iter::once(prompt.text.len())) {
            if end > start {
                ids.extend(
                    tok.encode(&prompt.text[start..end])
                        .map_err(PromptError::Tokenize)?,
                );
            }
            start = end;
        }
        (prompt, ids)
    };
    #[cfg(not(feature = "KIMI_VISION"))]
    let prompt = render_kimi_k3(messages, opts).map_err(PromptError::Render)?;
    #[cfg(not(feature = "KIMI_VISION"))]
    let ids = tok.encode(&prompt.text).map_err(PromptError::Tokenize)?;
    Ok((prompt, ids))
}

// Cache keys are the complete, ordered inputs to rendering one frame. A hash collision
// still requires byte equality. Each tokenizer owns its cache and marker set.
type PendingKey<'a> = (CacheKey, KeyReservation<'a>);

enum Segment<'a> {
    Hit(Arc<Entry>),
    Miss {
        key: Option<PendingKey<'a>>,
        range: Range<usize>,
        argument_bytes: usize,
    },
}

impl ChatCache {
    pub(crate) fn new(check: bool) -> Self {
        Self {
            entries: RwLock::default(),
            hashes: RandomState::new(),
            available_key_bytes: AtomicUsize::new(CACHE_BYTES),
            #[cfg(test)]
            reused_ids: Default::default(),
            check,
        }
    }

    #[cfg(test)]
    pub(crate) fn reused_message_ids(&self) -> usize {
        self.reused_ids.load(Relaxed)
    }

    fn key(&self, frame: &Frame<'_>) -> Option<PendingKey<'_>> {
        let mut reservation = KeyReservation::acquire(&self.available_key_bytes)?;
        let mut writer = KeyWriter {
            bytes: Vec::new(),
            limit: reservation.held,
        };
        serde_json::to_writer(&mut writer, frame).ok()?;
        let bytes = writer.bytes;
        reservation.retain(bytes.capacity());
        Some((
            CacheKey {
                hash: self.hashes.hash_one(&bytes),
                bytes,
            },
            reservation,
        ))
    }

    fn render_segments(
        &self,
        messages: &[ChatMessage],
        opts: &RenderOptions<'_>,
    ) -> Result<(RenderedPrompt, Vec<Segment<'_>>), PromptError> {
        let mut segments = Vec::new();
        let prompt = render_with(messages, opts, |out, frame, markers, budget| {
            let key = self.key(frame);
            let hit = key
                .as_ref()
                .and_then(|(key, _)| self.entries.read().unwrap().lookup(key));
            if let Some(entry) = hit {
                budget.charge_total(entry.argument_bytes)?;
                out.push_str(&entry.text);
                #[cfg(test)]
                if matches!(frame, Frame::Message { .. }) {
                    self.reused_ids.fetch_add(entry.ids.len(), Relaxed);
                }
                segments.push(Segment::Hit(entry));
            } else {
                let start = out.len();
                let remaining = budget.0;
                frame.render(out, markers, budget)?;
                segments.push(Segment::Miss {
                    key,
                    range: start..out.len(),
                    argument_bytes: remaining - budget.0,
                });
            }
            Ok(())
        })
        .map_err(PromptError::Render)?;

        Ok((prompt, segments))
    }

    pub(crate) fn encode(
        &self,
        tok: &KimiTokenizer,
        messages: &[ChatMessage],
        opts: &RenderOptions<'_>,
    ) -> Result<Encoded, PromptError> {
        let (prompt, segments) = self.render_segments(messages, opts)?;
        // Finish validating the entire request before passing any new text to the tokenizer.
        let mut ids = Vec::new();
        for segment in segments {
            match segment {
                Segment::Hit(entry) => ids.extend_from_slice(&entry.ids),
                Segment::Miss {
                    key,
                    range,
                    argument_bytes,
                } => {
                    let text = &prompt.text[range];
                    let fresh = tok.encode(text).map_err(PromptError::Tokenize)?;
                    ids.extend_from_slice(&fresh);
                    if let Some((key, _reservation)) = key
                        && key.bytes.capacity()
                            + text.len()
                            + std::mem::size_of_val(fresh.as_slice())
                            <= CACHE_BYTES
                    {
                        let entry = Entry {
                            text: text.into(),
                            ids: fresh.into_boxed_slice(),
                            argument_bytes,
                        };
                        self.entries.write().unwrap().insert(key, entry);
                    }
                }
            }
        }
        if self.check {
            let (reference, expected) = encode_full(tok, messages, opts)?;
            assert!(
                prompt.text == reference.text,
                "incremental prompt text differs"
            );
            assert_eq!(prompt.new_turn_offset, reference.new_turn_offset);
            assert_eq!(prompt.starts_thinking, reference.starts_thinking);
            assert!(ids == expected, "incremental prompt token IDs differ");
        }
        Ok((prompt, ids))
    }
}

#[cfg(test)]
mod tests;
