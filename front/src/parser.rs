use serde::Serialize;
use serde_json::{Map, Value};
use std::collections::VecDeque;

const CLOSE_THINK_XTML: &str = "<|close|>think<|sep|>";
const OPEN_THINK_XTML: &str = "<|open|>think<|sep|>";
const OPEN_RESP_XTML: &str = "<|open|>response<|sep|>";
const CLOSE_RESP_XTML: &str = "<|close|>response<|sep|>";
const OPEN_TOOLS_XTML: &str = "<|open|>tools<|sep|>";
const CLOSE_TOOLS_XTML: &str = "<|close|>tools<|sep|>";
const CLOSE_MSG_XTML: &str = "<|close|>message<|sep|>";
const END_OF_MSG: &str = "<|end_of_msg|>";
const OPEN_THINK_HTML: &str = "<think>";
const CLOSE_THINK_HTML: &str = "</think>";

const OPEN_CALL_PREFIX: &str = "<|open|>call ";
const CLOSE_CALL_XTML: &str = "<|close|>call<|sep|>";
const OPEN_ARG_PREFIX: &str = "<|open|>argument ";
const CLOSE_ARG_XTML: &str = "<|close|>argument<|sep|>";
const OPEN_JSON_PREFIX: &str = "<|open|>json ";
const CLOSE_JSON_XTML: &str = "<|close|>json<|sep|>";
const SEP: &str = "<|sep|>";

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ParsedToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ParsedFunctionCall,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ParsedFunctionCall {
    pub name: String,
    pub arguments: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParseEvent {
    Reasoning(String),
    Content(String),
    ToolCall(ParsedToolCall),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrackedParseEvent {
    pub event: ParseEvent,
    pub content_tokens: Vec<usize>,
}

#[derive(Default)]
struct SpanItem {
    rem_bytes: usize,
    ids: Vec<usize>,
}

/// Byte-aligned FIFO tracker preserving token provenance across parser/stop buffers.
#[derive(Default)]
pub(crate) struct ByteSpanQueue {
    enabled: bool,
    queue: VecDeque<SpanItem>,
}

impl ByteSpanQueue {
    pub(crate) fn new(enabled: bool) -> Self {
        Self {
            enabled,
            queue: VecDeque::new(),
        }
    }

    pub(crate) fn enable(&mut self) {
        self.enabled = true;
    }

    pub(crate) fn push_span(&mut self, nbytes: usize, ids: Vec<usize>) {
        if !self.enabled || nbytes == 0 {
            return;
        }
        self.queue.push_back(SpanItem {
            rem_bytes: nbytes,
            ids,
        });
    }

    pub(crate) fn discard_front(&mut self, mut nbytes: usize) {
        if !self.enabled {
            return;
        }
        while nbytes > 0 {
            let Some(front) = self.queue.front_mut() else {
                break;
            };
            if front.rem_bytes <= nbytes {
                nbytes -= front.rem_bytes;
                self.queue.pop_front();
            } else {
                front.rem_bytes -= nbytes;
                nbytes = 0;
            }
        }
    }

    pub(crate) fn take_front(&mut self, mut nbytes: usize) -> Vec<usize> {
        if !self.enabled || nbytes == 0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        while nbytes > 0 {
            let Some(front) = self.queue.front_mut() else {
                break;
            };
            if !front.ids.is_empty() {
                out.append(&mut front.ids);
            }
            if front.rem_bytes <= nbytes {
                nbytes -= front.rem_bytes;
                self.queue.pop_front();
            } else {
                front.rem_bytes -= nbytes;
                nbytes = 0;
            }
        }
        out
    }

    pub(crate) fn clear(&mut self) {
        self.queue.clear();
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Thinking,
    Between,
    Content,
    Tools,
    Done,
}

/// Streaming parser for Kimi-K3.1-Pro XTML and standard `<think>` outputs.
pub struct ResponseParser {
    state: State,
    buf: String,
    spans: ByteSpanQueue,
    next_call_id: usize,
}

impl ResponseParser {
    pub fn new(starts_thinking: bool) -> Self {
        Self {
            state: if starts_thinking {
                State::Thinking
            } else {
                State::Content
            },
            buf: String::new(),
            spans: ByteSpanQueue::new(false),
            next_call_id: 1,
        }
    }

    pub fn push(&mut self, chunk: &str, out: &mut Vec<ParseEvent>) {
        if chunk.is_empty() || self.state == State::Done {
            return;
        }
        self.buf.push_str(chunk);
        self.drain_into(false, |tev| out.push(tev.event));
    }

    pub fn finish(&mut self, out: &mut Vec<ParseEvent>) {
        self.drain_into(true, |tev| out.push(tev.event));
    }

    pub fn push_tracked(
        &mut self,
        chunk: &str,
        content_tokens: Vec<usize>,
        out: &mut Vec<TrackedParseEvent>,
    ) {
        if chunk.is_empty() || self.state == State::Done {
            return;
        }
        self.spans.enable();
        self.spans.push_span(chunk.len(), content_tokens);
        self.buf.push_str(chunk);
        self.drain_into(false, |tev| out.push(tev));
    }

    pub fn finish_tracked(&mut self, out: &mut Vec<TrackedParseEvent>) {
        self.drain_into(true, |tev| out.push(tev));
    }

    fn drain_into(&mut self, eof: bool, mut emit: impl FnMut(TrackedParseEvent)) {
        loop {
            match self.state {
                State::Done => {
                    self.buf.clear();
                    self.spans.clear();
                    return;
                }
                State::Thinking => {
                    if let Some((pos, len)) =
                        find_earliest(&self.buf, &[CLOSE_THINK_XTML, CLOSE_THINK_HTML])
                    {
                        if pos > 0 {
                            emit(TrackedParseEvent {
                                event: ParseEvent::Reasoning(self.buf[..pos].to_string()),
                                content_tokens: Vec::new(),
                            });
                        }
                        self.buf.drain(..pos + len);
                        self.spans.discard_front(pos + len);
                        self.state = State::Between;
                        continue;
                    }
                    let emit_len = if eof {
                        self.buf.len()
                    } else {
                        safe_prefix_len(&self.buf, &[CLOSE_THINK_XTML, CLOSE_THINK_HTML])
                    };
                    if emit_len > 0 {
                        emit(TrackedParseEvent {
                            event: ParseEvent::Reasoning(self.buf[..emit_len].to_string()),
                            content_tokens: Vec::new(),
                        });
                        self.buf.drain(..emit_len);
                        self.spans.discard_front(emit_len);
                    }
                    return;
                }
                State::Between => {
                    // Skip leading whitespace between tags if followed by an XTML tag.
                    if self.buf.starts_with(OPEN_RESP_XTML) {
                        self.buf.drain(..OPEN_RESP_XTML.len());
                        self.spans.discard_front(OPEN_RESP_XTML.len());
                        self.state = State::Content;
                        continue;
                    }
                    if self.buf.starts_with(OPEN_TOOLS_XTML) {
                        self.buf.drain(..OPEN_TOOLS_XTML.len());
                        self.spans.discard_front(OPEN_TOOLS_XTML.len());
                        self.state = State::Tools;
                        continue;
                    }
                    if self.buf.starts_with(OPEN_THINK_XTML) {
                        self.buf.drain(..OPEN_THINK_XTML.len());
                        self.spans.discard_front(OPEN_THINK_XTML.len());
                        self.state = State::Thinking;
                        continue;
                    }
                    if self.buf.starts_with(CLOSE_MSG_XTML) {
                        self.buf.drain(..CLOSE_MSG_XTML.len());
                        self.spans.discard_front(CLOSE_MSG_XTML.len());
                        continue;
                    }
                    if self.buf.starts_with(END_OF_MSG) {
                        self.buf.drain(..END_OF_MSG.len());
                        self.spans.discard_front(END_OF_MSG.len());
                        self.state = State::Done;
                        continue;
                    }
                    if !eof
                        && is_tag_prefix(
                            &self.buf,
                            &[
                                OPEN_RESP_XTML,
                                OPEN_TOOLS_XTML,
                                OPEN_THINK_XTML,
                                CLOSE_MSG_XTML,
                                END_OF_MSG,
                            ],
                        )
                    {
                        return;
                    }
                    if self.buf.is_empty() {
                        return;
                    }
                    // Plain text directly after `</think>` or `<|close|>think<|sep|>`.
                    self.state = State::Content;
                }
                State::Content => {
                    let markers = [
                        CLOSE_RESP_XTML,
                        OPEN_TOOLS_XTML,
                        OPEN_THINK_XTML,
                        OPEN_THINK_HTML,
                        CLOSE_MSG_XTML,
                        END_OF_MSG,
                    ];
                    if let Some((pos, len)) = find_earliest(&self.buf, &markers) {
                        if pos > 0 {
                            let content_tokens = self.spans.take_front(pos);
                            emit(TrackedParseEvent {
                                event: ParseEvent::Content(self.buf[..pos].to_string()),
                                content_tokens,
                            });
                        }
                        let matched = self.buf[pos..pos + len].to_string();
                        self.buf.drain(..pos + len);
                        self.spans.discard_front(len);
                        match matched.as_str() {
                            CLOSE_RESP_XTML => self.state = State::Between,
                            OPEN_TOOLS_XTML => self.state = State::Tools,
                            OPEN_THINK_XTML | OPEN_THINK_HTML => self.state = State::Thinking,
                            CLOSE_MSG_XTML => self.state = State::Between,
                            END_OF_MSG => self.state = State::Done,
                            _ => {}
                        }
                        continue;
                    }
                    let emit_len = if eof {
                        self.buf.len()
                    } else {
                        safe_prefix_len(&self.buf, &markers)
                    };
                    if emit_len > 0 {
                        let content_tokens = self.spans.take_front(emit_len);
                        emit(TrackedParseEvent {
                            event: ParseEvent::Content(self.buf[..emit_len].to_string()),
                            content_tokens,
                        });
                        self.buf.drain(..emit_len);
                    }
                    return;
                }
                State::Tools => {
                    if let Some((pos, len)) = scan_tools_close(&self.buf) {
                        let block = self.buf[..pos].to_string();
                        let ended_msg = &self.buf[pos..pos + len] == END_OF_MSG;
                        self.buf.drain(..pos + len);
                        self.spans.discard_front(pos + len);
                        let calls = parse_tools_block(&block, &mut self.next_call_id);
                        for c in calls {
                            emit(TrackedParseEvent {
                                event: ParseEvent::ToolCall(c),
                                content_tokens: Vec::new(),
                            });
                        }
                        self.state = if ended_msg {
                            State::Done
                        } else {
                            State::Between
                        };
                        continue;
                    }
                    if eof {
                        let block = std::mem::take(&mut self.buf);
                        self.spans.clear();
                        let calls = parse_tools_block(&block, &mut self.next_call_id);
                        for c in calls {
                            emit(TrackedParseEvent {
                                event: ParseEvent::ToolCall(c),
                                content_tokens: Vec::new(),
                            });
                        }
                        self.state = State::Done;
                        return;
                    }
                    // Wait for JSON-aware closing tools marker; buffer safely.
                    return;
                }
            }
        }
    }
}

/// Parses a complete raw model response in one shot.
pub fn parse_full(raw: &str, starts_thinking: bool) -> (String, String, Vec<ParsedToolCall>) {
    let mut parser = ResponseParser::new(starts_thinking);
    let mut events = Vec::new();
    parser.push(raw, &mut events);
    parser.finish(&mut events);
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut calls = Vec::new();
    for ev in events {
        match ev {
            ParseEvent::Reasoning(s) => reasoning.push_str(&s),
            ParseEvent::Content(s) => content.push_str(&s),
            ParseEvent::ToolCall(c) => calls.push(c),
        }
    }
    (reasoning, content, calls)
}

fn find_earliest(haystack: &str, needles: &[&str]) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for &needle in needles {
        if let Some(pos) = haystack.find(needle) {
            let replace = match best {
                None => true,
                Some((bp, bl)) => pos < bp || (pos == bp && needle.len() > bl),
            };
            if replace {
                best = Some((pos, needle.len()));
            }
        }
    }
    best
}

fn is_tag_prefix(buf: &str, tags: &[&str]) -> bool {
    !buf.is_empty() && tags.iter().any(|t| t.starts_with(buf))
}

fn safe_prefix_len(buf: &str, markers: &[&str]) -> usize {
    let max_hold = markers
        .iter()
        .map(|m| m.len().saturating_sub(1))
        .max()
        .unwrap_or(0);
    let start = buf.len().saturating_sub(max_hold);
    let mut idx = start;
    while idx < buf.len() {
        if buf.is_char_boundary(idx) {
            let suffix = &buf[idx..];
            if markers.iter().any(|m| m.starts_with(suffix)) {
                return idx;
            }
        }
        idx += 1;
    }
    buf.len()
}

fn unescape_attr(s: &str) -> String {
    s.replace("&quot;", "\"").replace("&amp;", "&")
}

fn parse_attr(attrs: &str, key: &str) -> Option<String> {
    let needle = format!("{key}=\"");
    let pos = attrs.find(&needle)?;
    let rest = &attrs[pos + needle.len()..];
    let end = rest.find('"')?;
    Some(unescape_attr(&rest[..end]))
}

/// Finds `needle` outside JSON string literals and at nesting depth 0 (no raw fallback).
fn find_json_close(src: &str, needle: &str) -> Option<usize> {
    let bytes = src.as_bytes();
    let needle_bytes = needle.as_bytes();
    let mut i = 0usize;
    let mut in_str = false;
    let mut escaped = false;
    let mut depth = 0usize;
    while i < bytes.len() {
        if !in_str && depth == 0 && src.is_char_boundary(i) && bytes[i..].starts_with(needle_bytes)
        {
            return Some(i);
        }
        let b = bytes[i];
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
        } else {
            match b {
                b'"' => in_str = true,
                b'{' | b'[' => depth += 1,
                b'}' | b']' => depth = depth.saturating_sub(1),
                _ => {}
            }
        }
        i += 1;
    }
    None
}

/// If `src[i..]` opens a `<|open|>json ...>` or `<|open|>argument ...>` block,
/// returns the byte offset immediately after its matching closing tag (or `None` if incomplete).
fn skip_nested_xtml(src: &str, i: usize) -> Option<Option<usize>> {
    let rest = &src[i..];
    if let Some(after) = rest.strip_prefix(OPEN_JSON_PREFIX) {
        let sep = match after.find(SEP) {
            Some(s) => s,
            None => return Some(None),
        };
        let body_off = i + OPEN_JSON_PREFIX.len() + sep + SEP.len();
        let end = match find_json_close(&src[body_off..], CLOSE_JSON_XTML) {
            Some(e) => e,
            None => return Some(None),
        };
        return Some(Some(body_off + end + CLOSE_JSON_XTML.len()));
    }
    if let Some(after) = rest.strip_prefix(OPEN_ARG_PREFIX) {
        let sep = match after.find(SEP) {
            Some(s) => s,
            None => return Some(None),
        };
        let attrs = &after[..sep];
        let ty = parse_attr(attrs, "type").unwrap_or_else(|| "string".into());
        let body_off = i + OPEN_ARG_PREFIX.len() + sep + SEP.len();
        let end = if matches!(ty.as_str(), "object" | "array") {
            find_json_close(&src[body_off..], CLOSE_ARG_XTML)
        } else {
            src[body_off..].find(CLOSE_ARG_XTML)
        };
        return Some(end.map(|e| body_off + e + CLOSE_ARG_XTML.len()));
    }
    None
}

/// Scans an `<|open|>tools<|sep|>` body for its closing `<|close|>tools<|sep|>` or `<|end_of_msg|>`,
/// skipping JSON string/nested bodies inside `<|open|>json ...>` and object/array `<|open|>argument ...>`.
fn scan_tools_close(src: &str) -> Option<(usize, usize)> {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if !src.is_char_boundary(i) {
            i += 1;
            continue;
        }
        let rest = &src[i..];
        if rest.starts_with(CLOSE_TOOLS_XTML) {
            return Some((i, CLOSE_TOOLS_XTML.len()));
        }
        if rest.starts_with(END_OF_MSG) {
            return Some((i, END_OF_MSG.len()));
        }
        if let Some(next_i) = skip_nested_xtml(src, i) {
            i = next_i?;
            continue;
        }
        i += rest.chars().next().map_or(1, char::len_utf8);
    }
    None
}

/// Scans a `<|open|>call ...<|sep|>` body for its closing `<|close|>call<|sep|>`,
/// respecting JSON-aware `<|open|>json>` and object/array `<|open|>argument>` regions.
fn scan_call_close(src: &str) -> Option<usize> {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if !src.is_char_boundary(i) {
            i += 1;
            continue;
        }
        let rest = &src[i..];
        if rest.starts_with(CLOSE_CALL_XTML) {
            return Some(i);
        }
        if let Some(next_i) = skip_nested_xtml(src, i) {
            i = next_i?;
            continue;
        }
        i += rest.chars().next().map_or(1, char::len_utf8);
    }
    None
}

fn parse_tools_block(block: &str, next_id: &mut usize) -> Vec<ParsedToolCall> {
    let mut calls = Vec::new();
    let mut rest = block;
    while let Some(call_start) = rest.find(OPEN_CALL_PREFIX) {
        let after_open = &rest[call_start + OPEN_CALL_PREFIX.len()..];
        let Some(sep_pos) = after_open.find(SEP) else {
            break;
        };
        let attrs = &after_open[..sep_pos];
        let name = parse_attr(attrs, "tool").unwrap_or_default();
        let body_start = &after_open[sep_pos + SEP.len()..];
        let Some(call_end) = scan_call_close(body_start) else {
            break;
        };
        let body = &body_start[..call_end];
        let arguments = parse_call_body(body);
        let id = format!("call_{}", *next_id);
        *next_id += 1;
        calls.push(ParsedToolCall {
            id,
            kind: String::from("function"),
            function: ParsedFunctionCall { name, arguments },
        });
        rest = &body_start[call_end + CLOSE_CALL_XTML.len()..];
    }
    calls
}

fn parse_call_body(body: &str) -> String {
    if let Some(jpos) = body.find(OPEN_JSON_PREFIX) {
        let after = &body[jpos + OPEN_JSON_PREFIX.len()..];
        if let Some(sep) = after.find(SEP) {
            let val_start = &after[sep + SEP.len()..];
            if let Some(end) = find_json_close(val_start, CLOSE_JSON_XTML) {
                return val_start[..end].trim().to_string();
            }
        }
    }

    let mut map = Map::new();
    let mut rest = body;
    while let Some(apos) = rest.find(OPEN_ARG_PREFIX) {
        let after = &rest[apos + OPEN_ARG_PREFIX.len()..];
        let Some(sep) = after.find(SEP) else {
            break;
        };
        let attrs = &after[..sep];
        let key = parse_attr(attrs, "key").unwrap_or_default();
        let ty = parse_attr(attrs, "type").unwrap_or_else(|| "string".into());
        let val_start = &after[sep + SEP.len()..];
        let end = if matches!(ty.as_str(), "object" | "array") {
            find_json_close(val_start, CLOSE_ARG_XTML)
        } else {
            val_start.find(CLOSE_ARG_XTML)
        };
        let Some(end) = end else {
            break;
        };
        let raw_val = &val_start[..end];
        let value = match ty.as_str() {
            "string" => Value::String(raw_val.to_string()),
            "number" | "boolean" | "null" | "object" | "array" => {
                serde_json::from_str::<Value>(raw_val.trim())
                    .unwrap_or_else(|_| Value::String(raw_val.to_string()))
            }
            _ => Value::String(raw_val.to_string()),
        };
        map.insert(key, value);
        rest = &val_start[end + CLOSE_ARG_XTML.len()..];
    }
    serde_json::to_string(&Value::Object(map)).unwrap_or_else(|_| "{}".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_xtml_stream_at_every_chunk_size() {
        let raw = concat!(
            "step 1<|close|>think<|sep|><|open|>response<|sep|>Checking.<|close|>response<|sep|>",
            "<|open|>tools<|sep|>",
            "<|open|>call tool=\"get&amp;&quot;w\" index=\"1\"<|sep|>",
            "<|open|>argument key=\"code\" type=\"string\"<|sep|>00123<|close|>argument<|sep|>",
            "<|open|>argument key=\"a&quot;b\" type=\"array\"<|sep|>[1, 2]<|close|>argument<|sep|>",
            "<|open|>argument key=\"obj\" type=\"object\"<|sep|>{\"s\":\"<|close|>argument<|sep|>\"}<|close|>argument<|sep|>",
            "<|close|>call<|sep|>",
            "<|open|>call tool=\"raw\" index=\"2\"<|sep|>",
            "<|open|>json type=\"object\"<|sep|>{\"x\": 1, \"s\": \"<|close|>json<|sep|>\"}<|close|>json<|sep|>",
            "<|close|>call<|sep|>",
            "<|close|>tools<|sep|><|close|>message<|sep|><|end_of_msg|>",
        );

        for step in [1, 2, 3, 7, 19, raw.len()] {
            let mut p = ResponseParser::new(true);
            let mut evs = Vec::new();
            let mut i = 0;
            while i < raw.len() {
                let mut end = (i + step).min(raw.len());
                while !raw.is_char_boundary(end) {
                    end += 1;
                }
                p.push(&raw[i..end], &mut evs);
                i = end;
            }
            p.finish(&mut evs);
            let (mut r, mut c, mut calls) = (String::new(), String::new(), Vec::new());
            for ev in evs {
                match ev {
                    ParseEvent::Reasoning(s) => r.push_str(&s),
                    ParseEvent::Content(s) => c.push_str(&s),
                    ParseEvent::ToolCall(tc) => calls.push(tc),
                }
            }
            assert_eq!(r, "step 1", "step={step}");
            assert_eq!(c, "Checking.", "step={step}");
            assert_eq!(calls.len(), 2, "step={step}");
            assert_eq!(calls[0].function.name, "get&\"w");
            let v0: Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
            assert_eq!(v0["code"], "00123");
            assert_eq!(v0["a\"b"], serde_json::json!([1, 2]));
            assert_eq!(v0["obj"]["s"], "<|close|>argument<|sep|>");
            assert_eq!(calls[1].function.name, "raw");
            let v1: Value = serde_json::from_str(&calls[1].function.arguments).unwrap();
            assert_eq!(v1["x"], 1);
            assert_eq!(v1["s"], "<|close|>json<|sep|>");
        }
    }

    #[test]
    fn parses_standard_html_think_tags() {
        let (r, c, calls) = parse_full("<think>reasoning here</think>Final answer.", false);
        assert_eq!(r, "reasoning here");
        assert_eq!(c, "Final answer.");
        assert!(calls.is_empty());
    }

    #[test]
    fn parses_non_ascii_utf8_in_raw_tool_arguments_without_panic() {
        let raw = concat!(
            "<|open|>tools<|sep|>",
            "<|open|>call tool=\"weather\" index=\"1\"<|sep|>",
            "<|open|>argument key=\"city\" type=\"object\"<|sep|>",
            "/* Łódź 🚀 */ {\"city\":\"Łódź\",\"note\":\"北京\"}",
            "<|close|>argument<|sep|>",
            "<|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|><|end_of_msg|>",
        );
        let (_, _, calls) = parse_full(raw, false);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "weather");
        assert!(calls[0].function.arguments.contains("Łódź"));
    }

    #[test]
    fn ignores_outer_tools_and_eom_closers_inside_json_strings_across_chunks() {
        let raw = concat!(
            "<|open|>tools<|sep|>",
            "<|open|>call tool=\"raw\" index=\"1\"<|sep|>",
            "<|open|>json type=\"object\"<|sep|>",
            "{\"s\":\"<|close|>json<|sep|><|close|>call<|sep|><|close|>tools<|sep|><|end_of_msg|>\",\"ok\":true}",
            "<|close|>json<|sep|>",
            "<|close|>call<|sep|>",
            "<|close|>tools<|sep|><|close|>message<|sep|><|end_of_msg|>",
        );
        for step in [1, 3, 11, raw.len()] {
            let mut p = ResponseParser::new(false);
            let mut evs = Vec::new();
            let mut i = 0;
            while i < raw.len() {
                let mut end = (i + step).min(raw.len());
                while !raw.is_char_boundary(end) {
                    end += 1;
                }
                p.push(&raw[i..end], &mut evs);
                i = end;
            }
            p.finish(&mut evs);
            let calls: Vec<_> = evs
                .into_iter()
                .filter_map(|e| match e {
                    ParseEvent::ToolCall(c) => Some(c),
                    _ => None,
                })
                .collect();
            assert_eq!(calls.len(), 1, "step={step}");
            let v: Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
            assert_eq!(
                v["s"],
                "<|close|>json<|sep|><|close|>call<|sep|><|close|>tools<|sep|><|end_of_msg|>"
            );
            assert_eq!(v["ok"], true);
        }
    }

    #[test]
    fn tracked_parser_emits_only_visible_content_token_indices() {
        let chunks = [
            "plan",
            "<|close|>",
            "think<|sep|>",
            "<|open|>response",
            "<|sep|>Hello",
            "<|",
            " world",
            "<|close|>response<|sep|>",
            "<|open|>tools<|sep|>",
            "<|open|>call tool=\"f\" index=\"1\"<|sep|><|close|>call<|sep|>",
            "<|close|>tools<|sep|>",
            "<|open|>response<|sep|>!",
            "<|end_of_msg|>",
        ];
        let mut p = ResponseParser::new(true);
        let mut out = Vec::new();
        for (idx, &ch) in chunks.iter().enumerate() {
            p.push_tracked(ch, vec![idx], &mut out);
        }
        p.finish_tracked(&mut out);

        let mut visible_text = String::new();
        let mut visible_toks = Vec::new();
        for ev in out {
            if let ParseEvent::Content(s) = ev.event {
                visible_text.push_str(&s);
                visible_toks.extend(ev.content_tokens);
            }
        }
        assert_eq!(visible_text, "Hello<| world!");
        // Tokens 4 ("<|sep|>Hello"), 5 ("<|"), 6 (" world"), 11 ("<|open|>response<|sep|>!")
        assert_eq!(visible_toks, vec![4, 5, 6, 11]);
    }
}
