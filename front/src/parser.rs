use serde::Serialize;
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

const THINK_TO_RESPONSE: &str = "<|close|>think<|sep|><|open|>response<|sep|>";
const DISABLED_THINKING_MARKERS: &[&str] = &[
    THINK_TO_RESPONSE,
    CLOSE_RESP_XTML,
    OPEN_TOOLS_XTML,
    OPEN_THINK_XTML,
    OPEN_THINK_HTML,
    CLOSE_MSG_XTML,
    END_OF_MSG,
];

// Only thinking-disabled streams match THINK_TO_RESPONSE within visible content.
const CONTENT_MARKERS: &[&str] = DISABLED_THINKING_MARKERS.split_at(1).1;

const OPEN_CALL_PREFIX: &str = "<|open|>call ";
const CLOSE_CALL_XTML: &str = "<|close|>call<|sep|>";
const OPEN_ARG_PREFIX: &str = "<|open|>argument ";
const CLOSE_ARG_XTML: &str = "<|close|>argument<|sep|>";
const OPEN_JSON_PREFIX: &str = "<|open|>json ";
const CLOSE_JSON_XTML: &str = "<|close|>json<|sep|>";
const SEP: &str = "<|sep|>";

/// Markers a string or scalar argument value is scanned for: its close tag, and structure that
/// may mean the argument was never closed.
const ARG_END_MARKERS: [&str; 5] = [
    CLOSE_ARG_XTML,
    CLOSE_CALL_XTML,
    OPEN_CALL_PREFIX,
    CLOSE_TOOLS_XTML,
    END_OF_MSG,
];

/// Where a string or scalar argument value ends.
///
/// The value ends at its close tag, unless a complete call header (`<|open|>call ...<|sep|>`,
/// with or without the previous call's close tag right before it) comes first: then the
/// argument was never closed and the next call starts there. Other markup inside the value,
/// such as a literal call or tools close tag in file content, is held back until it is known
/// which: a later argument close tag makes it ordinary text. If the output ends with the
/// argument still open, it ends at the first tools close or end of message (with a call close
/// right before it), if any; otherwise the value is a truncated prefix.
#[derive(Default)]
struct ArgEndScan {
    /// Buffer offset where scanning resumes; nothing before it ends the value.
    from: usize,
    /// Start of the first marker that may end the value; text from here on is held back.
    hold: Option<usize>,
    /// Where the value ends if the output ends without an argument close tag.
    at_eof: Option<usize>,
}

enum ArgEnd {
    /// The argument close tag starts here.
    Closed(usize),
    /// The argument was never closed; the next structural element starts here.
    Unclosed(usize),
    /// Bytes before this offset are argument text; more input is needed to decide the rest.
    Text(usize),
}

impl ArgEndScan {
    fn advance(&mut self, buf: &str) -> ArgEnd {
        let mut i = self.from;
        while let Some(off) = buf[i..].find("<|") {
            let p = i + off;
            let rest = &buf[p..];
            if rest.starts_with(CLOSE_ARG_XTML) {
                return ArgEnd::Closed(p);
            }
            if rest.starts_with(OPEN_CALL_PREFIX) {
                let after = p + OPEN_CALL_PREFIX.len();
                match buf[after..].find("<|").map(|q| &buf[after + q..]) {
                    Some(next) if next.starts_with(SEP) => {
                        let start = if buf[..p].ends_with(CLOSE_CALL_XTML) {
                            p - CLOSE_CALL_XTML.len()
                        } else {
                            p
                        };
                        return ArgEnd::Unclosed(start);
                    }
                    Some(next) if !SEP.starts_with(next) => {
                        self.hold.get_or_insert(p);
                        i = p + 2;
                        continue;
                    }
                    _ => return self.wait_at(p),
                }
            }
            if rest.starts_with(CLOSE_TOOLS_XTML) || rest.starts_with(END_OF_MSG) {
                self.hold.get_or_insert(p);
                let start = if buf[..p].ends_with(CLOSE_CALL_XTML) {
                    p - CLOSE_CALL_XTML.len()
                } else {
                    p
                };
                self.at_eof.get_or_insert(start);
            } else if rest.starts_with(CLOSE_CALL_XTML) {
                self.hold.get_or_insert(p);
            } else if ARG_END_MARKERS.iter().any(|m| m.starts_with(rest)) {
                return self.wait_at(p);
            }
            i = p + 2;
        }
        let end = if buf.ends_with('<') { buf.len() - 1 } else { buf.len() };
        self.wait_at(end.max(i.min(buf.len())))
    }

    fn wait_at(&mut self, p: usize) -> ArgEnd {
        self.from = p;
        ArgEnd::Text(self.hold.unwrap_or(p))
    }

    /// The first `n` bytes of the buffer were consumed (never past `hold`).
    fn consumed(&mut self, n: usize) {
        self.from = self.from.saturating_sub(n);
        self.hold = self.hold.map(|h| h.saturating_sub(n));
        self.at_eof = self.at_eof.map(|h| h.saturating_sub(n));
    }
}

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

/// Incremental parser output.
///
/// Tool calls are streamed as `ToolCallStart` (as soon as the call header and function
/// name are parsed), zero or more `ToolCallArgs` fragments, and a terminal `ToolCallEnd`.
/// Concatenating every `ToolCallArgs::delta` of one `index` yields the exact canonical
/// `function.arguments` string; the result does not depend on how the raw model output
/// is chunked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParseEvent {
    Reasoning(String),
    Content(String),
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
    },
    ToolCallArgs {
        index: usize,
        delta: String,
    },
    /// `complete == false` means the call was never explicitly closed with
    /// `<|close|>call<|sep|>`: the output ended (EOF/truncation) inside the call, the
    /// enclosing tools block/message ended first, the next call opened first, or an argument
    /// was still open when one of these happened. The streamed arguments are then a strict
    /// prefix of a well-formed value. If the output was cut inside a call *header*, an
    /// incomplete `ToolCallEnd` is emitted without a preceding `ToolCallStart` (the header is
    /// never reported), so the response is still flagged as truncated.
    ToolCallEnd {
        index: usize,
        complete: bool,
    },
}

/// Reassembles incremental tool-call events into complete `ParsedToolCall` values.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ToolCallAccumulator {
    calls: Vec<(usize, ParsedToolCall)>,
    completed: usize,
    truncated: bool,
}

impl ToolCallAccumulator {
    pub fn start(&mut self, index: usize, id: String, name: String) {
        self.calls.push((
            index,
            ParsedToolCall {
                id,
                kind: String::from("function"),
                function: ParsedFunctionCall {
                    name,
                    arguments: String::new(),
                },
            },
        ));
    }

    pub fn append(&mut self, index: usize, delta: &str) {
        if let Some((_, call)) = self.calls.iter_mut().rev().find(|(i, _)| *i == index) {
            call.function.arguments.push_str(delta);
        }
    }

    pub fn end(&mut self, complete: bool) {
        if complete {
            self.completed += 1;
        } else {
            self.truncated = true;
        }
    }

    /// Feeds one parser event; returns `false` for non-tool events.
    pub fn absorb(&mut self, ev: &ParseEvent) -> bool {
        match ev {
            ParseEvent::ToolCallStart { index, id, name } => {
                self.start(*index, id.clone(), name.clone());
            }
            ParseEvent::ToolCallArgs { index, delta } => self.append(*index, delta),
            ParseEvent::ToolCallEnd { complete, .. } => self.end(*complete),
            _ => return false,
        }
        true
    }

    pub fn is_empty(&self) -> bool {
        self.calls.is_empty()
    }

    /// True when at least one call was not explicitly closed, including a call whose header
    /// was cut off before it could be reported (truncated output).
    pub fn has_incomplete(&self) -> bool {
        self.truncated || self.completed < self.calls.len()
    }

    pub fn into_calls(self) -> Vec<ParsedToolCall> {
        self.calls.into_iter().map(|(_, c)| c).collect()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrackedParseEvent {
    pub event: ParseEvent,
    pub content_tokens: Vec<usize>,
}

pub(crate) struct SpannedParseEvent {
    pub event: ParseEvent,
    pub spans: Vec<ByteSpan>,
}

impl From<SpannedParseEvent> for TrackedParseEvent {
    fn from(ev: SpannedParseEvent) -> Self {
        Self {
            event: ev.event,
            content_tokens: span_ids(ev.spans),
        }
    }
}

pub(crate) struct ByteSpan {
    rem_bytes: usize,
    ids: Vec<usize>,
}

pub(crate) fn span_ids(spans: impl IntoIterator<Item = ByteSpan>) -> Vec<usize> {
    let mut groups = spans.into_iter().map(|span| span.ids);
    let mut ids = groups.next().unwrap_or_default();
    ids.extend(groups.flatten());
    ids
}

/// Byte-aligned FIFO tracker preserving token provenance across parser/stop buffers.
#[derive(Default)]
pub(crate) struct ByteSpanQueue {
    queue: VecDeque<ByteSpan>,
}

impl ByteSpanQueue {
    pub(crate) fn extend(&mut self, spans: Vec<ByteSpan>) {
        self.queue.extend(spans);
    }

    pub(crate) fn discard_front(&mut self, mut nbytes: usize) {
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

    pub(crate) fn take_front(&mut self, mut nbytes: usize) -> impl Iterator<Item = ByteSpan> + '_ {
        std::iter::from_fn(move || {
            if nbytes == 0 {
                return None;
            }
            let front = self.queue.front_mut()?;
            if nbytes >= front.rem_bytes {
                nbytes -= front.rem_bytes;
                return self.queue.pop_front();
            }
            // The first visible byte claims this group's logprobs. Keep the remaining
            // byte length so later groups retain their offsets.
            front.rem_bytes -= nbytes;
            Some(ByteSpan {
                rem_bytes: std::mem::take(&mut nbytes),
                ids: std::mem::take(&mut front.ids),
            })
        })
    }

    pub(crate) fn clear(&mut self) {
        self.queue.clear();
    }

    /// Smallest token id still queued (ids are queued in increasing order).
    pub(crate) fn first_id(&self) -> Option<usize> {
        self.queue.iter().find_map(|item| item.ids.first().copied())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Preamble(usize),
    Thinking,
    Between,
    Content,
    Tools,
    Done,
}

/// Streaming parser for Kimi-K3.1-Pro XTML and standard `<think>` outputs.
pub struct ResponseParser {
    content_markers: &'static [&'static str],
    stops: Vec<String>,
    state: State,
    buf: String,
    spans: ByteSpanQueue,
    next_call_id: usize,
    tools: ToolsState,
}

impl ResponseParser {
    pub fn new(starts_thinking: bool) -> Self {
        // Between accepts an optional opening response tag and otherwise enters content
        // as soon as the first plain text arrives.
        Self {
            state: if starts_thinking {
                State::Thinking
            } else {
                State::Between
            },
            content_markers: if starts_thinking {
                CONTENT_MARKERS
            } else {
                DISABLED_THINKING_MARKERS
            },
            stops: Vec::new(),
            buf: String::new(),
            spans: ByteSpanQueue::default(),
            next_call_id: 1,
            tools: ToolsState::Idle,
        }
    }

    pub(crate) fn buffered(starts_thinking: bool, stops: &[String]) -> Self {
        let mut parser = Self::new(starts_thinking);
        if !starts_thinking {
            parser.state = State::Preamble(0);
            parser.content_markers = CONTENT_MARKERS;
            parser.stops = stops.to_vec();
        }
        parser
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
        self.push_spanned(chunk, content_tokens, |ev| out.push(ev.into()));
    }

    pub(crate) fn push_spanned(
        &mut self,
        chunk: &str,
        ids: Vec<usize>,
        emit: impl FnMut(SpannedParseEvent),
    ) {
        if chunk.is_empty() || self.state == State::Done {
            return;
        }
        self.spans.queue.push_back(ByteSpan {
            rem_bytes: chunk.len(),
            ids,
        });
        self.buf.push_str(chunk);
        self.drain_into(false, emit);
    }

    pub fn finish_tracked(&mut self, out: &mut Vec<TrackedParseEvent>) {
        self.finish_spanned(|ev| out.push(ev.into()));
    }

    pub(crate) fn finish_spanned(&mut self, emit: impl FnMut(SpannedParseEvent)) {
        self.drain_into(true, emit);
    }

    /// Smallest token id whose bytes are still buffered and may yet be emitted as content.
    pub(crate) fn first_pending_token(&self) -> Option<usize> {
        self.spans.first_id()
    }

    // When thinking is disabled the model can still close an implicit think block.
    // Hold its ambiguous opening prose until a marker, user stop, or EOF settles
    // the channel. Resume scanning at the last possible partial marker per delta.
    fn resolve_preamble(
        &mut self,
        from: usize,
        eof: bool,
        emit: &mut impl FnMut(SpannedParseEvent),
    ) -> bool {
        let tail = &self.buf[from..];
        let structural = find_earliest(tail, CONTENT_MARKERS);
        let opening = find_earliest(tail, &[THINK_TO_RESPONSE, OPEN_RESP_XTML]);
        let marker = structural.into_iter().chain(opening).min_by_key(|&(pos, _)| pos);
        let plain = match marker {
            Some((pos, _)) => pos,
            None if eof => tail.len(),
            None => safe_prefix_len(tail, CONTENT_MARKERS)
                .min(safe_prefix_len(tail, &[THINK_TO_RESPONSE, OPEN_RESP_XTML])),
        };
        let end = from + plain;
        let stopped = self.stops.iter().any(|stop| {
            let mut lo = from.saturating_sub(stop.len());
            while !self.buf.is_char_boundary(lo) {
                lo -= 1;
            }
            self.buf[lo..end].contains(stop)
        });
        if !stopped && let Some((_, len)) = marker {
            let tag = &self.buf[end..end + len];
            if tag == THINK_TO_RESPONSE {
                if end > 0 {
                    emit(SpannedParseEvent {
                        event: ParseEvent::Reasoning(self.buf[..end].to_owned()),
                        spans: Vec::new(),
                    });
                }
                self.consume(end + len);
            } else if end == 0 && tag == OPEN_RESP_XTML {
                self.consume(len);
            }
        } else if !stopped && !eof {
            self.state = State::Preamble(end);
            return false;
        }
        self.state = State::Content;
        true
    }

    fn drain_into(&mut self, eof: bool, mut emit: impl FnMut(SpannedParseEvent)) {
        loop {
            match self.state {
                State::Preamble(from) => {
                    if !self.resolve_preamble(from, eof, &mut emit) {
                        return;
                    }
                }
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
                            emit(SpannedParseEvent {
                                event: ParseEvent::Reasoning(self.buf[..pos].to_string()),
                                spans: Vec::new(),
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
                        emit(SpannedParseEvent {
                            event: ParseEvent::Reasoning(self.buf[..emit_len].to_string()),
                            spans: Vec::new(),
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
                    if let Some((pos, len)) = find_earliest(&self.buf, self.content_markers) {
                        if pos > 0 {
                            let spans = self.spans.take_front(pos).collect();
                            emit(SpannedParseEvent {
                                event: ParseEvent::Content(self.buf[..pos].to_string()),
                                spans,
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
                            THINK_TO_RESPONSE => {} // The preamble already streamed as content.
                            _ => unreachable!("unknown content marker"),
                        }
                        continue;
                    }
                    let emit_len = if eof {
                        self.buf.len()
                    } else {
                        safe_prefix_len(&self.buf, self.content_markers)
                    };
                    if emit_len > 0 {
                        let spans = self.spans.take_front(emit_len).collect();
                        emit(SpannedParseEvent {
                            event: ParseEvent::Content(self.buf[..emit_len].to_string()),
                            spans,
                        });
                        self.buf.drain(..emit_len);
                    }
                    return;
                }
                State::Tools => {
                    let mut evs = Vec::new();
                    let next = self.drain_tools(eof, &mut evs);
                    for event in evs {
                        emit(SpannedParseEvent {
                            event,
                            spans: Vec::new(),
                        });
                    }
                    match next {
                        Some(st) => {
                            self.state = st;
                            continue;
                        }
                        None => return,
                    }
                }
            }
        }
    }

    /// Drops `n` leading bytes of non-content markup from the buffer and provenance queue.
    fn consume(&mut self, n: usize) {
        self.buf.drain(..n);
        self.spans.discard_front(n);
    }

    /// Advances the incremental `<|open|>tools<|sep|>` sub-parser.
    ///
    /// Returns `Some(next_state)` once the tools block ends (or at EOF), or `None` when more
    /// input is needed. Tool-call events are appended to `out` as soon as they are known.
    fn drain_tools(&mut self, eof: bool, out: &mut Vec<ParseEvent>) -> Option<State> {
        loop {
            let tools = std::mem::take(&mut self.tools);
            let step = match tools {
                ToolsState::Idle => self.tools_idle(eof, out),
                ToolsState::Header => self.tools_header(eof, out),
                ToolsState::Call(call) => self.tools_call(call, eof, out),
            };
            match step {
                ToolsStep::Continue(next) => self.tools = next,
                ToolsStep::Wait(next) => {
                    self.tools = next;
                    return None;
                }
                ToolsStep::Exit(state) => {
                    self.tools = ToolsState::Idle;
                    if state == State::Done {
                        self.buf.clear();
                        self.spans.clear();
                    }
                    return Some(state);
                }
            }
        }
    }

    fn tools_idle(&mut self, eof: bool, out: &mut Vec<ParseEvent>) -> ToolsStep {
        let markers = [OPEN_CALL_PREFIX, CLOSE_TOOLS_XTML, END_OF_MSG];
        if let Some((pos, len)) = find_earliest(&self.buf, &markers) {
            let matched = &self.buf[pos..pos + len];
            let next = match matched {
                OPEN_CALL_PREFIX => ToolsStep::Continue(ToolsState::Header),
                CLOSE_TOOLS_XTML => ToolsStep::Exit(State::Between),
                _ => ToolsStep::Exit(State::Done),
            };
            self.consume(pos + len);
            return next;
        }
        if eof {
            // Output cut inside what may be the next `<|open|>call ` tag: another call was
            // starting, so the set of calls is incomplete.
            if safe_prefix_len(&self.buf, &[OPEN_CALL_PREFIX]) < self.buf.len() {
                self.push_truncated_header(out);
            }
            return ToolsStep::Exit(State::Done);
        }
        let junk = safe_prefix_len(&self.buf, &markers);
        self.consume(junk);
        ToolsStep::Wait(ToolsState::Idle)
    }

    /// Output ended inside a call header (before its `<|sep|>`): the call is not reported, but
    /// an incomplete end marker flags the tool-call set as truncated.
    fn push_truncated_header(&mut self, out: &mut Vec<ParseEvent>) {
        out.push(ParseEvent::ToolCallEnd {
            index: self.next_call_id - 1,
            complete: false,
        });
    }

    fn tools_header(&mut self, eof: bool, out: &mut Vec<ParseEvent>) -> ToolsStep {
        let Some(sep) = self.buf.find(SEP) else {
            if eof {
                self.push_truncated_header(out);
                return ToolsStep::Exit(State::Done);
            }
            return ToolsStep::Wait(ToolsState::Header);
        };
        let name = parse_attr(&self.buf[..sep], "tool").unwrap_or_default();
        self.consume(sep + SEP.len());
        let index = self.next_call_id - 1;
        let id = format!("call_{}", self.next_call_id);
        self.next_call_id += 1;
        out.push(ParseEvent::ToolCallStart { index, id, name });
        ToolsStep::Continue(ToolsState::Call(ActiveCall::new(index)))
    }

    fn tools_call(
        &mut self,
        mut call: ActiveCall,
        eof: bool,
        out: &mut Vec<ParseEvent>,
    ) -> ToolsStep {
        loop {
            let scan = std::mem::replace(&mut call.scan, BodyScan::Between);
            match scan {
                BodyScan::Between => {
                    let markers = [
                        OPEN_JSON_PREFIX,
                        OPEN_ARG_PREFIX,
                        CLOSE_CALL_XTML,
                        OPEN_CALL_PREFIX,
                        CLOSE_TOOLS_XTML,
                        END_OF_MSG,
                    ];
                    let Some((pos, len)) = find_earliest(&self.buf, &markers) else {
                        if eof {
                            self.buf.clear();
                            self.spans.clear();
                            out.push(ParseEvent::ToolCallEnd {
                                index: call.index,
                                complete: false,
                            });
                            return ToolsStep::Exit(State::Done);
                        }
                        let junk = safe_prefix_len(&self.buf, &markers);
                        self.consume(junk);
                        return ToolsStep::Wait(ToolsState::Call(call));
                    };
                    let matched = self.buf[pos..pos + len].to_string();
                    self.consume(pos + len);
                    match matched.as_str() {
                        OPEN_JSON_PREFIX => {
                            let emit = call.shape == ArgsShape::Undecided;
                            if emit {
                                call.shape = ArgsShape::Json;
                            }
                            call.scan = BodyScan::JsonHeader { emit };
                        }
                        OPEN_ARG_PREFIX => call.scan = BodyScan::ArgHeader,
                        CLOSE_CALL_XTML => {
                            let tail = match call.shape {
                                ArgsShape::Undecided => "{}",
                                ArgsShape::Object { .. } => "}",
                                ArgsShape::Json => "",
                            };
                            push_args(out, call.index, tail);
                            out.push(ParseEvent::ToolCallEnd {
                                index: call.index,
                                complete: true,
                            });
                            return ToolsStep::Continue(ToolsState::Idle);
                        }
                        OPEN_CALL_PREFIX => {
                            // A new call opened before this one was closed: end this call as
                            // incomplete (arguments stay a truncated prefix) and parse the new
                            // call's header normally, so its arguments are never merged here.
                            out.push(ParseEvent::ToolCallEnd {
                                index: call.index,
                                complete: false,
                            });
                            return ToolsStep::Continue(ToolsState::Header);
                        }
                        other => {
                            // The tools block or message ended without `<|close|>call<|sep|>`:
                            // the call is unclosed, so keep its arguments as a truncated prefix
                            // instead of synthesizing a closing brace.
                            out.push(ParseEvent::ToolCallEnd {
                                index: call.index,
                                complete: false,
                            });
                            return if other == CLOSE_TOOLS_XTML {
                                ToolsStep::Exit(State::Between)
                            } else {
                                ToolsStep::Exit(State::Done)
                            };
                        }
                    }
                }
                BodyScan::JsonHeader { emit } => {
                    let Some(sep) = self.buf.find(SEP) else {
                        call.scan = BodyScan::JsonHeader { emit };
                        if eof {
                            return self.tools_call_eof(call, out);
                        }
                        return ToolsStep::Wait(ToolsState::Call(call));
                    };
                    self.consume(sep + SEP.len());
                    call.scan = BodyScan::JsonBody {
                        emit,
                        scan: JsonScan::default(),
                        started: false,
                        pending_ws: String::new(),
                    };
                }
                BodyScan::JsonBody {
                    emit,
                    mut scan,
                    mut started,
                    mut pending_ws,
                } => {
                    let (used, closed) = scan.advance(&self.buf, CLOSE_JSON_XTML);
                    if emit {
                        // Canonical value is the trimmed body: drop leading whitespace and hold
                        // trailing whitespace until a non-whitespace character follows it.
                        let mut delta = String::new();
                        for ch in self.buf[..used].chars() {
                            if ch.is_whitespace() {
                                if started {
                                    pending_ws.push(ch);
                                }
                            } else {
                                delta.push_str(&pending_ws);
                                pending_ws.clear();
                                delta.push(ch);
                                started = true;
                            }
                        }
                        push_args(out, call.index, &delta);
                    }
                    self.consume(used);
                    if closed {
                        self.consume(CLOSE_JSON_XTML.len());
                        continue;
                    }
                    call.scan = BodyScan::JsonBody {
                        emit,
                        scan,
                        started,
                        pending_ws,
                    };
                    if eof {
                        return self.tools_call_eof(call, out);
                    }
                    return ToolsStep::Wait(ToolsState::Call(call));
                }
                BodyScan::ArgHeader => {
                    let Some(sep) = self.buf.find(SEP) else {
                        call.scan = BodyScan::ArgHeader;
                        if eof {
                            return self.tools_call_eof(call, out);
                        }
                        return ToolsStep::Wait(ToolsState::Call(call));
                    };
                    let attrs = &self.buf[..sep];
                    let key = parse_attr(attrs, "key").unwrap_or_default();
                    let ty = parse_attr(attrs, "type").unwrap_or_else(|| "string".into());
                    self.consume(sep + SEP.len());
                    let emit = call.accepts_key(&key);
                    if emit && call.shape == ArgsShape::Undecided {
                        call.shape = ArgsShape::Object { entries: 0 };
                        push_args(out, call.index, "{");
                    }
                    match ty.as_str() {
                        "number" | "boolean" | "null" | "object" | "array" => {
                            call.scan = BodyScan::ArgRaw {
                                emit,
                                key,
                                json_aware: matches!(ty.as_str(), "object" | "array"),
                                scan: JsonScan::default(),
                                raw: String::new(),
                                end: ArgEndScan::default(),
                            };
                        }
                        _ => {
                            if emit {
                                let sep = call.next_entry_separator();
                                let mut head = String::from(sep);
                                head.push_str(&json_string(&key));
                                head.push_str(":\"");
                                push_args(out, call.index, &head);
                            }
                            call.scan = BodyScan::ArgString {
                                emit,
                                end: ArgEndScan::default(),
                            };
                        }
                    }
                }
                BodyScan::ArgString { emit, mut end } => {
                    let (text_len, unclosed) = match end.advance(&self.buf) {
                        ArgEnd::Closed(at) => {
                            if emit {
                                let mut delta = json_string_fragment(&self.buf[..at]);
                                delta.push('"');
                                push_args(out, call.index, &delta);
                            }
                            self.consume(at + CLOSE_ARG_XTML.len());
                            continue;
                        }
                        ArgEnd::Unclosed(at) => (at, true),
                        ArgEnd::Text(_) if eof => match end.at_eof {
                            Some(at) => (at, true),
                            // A trailing partial close tag is never flushed (not even at EOF),
                            // so the streamed text is always a prefix of the final arguments.
                            None => (safe_prefix_len(&self.buf, &[CLOSE_ARG_XTML]), false),
                        },
                        ArgEnd::Text(ready) => (ready, false),
                    };
                    if emit {
                        push_args(out, call.index, &json_string_fragment(&self.buf[..text_len]));
                    }
                    self.consume(text_len);
                    end.consumed(text_len);
                    if unclosed {
                        return self.abandon_call(call.index, out);
                    }
                    call.scan = BodyScan::ArgString { emit, end };
                    if eof {
                        return self.tools_call_eof(call, out);
                    }
                    return ToolsStep::Wait(ToolsState::Call(call));
                }
                BodyScan::ArgRaw {
                    emit,
                    key,
                    json_aware,
                    mut scan,
                    mut raw,
                    mut end,
                } => {
                    let (used, closed) = if json_aware {
                        scan.advance(&self.buf, CLOSE_ARG_XTML)
                    } else {
                        match end.advance(&self.buf) {
                            ArgEnd::Closed(at) => (at, true),
                            ArgEnd::Unclosed(at) => {
                                self.consume(at);
                                return self.abandon_call(call.index, out);
                            }
                            ArgEnd::Text(_) if eof && let Some(at) = end.at_eof => {
                                self.consume(at);
                                return self.abandon_call(call.index, out);
                            }
                            ArgEnd::Text(ready) => (ready, false),
                        }
                    };
                    raw.push_str(&self.buf[..used]);
                    self.consume(used);
                    end.consumed(if json_aware { 0 } else { used });
                    if closed {
                        self.consume(CLOSE_ARG_XTML.len());
                        if emit {
                            // A valid JSON value keeps the model's own text (key order, spacing,
                            // number spelling), so that rendering these arguments back yields the
                            // markup the model generated; anything else becomes a string.
                            let text = raw.trim();
                            let mut entry = String::from(call.next_entry_separator());
                            entry.push_str(&json_string(&key));
                            entry.push(':');
                            if serde_json::from_str::<serde_json::Value>(text).is_ok() {
                                entry.push_str(text);
                            } else {
                                entry.push_str(&json_string(&raw));
                            }
                            push_args(out, call.index, &entry);
                        }
                        continue;
                    }
                    call.scan = BodyScan::ArgRaw {
                        emit,
                        key,
                        json_aware,
                        scan,
                        raw,
                        end,
                    };
                    if eof {
                        return self.tools_call_eof(call, out);
                    }
                    return ToolsStep::Wait(ToolsState::Call(call));
                }
            }
        }
    }

    /// An argument was still open when the call closed, the next call opened, or the tools block
    /// or message ended. The call ends incomplete with its arguments as a truncated prefix, and
    /// the marker at the head of the buffer is parsed as structure, so a following call is parsed
    /// separately.
    fn abandon_call(&mut self, index: usize, out: &mut Vec<ParseEvent>) -> ToolsStep {
        out.push(ParseEvent::ToolCallEnd {
            index,
            complete: false,
        });
        if self.buf.starts_with(CLOSE_CALL_XTML) {
            self.consume(CLOSE_CALL_XTML.len());
            return ToolsStep::Continue(ToolsState::Idle);
        }
        if self.buf.starts_with(OPEN_CALL_PREFIX) {
            self.consume(OPEN_CALL_PREFIX.len());
            return ToolsStep::Continue(ToolsState::Header);
        }
        if self.buf.starts_with(CLOSE_TOOLS_XTML) {
            self.consume(CLOSE_TOOLS_XTML.len());
            return ToolsStep::Exit(State::Between);
        }
        self.consume(END_OF_MSG.len().min(self.buf.len()));
        ToolsStep::Exit(State::Done)
    }

    /// Output ended inside a call body: whatever was streamed so far stays as a truncated prefix.
    fn tools_call_eof(&mut self, call: ActiveCall, out: &mut Vec<ParseEvent>) -> ToolsStep {
        self.buf.clear();
        self.spans.clear();
        out.push(ParseEvent::ToolCallEnd {
            index: call.index,
            complete: false,
        });
        ToolsStep::Exit(State::Done)
    }
}

#[derive(Default)]
enum ToolsState {
    /// Between calls inside a tools block.
    #[default]
    Idle,
    /// After `<|open|>call `, waiting for the header `<|sep|>`.
    Header,
    Call(ActiveCall),
}

enum ToolsStep {
    Continue(ToolsState),
    Wait(ToolsState),
    Exit(State),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArgsShape {
    /// No argument payload seen yet (an empty call yields `{}`).
    Undecided,
    /// Raw `<|open|>json ...>` payload streamed verbatim (trimmed).
    Json,
    /// Typed `<|open|>argument ...>` entries rendered as a compact JSON object.
    Object { entries: usize },
}

enum BodyScan {
    Between,
    JsonHeader {
        emit: bool,
    },
    JsonBody {
        emit: bool,
        scan: JsonScan,
        started: bool,
        pending_ws: String,
    },
    ArgHeader,
    ArgString {
        emit: bool,
        end: ArgEndScan,
    },
    ArgRaw {
        emit: bool,
        key: String,
        json_aware: bool,
        scan: JsonScan,
        raw: String,
        /// Used for scalar values; object/array values end where `scan` finds the close tag.
        end: ArgEndScan,
    },
}

struct ActiveCall {
    index: usize,
    shape: ArgsShape,
    keys: Vec<String>,
    scan: BodyScan,
}

impl ActiveCall {
    fn new(index: usize) -> Self {
        Self {
            index,
            shape: ArgsShape::Undecided,
            keys: Vec::new(),
            scan: BodyScan::Between,
        }
    }

    /// Typed arguments are accepted while the call is (or may become) an object payload and the
    /// key is new. Duplicate keys keep their first value so streamed output never needs retraction.
    fn accepts_key(&mut self, key: &str) -> bool {
        if !matches!(self.shape, ArgsShape::Undecided | ArgsShape::Object { .. })
            || self.keys.iter().any(|k| k == key)
        {
            return false;
        }
        self.keys.push(key.to_string());
        true
    }

    fn next_entry_separator(&mut self) -> &'static str {
        match &mut self.shape {
            ArgsShape::Object { entries } => {
                *entries += 1;
                if *entries > 1 { "," } else { "" }
            }
            _ => "",
        }
    }
}

/// Incremental scanner locating `needle` outside JSON string literals at nesting depth 0.
#[derive(Default)]
struct JsonScan {
    in_str: bool,
    escaped: bool,
    depth: usize,
}

impl JsonScan {
    /// Scans `buf` and returns `(bytes_consumed, closed)`. When `closed`, `needle` starts at
    /// `bytes_consumed`; otherwise a trailing partial `needle` is left unconsumed.
    fn advance(&mut self, buf: &str, needle: &str) -> (usize, bool) {
        let mut i = 0usize;
        while i < buf.len() {
            let rest = &buf[i..];
            if !self.in_str && self.depth == 0 {
                if rest.starts_with(needle) {
                    return (i, true);
                }
                if needle.starts_with(rest) {
                    return (i, false);
                }
            }
            let ch = rest.chars().next().unwrap_or('\0');
            if self.in_str {
                if self.escaped {
                    self.escaped = false;
                } else if ch == '\\' {
                    self.escaped = true;
                } else if ch == '"' {
                    self.in_str = false;
                }
            } else {
                match ch {
                    '"' => self.in_str = true,
                    '{' | '[' => self.depth += 1,
                    '}' | ']' => self.depth = self.depth.saturating_sub(1),
                    _ => {}
                }
            }
            i += ch.len_utf8();
        }
        (i, false)
    }
}

/// Appends an argument fragment, merging with an immediately preceding fragment of the same call.
fn push_args(out: &mut Vec<ParseEvent>, index: usize, delta: &str) {
    if delta.is_empty() {
        return;
    }
    if let Some(ParseEvent::ToolCallArgs { index: last, delta: prev }) = out.last_mut()
        && *last == index
    {
        prev.push_str(delta);
        return;
    }
    out.push(ParseEvent::ToolCallArgs {
        index,
        delta: delta.to_string(),
    });
}

fn json_string(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| "\"\"".into())
}

/// JSON-escapes a string fragment without surrounding quotes. JSON escaping is per character,
/// so escaping fragments independently and concatenating equals escaping the whole string.
fn json_string_fragment(s: &str) -> String {
    let quoted = json_string(s);
    quoted[1..quoted.len() - 1].to_string()
}

/// Parses a complete raw model response in one shot.
pub fn parse_full(raw: &str, starts_thinking: bool) -> (String, String, Vec<ParsedToolCall>) {
    let mut parser = ResponseParser::buffered(starts_thinking, &[]);
    let mut events = Vec::new();
    parser.push(raw, &mut events);
    parser.finish(&mut events);
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut calls = ToolCallAccumulator::default();
    for ev in events {
        match ev {
            ParseEvent::Reasoning(s) => reasoning.push_str(&s),
            ParseEvent::Content(s) => content.push_str(&s),
            other => {
                calls.absorb(&other);
            }
        }
    }
    (reasoning, content, calls.into_calls())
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

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn collect_events(evs: Vec<ParseEvent>) -> (String, String, Vec<ParsedToolCall>) {
        let (mut r, mut c) = (String::new(), String::new());
        let mut acc = ToolCallAccumulator::default();
        for ev in evs {
            match ev {
                ParseEvent::Reasoning(s) => r.push_str(&s),
                ParseEvent::Content(s) => c.push_str(&s),
                other => assert!(acc.absorb(&other)),
            }
        }
        (r, c, acc.into_calls())
    }

    /// Feeds `raw` in `step`-byte chunks (rounded up to char boundaries).
    fn feed_chunked(raw: &str, step: usize, starts_thinking: bool) -> Vec<ParseEvent> {
        let mut p = ResponseParser::new(starts_thinking);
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
        evs
    }

    #[test]
    fn disabled_thinking_stream_holds_only_a_possible_marker_suffix() {
        for cut in 1..THINK_TO_RESPONSE.len() {
            let prefix = &THINK_TO_RESPONSE[..cut];
            let mut parser = ResponseParser::new(false);
            let mut events = Vec::new();
            parser.push(&format!("hello{prefix}"), &mut events);
            assert_eq!(events, [ParseEvent::Content("hello".into())]);
            events.clear();
            parser.push("!", &mut events);
            assert_eq!(events, [ParseEvent::Content(format!("{prefix}!"))]);

            events.clear();
            parser.push(prefix, &mut events);
            assert!(events.is_empty());
            parser.finish(&mut events);
            assert_eq!(events, [ParseEvent::Content(prefix.into())]);
        }
    }

    #[test]
    fn buffered_disabled_thinking_holds_captured_prose_until_its_channel_is_known() {
        let raw = include_str!("../tests/fixtures/vision/corners_700x1400_reply.txt");
        let (preamble, answer) = raw.split_once(THINK_TO_RESPONSE).unwrap();
        let mut parser = ResponseParser::buffered(false, &[]);
        let mut events = Vec::new();
        parser.push(preamble, &mut events);
        parser.push(CLOSE_THINK_XTML, &mut events);
        assert!(events.is_empty());
        parser.push(OPEN_RESP_XTML, &mut events);
        parser.push(answer, &mut events);
        parser.finish(&mut events);
        assert_eq!(events, [ParseEvent::Reasoning(preamble.into()), ParseEvent::Content(answer.into())]);
    }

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
            let (r, c, calls) = collect_events(evs);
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
            let (_, _, calls) = collect_events(evs);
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

    const MIXED_TOOLS_RAW: &str = concat!(
        "Need weather<|close|>think<|sep|>",
        "<|open|>response<|sep|>Checking now.<|close|>response<|sep|>",
        "<|open|>tools<|sep|>",
        "<|open|>call tool=\"get_weather\" index=\"1\"<|sep|>",
        "<|open|>argument key=\"city\" type=\"string\"<|sep|>Łódź \"Old\\Town\"\n<|close|>argument<|sep|>",
        "<|open|>argument key=\"days\" type=\"number\"<|sep|> 3 <|close|>argument<|sep|>",
        "<|open|>argument key=\"opts\" type=\"object\"<|sep|>{\"unit\": \"C\", \"s\": \"<|close|>argument<|sep|>\"}<|close|>argument<|sep|>",
        "<|open|>argument key=\"city\" type=\"string\"<|sep|>ignored duplicate<|close|>argument<|sep|>",
        "<|close|>call<|sep|>",
        "<|open|>call tool=\"lookup\" index=\"2\"<|sep|>",
        "<|open|>json type=\"object\"<|sep|>\n  {\"q\": \"a<|close|>json<|sep|>b\",\n   \"n\": [1, 2]}  \n<|close|>json<|sep|>",
        "<|close|>call<|sep|>",
        "<|open|>call tool=\"noop\" index=\"3\"<|sep|><|close|>call<|sep|>",
        "<|close|>tools<|sep|><|close|>message<|sep|><|end_of_msg|>",
    );

    const CALL0_ARGS: &str =
        r#"{"city":"Łódź \"Old\\Town\"\n","days":3,"opts":{"unit": "C", "s": "<|close|>argument<|sep|>"}}"#;
    const CALL1_ARGS: &str = "{\"q\": \"a<|close|>json<|sep|>b\",\n   \"n\": [1, 2]}";

    #[test]
    fn streams_tool_call_arguments_incrementally_and_chunking_invariant() {
        let (r, c, calls) = parse_full(MIXED_TOOLS_RAW, true);
        assert_eq!(r, "Need weather");
        assert_eq!(c, "Checking now.");
        assert_eq!(calls.len(), 3);
        assert_eq!(
            (calls[0].id.as_str(), calls[0].kind.as_str(), calls[0].function.name.as_str()),
            ("call_1", "function", "get_weather")
        );
        assert_eq!(calls[0].function.arguments, CALL0_ARGS);
        let v0: Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(v0["city"], "Łódź \"Old\\Town\"\n", "first duplicate key wins");
        assert_eq!(calls[1].function.name, "lookup");
        assert_eq!(calls[1].function.arguments, CALL1_ARGS, "raw JSON payload is trimmed");
        let v1: Value = serde_json::from_str(&calls[1].function.arguments).unwrap();
        assert_eq!(v1["q"], "a<|close|>json<|sep|>b");
        assert_eq!(calls[2].function.name, "noop");
        assert_eq!(calls[2].function.arguments, "{}");

        for step in 1..=MIXED_TOOLS_RAW.len() {
            let evs = feed_chunked(MIXED_TOOLS_RAW, step, true);
            // Ordering: each Start precedes its arguments, which precede its End.
            let mut phase = [0u8; 3];
            for ev in &evs {
                match ev {
                    ParseEvent::ToolCallStart { index, .. } => {
                        assert_eq!(phase[*index], 0, "step={step}");
                        phase[*index] = 1;
                    }
                    ParseEvent::ToolCallArgs { index, delta } => {
                        assert_eq!(phase[*index], 1, "step={step}");
                        assert!(!delta.is_empty());
                    }
                    ParseEvent::ToolCallEnd { index, complete } => {
                        assert!(*complete, "step={step}");
                        assert_eq!(phase[*index], 1, "step={step}");
                        phase[*index] = 2;
                    }
                    _ => {}
                }
            }
            assert_eq!(phase, [2, 2, 2], "step={step}");
            let (r2, c2, calls2) = collect_events(evs.clone());
            assert_eq!((r2.as_str(), c2.as_str()), (r.as_str(), c.as_str()), "step={step}");
            assert_eq!(calls2, calls, "step={step}");

            if step == 1 {
                let deltas = |want: usize| {
                    evs.iter()
                        .filter(|e| {
                            matches!(e, ParseEvent::ToolCallArgs { index, .. } if *index == want)
                        })
                        .count()
                };
                assert!(deltas(0) > 10, "string argument must stream per chunk: {}", deltas(0));
                assert!(deltas(1) > 10, "raw JSON payload must stream per chunk: {}", deltas(1));
            }
        }
    }

    #[test]
    fn streamed_arguments_are_always_a_prefix_of_final_arguments() {
        let (_, _, full) = parse_full(MIXED_TOOLS_RAW, true);
        let mut cut = 0;
        while cut <= MIXED_TOOLS_RAW.len() {
            let mut p = ResponseParser::new(true);
            let mut evs = Vec::new();
            p.push(&MIXED_TOOLS_RAW[..cut], &mut evs);
            p.finish(&mut evs);
            let truncated = evs
                .iter()
                .any(|e| matches!(e, ParseEvent::ToolCallEnd { complete: false, .. }));
            let (_, _, calls) = collect_events(evs);
            for (i, call) in calls.iter().enumerate() {
                assert_eq!(call.id, full[i].id, "cut={cut}");
                assert_eq!(call.function.name, full[i].function.name, "cut={cut}");
                assert!(
                    full[i].function.arguments.starts_with(&call.function.arguments),
                    "cut={cut}: {:?} is not a prefix of {:?}",
                    call.function.arguments,
                    full[i].function.arguments
                );
                if !truncated {
                    assert_eq!(call.function.arguments, full[i].function.arguments, "cut={cut}");
                }
            }
            cut += MIXED_TOOLS_RAW[cut..].chars().next().map_or(1, char::len_utf8);
        }
    }

    #[test]
    fn tool_call_start_is_emitted_before_arguments_arrive() {
        let mut p = ResponseParser::new(false);
        let mut evs = Vec::new();
        p.push("<|open|>tools<|sep|><|open|>call tool=\"f&quot;x\" index=\"1\"<|sep|>", &mut evs);
        assert_eq!(
            evs,
            vec![ParseEvent::ToolCallStart {
                index: 0,
                id: "call_1".into(),
                name: "f\"x".into()
            }]
        );
        evs.clear();
        p.push("<|open|>argument key=\"a\" type=\"string\"<|sep|>he", &mut evs);
        assert_eq!(
            evs,
            vec![ParseEvent::ToolCallArgs {
                index: 0,
                delta: "{\"a\":\"he".into()
            }]
        );
        evs.clear();
        // A partial close tag is held back, then released once it proves to be plain text.
        p.push("llo<|close|>arg", &mut evs);
        assert_eq!(
            evs,
            vec![ParseEvent::ToolCallArgs {
                index: 0,
                delta: "llo".into()
            }]
        );
        evs.clear();
        p.push("ument<|sep|><|close|>call<|sep|><|close|>tools<|sep|>", &mut evs);
        assert_eq!(
            evs,
            vec![
                ParseEvent::ToolCallArgs {
                    index: 0,
                    delta: "\"}".into()
                },
                ParseEvent::ToolCallEnd {
                    index: 0,
                    complete: true
                },
            ]
        );
    }

    #[test]
    fn truncated_tool_call_reports_incomplete_prefix() {
        let raw = "<|open|>tools<|sep|><|open|>call tool=\"f\" index=\"1\"<|sep|><|open|>json type=\"object\"<|sep|>{\"a\": [1, 2<|clo";
        let evs = feed_chunked(raw, 3, false);
        assert!(evs.contains(&ParseEvent::ToolCallEnd {
            index: 0,
            complete: false
        }));
        let mut acc = ToolCallAccumulator::default();
        for ev in &evs {
            acc.absorb(ev);
        }
        assert!(acc.has_incomplete());
        let calls = acc.into_calls();
        assert_eq!(calls[0].function.arguments, "{\"a\": [1, 2<|clo");

        // Header cut before `<|sep|>`: no call is reported, but the output is flagged truncated.
        let (_, _, none) = parse_full("<|open|>tools<|sep|><|open|>call tool=\"f\" ind", false);
        assert!(none.is_empty());
        let mut acc = ToolCallAccumulator::default();
        for ev in feed_chunked("<|open|>tools<|sep|><|open|>call tool=\"f\" ind", 4, false) {
            acc.absorb(&ev);
        }
        assert!(acc.is_empty() && acc.has_incomplete());
    }

    fn accumulate(evs: &[ParseEvent]) -> ToolCallAccumulator {
        let mut acc = ToolCallAccumulator::default();
        for ev in evs {
            acc.absorb(ev);
        }
        acc
    }

    #[test]
    fn second_call_truncated_inside_header_marks_tool_calls_incomplete() {
        let first = concat!(
            "<|open|>tools<|sep|>",
            "<|open|>call tool=\"a\" index=\"1\"<|sep|>",
            "<|open|>argument key=\"x\" type=\"number\"<|sep|>1<|close|>argument<|sep|>",
            "<|close|>call<|sep|>",
        );
        let header = "<|open|>call tool=\"b\" index=\"2\"<|sep|>";
        // Every cut strictly inside the second call's open tag or header (before `<|sep|>`
        // completes) leaves call 1 intact but must flag the response as truncated.
        let header_end = header.len() - SEP.len() + 1;
        for cut in 1..header_end {
            let raw = format!("{first}{}", &header[..cut]);
            for step in [1, 5, raw.len()] {
                let evs = feed_chunked(&raw, step, false);
                let acc = accumulate(&evs);
                assert!(acc.has_incomplete(), "cut={cut} step={step}: {evs:?}");
                let calls = acc.into_calls();
                assert_eq!(calls.len(), 1, "cut={cut}: header must not be reported");
                assert_eq!(calls[0].function.arguments, "{\"x\":1}");
            }
        }
        // Once the header is complete the second call is reported (and still incomplete).
        let evs = feed_chunked(&format!("{first}{header}"), 3, false);
        let acc = accumulate(&evs);
        assert!(acc.has_incomplete());
        assert_eq!(acc.into_calls().len(), 2);
        // A cleanly closed tools block is complete.
        let evs = feed_chunked(&format!("{first}<|close|>tools<|sep|>"), 3, false);
        assert!(!accumulate(&evs).has_incomplete());
    }

    #[test]
    fn unclosed_call_inside_outer_tools_close_is_incomplete() {
        for (raw, args) in [
            (
                concat!(
                    "<|open|>tools<|sep|><|open|>call tool=\"f\" index=\"1\"<|sep|>",
                    "<|open|>argument key=\"a\" type=\"number\"<|sep|>1<|close|>argument<|sep|>",
                    "<|close|>tools<|sep|>after",
                ),
                "{\"a\":1",
            ),
            (
                "<|open|>tools<|sep|><|open|>call tool=\"f\" index=\"1\"<|sep|><|close|>tools<|sep|>",
                "",
            ),
            (
                "<|open|>tools<|sep|><|open|>call tool=\"f\" index=\"1\"<|sep|><|end_of_msg|>",
                "",
            ),
        ] {
            for step in [1, 7, raw.len()] {
                let evs = feed_chunked(raw, step, false);
                assert!(
                    evs.contains(&ParseEvent::ToolCallEnd {
                        index: 0,
                        complete: false
                    }),
                    "{raw:?}: {evs:?}"
                );
                let acc = accumulate(&evs);
                assert!(acc.has_incomplete(), "{raw:?}");
                let calls = acc.into_calls();
                // No synthesized `{}` / `}`: arguments stay a truncated prefix.
                assert_eq!(calls[0].function.arguments, args, "{raw:?}");
            }
        }
        // Text after the outer close is still parsed as content.
        let (_, content, _) = parse_full(
            "<|open|>tools<|sep|><|open|>call tool=\"f\" index=\"1\"<|sep|><|close|>tools<|sep|>after",
            false,
        );
        assert_eq!(content, "after");
    }

    #[test]
    fn unclosed_call_followed_by_new_call_is_incomplete_and_not_merged() {
        let raw = concat!(
            "<|open|>tools<|sep|>",
            "<|open|>call tool=\"a\" index=\"1\"<|sep|>",
            "<|open|>argument key=\"x\" type=\"number\"<|sep|>1<|close|>argument<|sep|>",
            // Call A is never closed; call B opens and closes normally.
            "<|open|>call tool=\"b\" index=\"2\"<|sep|>",
            "<|open|>argument key=\"y\" type=\"string\"<|sep|>hi<|close|>argument<|sep|>",
            "<|close|>call<|sep|>",
            "<|close|>tools<|sep|>",
        );
        for step in 1..=raw.len() {
            let evs = feed_chunked(raw, step, false);
            assert!(
                evs.contains(&ParseEvent::ToolCallEnd {
                    index: 0,
                    complete: false
                }),
                "step={step}: {evs:?}"
            );
            assert!(
                evs.contains(&ParseEvent::ToolCallEnd {
                    index: 1,
                    complete: true
                }),
                "step={step}: {evs:?}"
            );
            let acc = accumulate(&evs);
            assert!(acc.has_incomplete(), "step={step}");
            let calls = acc.into_calls();
            assert_eq!(calls.len(), 2, "step={step}");
            // A keeps only its own truncated arguments; B's header/arguments are not merged in.
            assert_eq!(calls[0].id, "call_1");
            assert_eq!(calls[0].function.name, "a");
            assert_eq!(calls[0].function.arguments, "{\"x\":1");
            assert_eq!(calls[1].id, "call_2");
            assert_eq!(calls[1].function.name, "b");
            assert_eq!(calls[1].function.arguments, "{\"y\":\"hi\"}");
        }
    }

    /// Parses `raw` at every chunk size and checks the result against `expect`:
    /// `(name, arguments, complete)` per call, plus the visible content.
    fn assert_calls_at_every_chunk_size(raw: &str, expect: &[(&str, &str, bool)], content: &str) {
        for step in 1..=raw.len() {
            let evs = feed_chunked(raw, step, false);
            let ends: Vec<(usize, bool)> = evs
                .iter()
                .filter_map(|e| match e {
                    ParseEvent::ToolCallEnd { index, complete } => Some((*index, *complete)),
                    _ => None,
                })
                .collect();
            let want_ends: Vec<(usize, bool)> =
                expect.iter().enumerate().map(|(i, e)| (i, e.2)).collect();
            assert_eq!(ends, want_ends, "step={step}: {evs:?}");
            let (_, c, calls) = collect_events(evs);
            assert_eq!(c, content, "step={step}");
            let got: Vec<(&str, &str)> = calls
                .iter()
                .map(|c| (c.function.name.as_str(), c.function.arguments.as_str()))
                .collect();
            let want: Vec<(&str, &str)> = expect.iter().map(|e| (e.0, e.1)).collect();
            assert_eq!(got, want, "step={step}");
        }
    }

    #[test]
    fn unclosed_string_argument_does_not_swallow_the_next_call() {
        let raw = concat!(
            "<|open|>tools<|sep|>",
            "<|open|>call tool=\"a\" index=\"1\"<|sep|>",
            "<|open|>argument key=\"x\" type=\"string\"<|sep|>hello <|close|>arg",
            // Call A's string argument is never closed; call B is well formed.
            "<|open|>call tool=\"b\" index=\"2\"<|sep|>",
            "<|open|>argument key=\"y\" type=\"string\"<|sep|>hi<|close|>argument<|sep|>",
            "<|close|>call<|sep|>",
            "<|close|>tools<|sep|><|open|>response<|sep|>done<|end_of_msg|>",
        );
        assert_calls_at_every_chunk_size(
            raw,
            &[
                ("a", "{\"x\":\"hello <|close|>arg", false),
                ("b", "{\"y\":\"hi\"}", true),
            ],
            "done",
        );
        let (_, _, calls) = parse_full(raw, false);
        assert_eq!(calls[1].id, "call_2");

        // The next call's open tag split across two deltas is never streamed into call A.
        let mut p = ResponseParser::new(false);
        let mut evs = Vec::new();
        p.push(
            "<|open|>tools<|sep|><|open|>call tool=\"a\" index=\"1\"<|sep|><|open|>argument key=\"x\" type=\"string\"<|sep|>v<|open|>ca",
            &mut evs,
        );
        p.push("ll tool=\"b\" index=\"2\"<|sep|>", &mut evs);
        let args: String = evs
            .iter()
            .filter_map(|e| match e {
                ParseEvent::ToolCallArgs { index: 0, delta } => Some(delta.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(args, "{\"x\":\"v");
        assert!(evs.contains(&ParseEvent::ToolCallStart {
            index: 1,
            id: "call_2".into(),
            name: "b".into()
        }));
    }

    #[test]
    fn unclosed_argument_ends_its_call_at_call_tools_or_message_close() {
        let head = concat!(
            "<|open|>tools<|sep|>",
            "<|open|>call tool=\"a\" index=\"1\"<|sep|>",
        );
        let string_arg = "<|open|>argument key=\"x\" type=\"string\"<|sep|>abc";
        let number_arg = "<|open|>argument key=\"n\" type=\"number\"<|sep|>12";
        let next = concat!(
            "<|open|>call tool=\"b\" index=\"2\"<|sep|><|close|>call<|sep|>",
            "<|close|>tools<|sep|>",
        );
        // Closed call with an open argument: incomplete; the next call is still parsed.
        assert_calls_at_every_chunk_size(
            &format!("{head}{string_arg}<|close|>call<|sep|>{next}"),
            &[("a", "{\"x\":\"abc", false), ("b", "{}", true)],
            "",
        );
        // An unclosed scalar argument is never emitted and does not swallow the next call.
        assert_calls_at_every_chunk_size(
            &format!("{head}{number_arg}{next}"),
            &[("a", "{", false), ("b", "{}", true)],
            "",
        );
        // The tools block or the message ends while the argument is open.
        assert_calls_at_every_chunk_size(
            &format!("{head}{string_arg}<|close|>tools<|sep|>after"),
            &[("a", "{\"x\":\"abc", false)],
            "after",
        );
        assert_calls_at_every_chunk_size(
            &format!("{head}{string_arg}<|end_of_msg|>ignored"),
            &[("a", "{\"x\":\"abc", false)],
            "",
        );
    }

    #[test]
    fn markup_literals_inside_a_closed_string_argument_are_text() {
        // A file's content mentions call and tools close tags; the argument is closed later.
        let content = "line1\n<|close|>call<|sep|>\nline2 <|close|>tools<|sep|> <|open|>call x end";
        let raw = format!(
            "<|open|>tools<|sep|><|open|>call tool=\"write_file\" index=\"1\"<|sep|>\
             <|open|>argument key=\"path\" type=\"string\"<|sep|>a.rs<|close|>argument<|sep|>\
             <|open|>argument key=\"content\" type=\"string\"<|sep|>{content}<|close|>argument<|sep|>\
             <|close|>call<|sep|><|close|>tools<|sep|>"
        );
        let args = format!("{{\"path\":\"a.rs\",\"content\":{}}}", json_string(content));
        assert_calls_at_every_chunk_size(&raw, &[("write_file", &args, true)], "");
    }

    #[test]
    fn an_unclosed_argument_ends_where_a_complete_call_header_follows() {
        let raw = concat!(
            "<|open|>tools<|sep|><|open|>call tool=\"a\" index=\"1\"<|sep|>",
            "<|open|>argument key=\"x\" type=\"string\"<|sep|>abc <|close|>call<|sep|> def",
            "<|open|>call tool=\"b\" index=\"2\"<|sep|>",
            "<|open|>argument key=\"y\" type=\"string\"<|sep|>hi<|close|>argument<|sep|>",
            "<|close|>call<|sep|><|close|>tools<|sep|>",
        );
        assert_calls_at_every_chunk_size(
            raw,
            &[
                ("a", "{\"x\":\"abc <|close|>call<|sep|> def", false),
                ("b", "{\"y\":\"hi\"}", true),
            ],
            "",
        );
    }

    #[test]
    fn object_arguments_keep_their_text_whatever_their_keys() {
        let raw = concat!(
            "<|open|>tools<|sep|><|open|>call tool=\"f\" index=\"1\"<|sep|>",
            "<|open|>argument key=\"o\" type=\"object\"<|sep|>{\"$serde_json::private::RawValue\": 1}<|close|>argument<|sep|>",
            "<|open|>argument key=\"n\" type=\"number\"<|sep|>1e999<|close|>argument<|sep|>",
            "<|close|>call<|sep|><|close|>tools<|sep|>",
        );
        let (_, _, calls) = parse_full(raw, false);
        // A number out of range is not valid JSON for clients: it is passed on as a string.
        assert_eq!(
            calls[0].function.arguments,
            r#"{"o":{"$serde_json::private::RawValue": 1},"n":"1e999"}"#
        );
        let v: Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert!(v["o"].is_object());
    }
}
