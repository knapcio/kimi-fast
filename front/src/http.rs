use crate::chat::encoding::PromptError;
use crate::chat::{ChatMessage, RenderOptions, render_kimi_k3};
#[cfg(feature = "KIMI_VISION")]
use crate::{
    ffi::{VISION_PROJECTION_REJECTED, VISION_TRANSFER_REJECTED, VISION_WORKSPACE_REJECTED},
    vision::PrepareError,
};
use crate::ffi::{
    BatchEvent, BatchGenParams, CAPACITY_REJECTED, FastEngine, HOST_OOM_REJECTED, KV_CAP_REJECTED, SpecStats,
    TokenLogprob,
};
use crate::metrics::Metrics;
use crate::parser::{
    ByteSpan, ByteSpanQueue, ParseEvent, ResponseParser, SpannedParseEvent, ToolCallAccumulator, span_ids,
};
use crate::tokenizer::{KimiTokenizer, StreamDecoder};
use bytes::Bytes;
use futures_util::Stream;
use http::{Method, Request, Response, StatusCode, header};
use http_body_util::{BodyExt, Full, LengthLimitError, Limited, StreamBody, combinators::BoxBody};
use hyper::body::{Frame, Incoming};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper_util::rt::{TokioIo, TokioTimer};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::convert::Infallible;
use std::fmt;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::task::{Context, Poll};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::net::TcpStream;
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc, watch};

pub type RespBody = BoxBody<Bytes, Infallible>;

/// Maximum HTTP request body size accepted by the server (32 MiB).
pub const MAX_REQUEST_BODY_BYTES: usize = 32 * 1024 * 1024;
/// Bytes per token of the context limit a prompt may take before it is tokenized. Real text
/// averages about 5 bytes per token; a longer prompt is turned away without tokenizing it.
pub const MAX_PROMPT_BYTES_PER_TOKEN: usize = 32;

/// Largest prompt text, in bytes, worth tokenizing for a context of `max_ctx` tokens.
fn max_prompt_bytes(max_ctx: usize) -> usize {
    max_ctx.saturating_mul(MAX_PROMPT_BYTES_PER_TOKEN)
}
/// Time allowed to receive a complete request head. It also bounds how long an idle
/// keep-alive connection waits for its next request.
pub const HEADER_READ_TIMEOUT: Duration = Duration::from_secs(30);
/// Time allowed to receive a complete request body (a 32 MiB body needs about 0.6 MB/s).
pub const REQUEST_BODY_TIMEOUT: Duration = Duration::from_secs(60);
/// Time a pending response write may wait without the client accepting a single byte.
pub const WRITE_PROGRESS_TIMEOUT: Duration = Duration::from_secs(60);
/// Limits on the `stop` parameter; the stop matcher scans every stop string per decoded token.
pub const MAX_STOP_SEQUENCES: usize = 16;
pub const MAX_STOP_SEQUENCE_BYTES: usize = 1024;
const SSE_CHANNEL_CAPACITY: usize = 64;
const SSE_STALL_TIMEOUT: Duration = Duration::from_secs(5);

/// `GET /health_generate?timeout_ms=N` bounds: default, and the clamp range applied to `N`.
pub const HEALTH_GENERATE_DEFAULT_TIMEOUT_MS: u64 = 10_000;
pub const HEALTH_GENERATE_MIN_TIMEOUT_MS: u64 = 100;
pub const HEALTH_GENERATE_MAX_TIMEOUT_MS: u64 = 120_000;
/// End-to-end probes allowed in flight at once. A probe holds its slot until the engine has
/// actually dropped it (not merely until its HTTP deadline); excess probes get `503` at once.
pub const HEALTH_GENERATE_MAX_CONCURRENT: usize = 4;
const HEALTH_GENERATE_PROMPT: &str = "ping";

pub struct AppState {
    pub model_id: String,
    pub max_model_len: u32,
    pub created: u64,
    pub engine: FastEngine,
    pub tokenizer: KimiTokenizer,
    pub metrics: Metrics,
    max_in_flight: usize,
    in_flight_permits: Arc<Semaphore>,
    infer_permits: Arc<Semaphore>,
    health_probe_permits: Arc<Semaphore>,
    next_req_id: AtomicU64,
}

fn resolve_effective_max_model_len(configured_max_model_len: u32, engine_max_context: u32) -> u32 {
    match (configured_max_model_len, engine_max_context) {
        (0, eng) => eng,
        (cfg, 0) => cfg,
        (cfg, eng) => cfg.min(eng),
    }
}

impl AppState {
    pub fn new(
        model_id: String,
        max_model_len: u32,
        kv_cache_tokens: u32,
        engine: FastEngine,
        tokenizer: KimiTokenizer,
    ) -> Self {
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let effective_max_model_len =
            resolve_effective_max_model_len(max_model_len, engine.caps.max_context_tokens);
        let effective_kv_pool = if engine.caps.kv_pool_tokens > 0 {
            engine.caps.kv_pool_tokens
        } else {
            u64::from(kv_cache_tokens)
        };
        let max_c = engine.caps.max_concurrency.max(1);
        let max_in_flight = (max_c as usize).saturating_mul(4).max(64);
        let permits = if engine.supports_batching() {
            (max_c as usize).saturating_mul(4).max(16)
        } else {
            1
        };
        let prefix_counters = engine.prefix_counters();
        let graph_counters = engine.graph_counters();
        Self {
            model_id,
            max_model_len: effective_max_model_len,
            created,
            engine,
            tokenizer,
            metrics: Metrics::with_engine_counters(
                effective_kv_pool,
                u64::from(max_c),
                prefix_counters,
                graph_counters,
            ),
            max_in_flight,
            in_flight_permits: Arc::new(Semaphore::new(max_in_flight)),
            infer_permits: Arc::new(Semaphore::new(permits)),
            health_probe_permits: Arc::new(Semaphore::new(HEALTH_GENERATE_MAX_CONCURRENT)),
            next_req_id: AtomicU64::new(1),
        }
    }

    pub fn max_in_flight(&self) -> usize {
        self.max_in_flight
    }

    /// Regular requests holding an in-flight slot (reading the body, queued or generating).
    pub fn requests_in_flight(&self) -> usize {
        self.max_in_flight - self.in_flight_permits.available_permits()
    }

    /// `/health_generate` probes still owned by the server or engine, including probes whose
    /// HTTP request already timed out but whose generation has not been drained yet.
    pub fn health_probes_in_flight(&self) -> usize {
        HEALTH_GENERATE_MAX_CONCURRENT - self.health_probe_permits.available_permits()
    }

    /// Whether `model` names the served model: its `/v1/models` id.
    fn serves_model(&self, model: &str) -> bool {
        model == self.model_id
    }

    fn next_id(&self, prefix: &str) -> String {
        let n = self.next_req_id.fetch_add(1, Ordering::Relaxed);
        format!("{prefix}-{n}")
    }
}

struct RequestGuard {
    state: Arc<AppState>,
}

impl RequestGuard {
    fn start(state: Arc<AppState>) -> Self {
        state.metrics.start_request();
        Self { state }
    }
}

impl Drop for RequestGuard {
    fn drop(&mut self) {
        self.state.metrics.end_request();
    }
}

/// One `REQ` line on stderr per generation request whose body was parsed, written when the
/// last handle to it drops; it carries no prompt text.
///
/// `finish` is the response's finish reason, `rejected` (turned away before admission, with the
/// HTTP status), `error` (failed after admission) or `aborted` (the client went away).
/// `render_tokenize_ms` is the time spent rendering the chat template and tokenizing the prompt
/// (text completions: tokenizing). `fresh` is prompt minus cached tokens; `expected_fresh` is
/// the token count of the messages after the last assistant message, generation prompt
/// included, counted after the request ends; `fresh` far above it means the previous answer was
/// not served from the prefix cache. Unknown values are `na`.
struct ReqLog {
    id: String,
    started: Instant,
    state: std::sync::Mutex<ReqLogState>,
}

struct ReqLogState {
    prompt: usize,
    render: Option<Duration>,
    /// Text counted for `expected_fresh`, with the state that owns the tokenizer.
    new_turn: Option<(String, Arc<AppState>)>,
    cached: usize,
    active: Option<usize>,
    first_token: Option<Instant>,
    completion: usize,
    finish: &'static str,
    status: u16,
}

/// Longest new-turn text counted for `expected_fresh`; longer ones are logged as `na`.
const EXPECTED_FRESH_MAX_BYTES: usize = 64 << 10;

/// Whether a new-turn text is counted for `expected_fresh`: counting must stay cheap.
fn countable_new_turn(text: &str) -> bool {
    !text.is_empty() && text.len() <= EXPECTED_FRESH_MAX_BYTES
}

/// The values of one `REQ` line.
struct ReqLine {
    id: String,
    prompt: usize,
    cached: usize,
    completion: usize,
    render_ms: Option<f64>,
    ttft_ms: Option<f64>,
    total_ms: f64,
    finish: &'static str,
    status: u16,
    active: Option<usize>,
}

impl ReqLine {
    fn format(&self, expected_fresh: Option<usize>) -> String {
        fn opt<T: fmt::Display>(v: Option<T>) -> String {
            v.map_or_else(|| "na".to_string(), |v| v.to_string())
        }
        format!(
            "REQ id={} prompt={} cached={} fresh={} expected_fresh={} completion={} render_tokenize_ms={} ttft_ms={} total_ms={:.1} finish={} status={} active={}",
            self.id,
            self.prompt,
            self.cached,
            self.prompt.saturating_sub(self.cached),
            opt(expected_fresh),
            self.completion,
            opt(self.render_ms.map(|v| format!("{v:.1}"))),
            opt(self.ttft_ms.map(|v| format!("{v:.1}"))),
            self.total_ms,
            self.finish,
            self.status,
            opt(self.active),
        )
    }
}

impl ReqLog {
    fn new(id: &str, started: Instant) -> Arc<Self> {
        Arc::new(Self {
            id: id.to_string(),
            started,
            state: std::sync::Mutex::new(ReqLogState {
                prompt: 0,
                render: None,
                new_turn: None,
                cached: 0,
                active: None,
                first_token: None,
                completion: 0,
                finish: "aborted",
                status: 200,
            }),
        })
    }

    fn with_state(&self, f: impl FnOnce(&mut ReqLogState)) {
        if let Ok(mut st) = self.state.lock() {
            f(&mut st);
        }
    }

    /// The prompt is ready: its token count, the time it took, and the new-turn text (counted
    /// only when the request ends, and only if it is non-empty and at most
    /// `EXPECTED_FRESH_MAX_BYTES`).
    fn prompt(&self, prompt: usize, render: Duration, new_turn: Option<(&str, &Arc<AppState>)>) {
        let new_turn = new_turn
            .filter(|(text, _)| countable_new_turn(text))
            .map(|(text, state)| (text.to_string(), state.clone()));
        self.with_state(|st| {
            st.prompt = prompt;
            st.render = Some(render);
            st.new_turn = new_turn;
        });
    }

    /// Generation started on the single-stream path, where a request runs alone.
    fn single_stream_admitted(&self) {
        self.with_state(|st| st.active = Some(1));
    }

    fn cached(&self, tokens: usize) {
        self.with_state(|st| st.cached = st.cached.max(tokens));
    }

    /// Records what a scheduler event tells about the request.
    fn observe(&self, ev: &BatchEvent) {
        match ev {
            BatchEvent::Admitted {
                prefix_hit_tokens,
                active,
            } => self.with_state(|st| {
                st.cached = *prefix_hit_tokens as usize;
                st.active = Some(*active);
            }),
            BatchEvent::Tokens { tokens, .. } if !tokens.is_empty() => self.token(tokens.len()),
            _ => {}
        }
    }

    /// `n` generated tokens arrived.
    fn token(&self, n: usize) {
        self.with_state(|st| {
            st.first_token.get_or_insert_with(Instant::now);
            st.completion += n;
        });
    }

    /// The response is complete: its completion token count and finish reason.
    fn finish(&self, completion: usize, finish: &'static str) {
        self.with_state(|st| {
            st.completion = completion;
            st.finish = finish;
        });
    }

    /// The request failed with `status` (200 once a stream has started): `rejected` if it was
    /// never admitted, else `error`. Tokens counted so far are kept.
    fn fail(&self, status: StatusCode) {
        self.with_state(|st| {
            st.finish = if st.active.is_some() { "error" } else { "rejected" };
            st.status = status.as_u16();
        });
    }

    fn snapshot(&self) -> Option<(ReqLine, Option<(String, Arc<AppState>)>)> {
        let mut st = self.state.lock().ok()?;
        let ms = |d: Duration| d.as_secs_f64() * 1000.0;
        let line = ReqLine {
            id: self.id.clone(),
            prompt: st.prompt,
            cached: st.cached,
            completion: st.completion,
            render_ms: st.render.map(ms),
            ttft_ms: st.first_token.map(|t| ms(t - self.started)),
            total_ms: ms(self.started.elapsed()),
            finish: st.finish,
            status: st.status,
            active: st.active,
        };
        Some((line, st.new_turn.take()))
    }

    #[cfg(test)]
    fn line(&self, expected_fresh: Option<usize>) -> String {
        self.snapshot().map(|(l, _)| l.format(expected_fresh)).unwrap_or_default()
    }
}

impl Drop for ReqLog {
    fn drop(&mut self) {
        let Some((line, new_turn)) = self.snapshot() else {
            return;
        };
        let Some((text, state)) = new_turn else {
            eprintln!("{}", line.format(None));
            return;
        };
        // The request is over; count the new turn off the async workers.
        let write = move || {
            let n = state.tokenizer.encode(&text).ok().map(|ids| ids.len());
            eprintln!("{}", line.format(n));
        };
        match tokio::runtime::Handle::try_current() {
            Ok(rt) => drop(rt.spawn_blocking(write)),
            Err(_) => write(),
        }
    }
}

/// Logs a request turned away before admission and returns its error response.
fn rejected(log: &ReqLog, resp: Response<RespBody>) -> Response<RespBody> {
    log.fail(resp.status());
    resp
}

struct CancelGuard {
    flag: Arc<AtomicBool>,
    state: Arc<AppState>,
}

impl CancelGuard {
    fn new(flag: Arc<AtomicBool>, state: Arc<AppState>) -> Self {
        Self { flag, state }
    }
}

impl Drop for CancelGuard {
    fn drop(&mut self) {
        self.flag.store(true, Ordering::Release);
        self.state.engine.notify_cancel();
    }
}

struct ChannelStream {
    rx: mpsc::Receiver<Bytes>,
}

impl Stream for ChannelStream {
    type Item = Result<Frame<Bytes>, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        match self.rx.poll_recv(cx) {
            Poll::Ready(Some(b)) => Poll::Ready(Some(Ok(Frame::data(b)))),
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    }
}

fn sse_response(rx: mpsc::Receiver<Bytes>) -> Response<RespBody> {
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(StreamBody::new(ChannelStream { rx }).boxed())
        .unwrap()
}

#[derive(Deserialize)]
#[serde(untagged)]
enum StopSpec {
    One(String),
    Many(Vec<String>),
}

impl StopSpec {
    fn into_vec(self) -> Result<Vec<String>, String> {
        let stops = match self {
            Self::One(s) => vec![s],
            Self::Many(v) => v,
        };
        if stops.len() > MAX_STOP_SEQUENCES {
            return Err(format!(
                "too many stop sequences ({}); at most {MAX_STOP_SEQUENCES} are allowed",
                stops.len()
            ));
        }
        if let Some(s) = stops.iter().find(|s| s.len() > MAX_STOP_SEQUENCE_BYTES) {
            return Err(format!(
                "stop sequence of {} bytes exceeds the {MAX_STOP_SEQUENCE_BYTES}-byte limit",
                s.len()
            ));
        }
        Ok(stops.into_iter().filter(|s| !s.is_empty()).collect())
    }
}

/// Validates the request fields shared by both completion endpoints; returns the stop strings.
/// A `model` other than the served one is `404`, like `GET /v1/models/{id}`; an omitted `model`
/// selects the served one. Invalid parameters are `400`.
fn validate_common(
    sampling: &SamplingParams,
    max_tokens: Option<usize>,
    stop: Option<StopSpec>,
    model: Option<&str>,
    state: &AppState,
) -> Result<Vec<String>, Response<RespBody>> {
    if let Some(m) = model
        && !state.serves_model(m)
    {
        return Err(err_resp(
            StatusCode::NOT_FOUND,
            format!("model not found: {m}; this server serves {}", state.model_id),
        ));
    }
    let bad = |e: String| err_resp(StatusCode::BAD_REQUEST, e);
    sampling.validate(state.engine.caps.supports_t_gt_0).map_err(bad)?;
    if max_tokens == Some(0) {
        return Err(bad("max_tokens must be >= 1".into()));
    }
    Ok(stop.map(StopSpec::into_vec).transpose().map_err(bad)?.unwrap_or_default())
}

/// Parses and validates a `/v1/completions` body; returns the request and its stop strings.
fn parse_completion_req(
    body: &[u8],
    state: &AppState,
) -> Result<(CompletionReq, Vec<String>), Response<RespBody>> {
    let mut req: CompletionReq = serde_json::from_slice(body)
        .map_err(|e| err_resp(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}")))?;
    // Any value but null/false asks for logprobs (`0` still asks for the sampled token's).
    if !matches!(req.logprobs, None | Some(Value::Null | Value::Bool(false))) {
        return Err(err_resp(
            StatusCode::BAD_REQUEST,
            "logprobs is not supported on /v1/completions; use /v1/chat/completions with logprobs=true",
        ));
    }
    let stop = req.stop.take();
    let stops = validate_common(&req.sampling, req.max_tokens, stop, req.model.as_deref(), state)?;
    Ok((req, stops))
}

#[derive(Deserialize, Default)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

#[derive(Deserialize, Default)]
struct ChatTemplateKwargs {
    #[serde(default, alias = "thinking")]
    enable_thinking: Option<bool>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    thinking_effort: Option<String>,
}

#[derive(Deserialize, Default)]
struct SamplingParams {
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_p: Option<f64>,
    #[serde(default)]
    top_k: Option<i64>,
    #[serde(default)]
    seed: Option<i64>,
    #[serde(default)]
    presence_penalty: Option<f64>,
    #[serde(default)]
    frequency_penalty: Option<f64>,
    #[serde(default)]
    n: Option<usize>,
}

impl SamplingParams {
    fn validate(&self, supports_t_gt_0: bool) -> Result<(), String> {
        let greedy_top_k = matches!(self.top_k, Some(1));
        let greedy_temp = matches!(self.temperature, Some(t) if t == 0.0);
        let greedy_explicit = greedy_temp || greedy_top_k;
        if let Some(t) = self.temperature {
            let t32 = t as f32;
            if !t.is_finite()
                || !t32.is_finite()
                || t < 0.0
                || t > 2.0
                || t32 < 0.0
                || t32 > 2.0
                || (t > 0.0 && t32 == 0.0)
            {
                return Err(format!(
                    "invalid temperature={t}; must be a finite f32 in [0.0, 2.0]"
                ));
            }
            if t32 != 0.0 && !greedy_top_k && !supports_t_gt_0 {
                return Err(format!(
                    "unsupported temperature={t}; stochastic sampling is not available in this serving mode (single-stream serving and engines without T>0 support decode greedily; pass temperature=0 or omit it)"
                ));
            }
        }
        if let Some(p) = self.top_p {
            let p32 = p as f32;
            if !p.is_finite() || !p32.is_finite() || p <= 0.0 || p > 1.0 || p32 <= 0.0 || p32 > 1.0
            {
                return Err(format!("invalid top_p={p}; must be a finite f32 in (0, 1]"));
            }
            if p32 != 1.0 && !greedy_explicit {
                return Err(format!(
                    "unsupported top_p={p}; full-vocab FP64 Gumbel-Max requires top_p=1.0 (or temperature=0)"
                ));
            }
        }
        if let Some(k) = self.top_k {
            if k < 0 {
                return Err(format!("invalid top_k={k}; must be >= 0"));
            }
            if k > 1 && !greedy_temp {
                return Err(format!(
                    "unsupported top_k={k}; top-k sampling is not enabled yet (pass top_k=0/1 or temperature=0)"
                ));
            }
        }
        if let Some(p) = self.presence_penalty
            && (!p.is_finite() || p != 0.0)
        {
            return Err(format!(
                "unsupported presence_penalty={p}; non-zero penalties are not enabled yet"
            ));
        }
        if let Some(p) = self.frequency_penalty
            && (!p.is_finite() || p != 0.0)
        {
            return Err(format!(
                "unsupported frequency_penalty={p}; non-zero penalties are not enabled yet"
            ));
        }
        if let Some(n) = self.n
            && n != 1
        {
            return Err(format!("unsupported n={n}; only n=1 is supported"));
        }
        Ok(())
    }

    /// Resolves `(seed, temperature, top_p)` once per request. A sampled request without an
    /// explicit `seed` gets a fresh seed; greedy requests keep seed 0.
    fn resolved(&self) -> (u64, f32, f32) {
        let explicit = self.seed.map(|s| s as u64);
        if matches!(self.top_k, Some(1)) {
            return (explicit.unwrap_or(0), 0.0f32, 1.0f32);
        }
        let temp = self.temperature.unwrap_or(0.0) as f32;
        let top_p = self.top_p.unwrap_or(1.0) as f32;
        let seed = match explicit {
            Some(s) => s,
            None if temp > 0.0 => fresh_sampling_seed(),
            None => 0,
        };
        (seed, temp, top_p)
    }
}

/// Per-request sampling seed for requests that do not pass one (not security-sensitive).
fn fresh_sampling_seed() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u64(COUNTER.fetch_add(1, Ordering::Relaxed));
    h.write_u128(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos()),
    );
    h.finish()
}

#[derive(Deserialize)]
struct ChatCompletionReq {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default, alias = "max_completion_tokens")]
    max_tokens: Option<usize>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: StreamOptions,
    #[serde(default)]
    stop: Option<StopSpec>,
    #[serde(default)]
    tools: Vec<Value>,
    #[serde(default, alias = "effort")]
    reasoning_effort: Option<String>,
    #[serde(default, alias = "thinking")]
    enable_thinking: Option<bool>,
    #[serde(default)]
    chat_template_kwargs: ChatTemplateKwargs,
    #[serde(default)]
    logprobs: Option<bool>,
    #[serde(default)]
    top_logprobs: Option<i64>,
    #[serde(default)]
    forced_tokens: Option<Vec<u32>>,
    #[serde(flatten)]
    sampling: SamplingParams,
}

#[derive(Clone, Serialize)]
struct TopLogprobItem {
    token: String,
    logprob: f32,
    bytes: Option<Vec<u8>>,
}

#[derive(Clone, Serialize)]
struct ChatLogprobEntry {
    token: String,
    logprob: f32,
    bytes: Option<Vec<u8>>,
    top_logprobs: Vec<TopLogprobItem>,
}

fn resolve_chat_logprobs(
    logprobs: Option<bool>,
    top_logprobs: Option<i64>,
    supports_logprobs: bool,
) -> Result<Option<usize>, String> {
    let want = match (logprobs, top_logprobs) {
        (_, Some(k)) => {
            if !logprobs.unwrap_or(false) {
                return Err("top_logprobs requires logprobs=true".into());
            }
            if !(0..=20).contains(&k) {
                return Err(format!("invalid top_logprobs={k}; must be in 0..=20"));
            }
            Some(k as usize)
        }
        (Some(true), None) => Some(5usize),
        _ => None,
    };
    if want.is_some() && !supports_logprobs {
        return Err("logprobs is not supported by the loaded libkimi_fast library".into());
    }
    Ok(want)
}

fn sanitize_logprob(val: f32) -> f32 {
    if val.is_finite() { val } else { -1e9f32 }
}

fn build_chat_logprob_entry(tok: &KimiTokenizer, lp: &TokenLogprob) -> ChatLogprobEntry {
    let (token, bytes) = tok.token_piece_and_bytes(lp.token_id);
    let top_logprobs = lp
        .top_alternatives
        .iter()
        .map(|&(id, val)| {
            let (t, b) = tok.token_piece_and_bytes(id);
            TopLogprobItem {
                token: t,
                logprob: sanitize_logprob(val),
                bytes: b,
            }
        })
        .collect();
    ChatLogprobEntry {
        token,
        logprob: sanitize_logprob(lp.logprob),
        bytes,
        top_logprobs,
    }
}

fn make_chat_sse_chunk(
    req_id: &str,
    created: u64,
    model_name: &str,
    delta: Value,
    logprobs: Option<Vec<ChatLogprobEntry>>,
    finish_reason: Option<&str>,
) -> Value {
    let mut choice = json!({
        "index": 0,
        "delta": delta,
        "finish_reason": finish_reason.map_or(Value::Null, |r| Value::String(r.to_string())),
    });
    if let Some(content) = logprobs {
        choice["logprobs"] = json!({ "content": content });
    }
    json!({
        "id": req_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_name,
        "choices": [choice],
    })
}

#[derive(Deserialize)]
#[serde(untagged)]
enum CompletionPrompt {
    Text(String),
    List(Vec<String>),
}

#[derive(Deserialize)]
struct CompletionReq {
    #[serde(default)]
    model: Option<String>,
    prompt: CompletionPrompt,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: StreamOptions,
    #[serde(default)]
    stop: Option<StopSpec>,
    #[serde(default)]
    echo: bool,
    #[serde(default)]
    logprobs: Option<Value>,
    #[serde(flatten)]
    sampling: SamplingParams,
}

#[derive(Serialize)]
struct PromptTokensDetails {
    cached_tokens: usize,
}

#[derive(Serialize)]
struct StepStats {
    steps: u64,
    draft_tokens: u64,
    accepted_tokens: u64,
}

#[derive(Serialize)]
struct Usage {
    prompt_tokens: usize,
    /// Ordinary generation counts IDs consumed up to max_tokens, including lookahead needed
    /// to decode and recognize a stop string. The FFI excludes the tokenizer stop ID and later
    /// accepted rows. Chat usage includes reasoning, tools and XTML. Closing response and
    /// message takes three IDs per tag (close, name, separator). Only tokens contributing to
    /// visible content receive content logprobs. Diagnostic forced_tokens counts each supplied
    /// ID consumed, including stop IDs, and reports the model prediction at each position.
    completion_tokens: usize,
    total_tokens: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_tokens_details: Option<PromptTokensDetails>,
    #[serde(skip_serializing_if = "Option::is_none")]
    speculative: Option<SpecStats>,
    #[serde(skip_serializing_if = "Option::is_none")]
    step_stats: Option<StepStats>,
}

/// Counts one batched step of a request in its statistics and in the server metrics. Only
/// decode steps count, drafted or not; the step that completes the prefill does not.
fn record_decode_step(
    metrics: &Metrics,
    stats: &mut SpecStats,
    decode_step: bool,
    drafted: u64,
    accepted: u64,
) {
    if decode_step {
        stats.record(drafted, accepted);
        metrics.record_spec_step(drafted, accepted);
    }
}

/// `step_stats` reports every decode step; `speculative` appears only when tokens were drafted.
fn make_usage(
    prompt: usize,
    completion: usize,
    cached_tokens: usize,
    stats: SpecStats,
    include_spec: bool,
) -> Usage {
    let cached_tokens = cached_tokens.max(stats.cached_prompt_tokens);
    let step_stats = (include_spec && stats.steps > 0).then_some(StepStats {
        steps: stats.steps,
        draft_tokens: stats.drafted,
        accepted_tokens: stats.accepted,
    });
    let speculative = (include_spec && stats.drafted > 0).then_some(stats);
    let prompt_tokens_details =
        (cached_tokens > 0).then_some(PromptTokensDetails { cached_tokens });
    Usage {
        prompt_tokens: prompt,
        completion_tokens: completion,
        total_tokens: prompt + completion,
        prompt_tokens_details,
        speculative,
        step_stats,
    }
}

fn json_resp(status: StatusCode, val: Value) -> Response<RespBody> {
    let body = serde_json::to_vec(&val).unwrap_or_else(|_| b"{}".to_vec());
    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Full::new(Bytes::from(body)).boxed())
        .unwrap()
}

fn text_resp(status: StatusCode, ct: &'static str, text: String) -> Response<RespBody> {
    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, ct)
        .body(Full::new(Bytes::from(text)).boxed())
        .unwrap()
}

fn error_type_for_status(status: StatusCode) -> &'static str {
    match status {
        StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
        StatusCode::SERVICE_UNAVAILABLE => "overloaded",
        s if s.is_server_error() => "server_error",
        _ => "invalid_request_error",
    }
}

/// A request the engine rejected without harming its state is retryable (503); anything else is 500.
fn engine_error_status(err: &str) -> StatusCode {
    #[cfg(feature = "KIMI_VISION")]
    if matches!(err, VISION_WORKSPACE_REJECTED | VISION_TRANSFER_REJECTED | VISION_PROJECTION_REJECTED) {
        return StatusCode::SERVICE_UNAVAILABLE;
    }
    if matches!(err, HOST_OOM_REJECTED | CAPACITY_REJECTED | KV_CAP_REJECTED) {
        StatusCode::SERVICE_UNAVAILABLE
    } else {
        StatusCode::INTERNAL_SERVER_ERROR
    }
}

fn batch_stream_error(err: &str) -> Value {
    let kind = if err == KV_CAP_REJECTED { "overloaded" } else { "server_error" };
    json!({ "error": { "message": err, "type": kind } })
}

fn err_resp(status: StatusCode, msg: impl Into<String>) -> Response<RespBody> {
    json_resp(
        status,
        json!({ "error": { "message": msg.into(), "type": error_type_for_status(status) } }),
    )
}

fn sse_frame(val: &Value) -> Bytes {
    let mut s = String::from("data: ");
    s.push_str(&serde_json::to_string(val).unwrap_or_else(|_| "{}".into()));
    s.push_str("\n\n");
    Bytes::from(s)
}

/// Sends an SSE frame with a bounded stall deadline so a dead/slow client cannot
/// pin the engine worker indefinitely.
fn send_sse(tx: &mpsc::Sender<Bytes>, mut frame: Bytes) -> bool {
    let deadline = Instant::now() + SSE_STALL_TIMEOUT;
    loop {
        match tx.try_send(frame) {
            Ok(()) => return true,
            Err(mpsc::error::TrySendError::Closed(_)) => return false,
            Err(mpsc::error::TrySendError::Full(returned)) => {
                if Instant::now() >= deadline || tx.is_closed() {
                    return false;
                }
                frame = returned;
                std::thread::sleep(Duration::from_millis(2));
            }
        }
    }
}

/// Async SSE send with bounded stall deadline (for non-blocking continuous-batching tasks).
async fn send_sse_async(tx: &mpsc::Sender<Bytes>, frame: Bytes) -> bool {
    tokio::time::timeout(SSE_STALL_TIMEOUT, tx.send(frame))
        .await
        .is_ok_and(|res| res.is_ok())
}

/// Streaming stop-sequence filter that holds back trailing prefixes of any stop
/// delimiter across chunks and flushes/matches cleanly on EOF, preserving byte-span token provenance.
struct StopFilter {
    stops: Vec<String>,
    pending: String,
    spans: ByteSpanQueue,
    matched: bool,
}

impl StopFilter {
    fn new(stops: Vec<String>) -> Self {
        Self {
            stops,
            pending: String::new(),
            spans: ByteSpanQueue::default(),
            matched: false,
        }
    }

    fn matched(&self) -> bool {
        self.matched
    }

    fn push(&mut self, piece: &str) -> String {
        self.push_inner(piece, Vec::new(), false).0
    }

    fn push_tracked(&mut self, piece: &str, spans: Vec<ByteSpan>) -> (String, Vec<usize>) {
        self.push_inner(piece, spans, true)
    }

    fn push_inner(
        &mut self,
        piece: &str,
        spans: Vec<ByteSpan>,
        tracked: bool,
    ) -> (String, Vec<usize>) {
        if self.matched || piece.is_empty() {
            return (String::new(), Vec::new());
        }
        if self.stops.is_empty() {
            return (piece.to_string(), span_ids(spans));
        }
        if tracked {
            self.spans.extend(spans);
        }
        self.pending.push_str(piece);
        if let Some(cut) = find_stop(&self.pending, &self.stops) {
            self.matched = true;
            let emit = self.pending[..cut].to_string();
            let emit_ids = if tracked {
                span_ids(self.spans.take_front(cut))
            } else {
                Vec::new()
            };
            self.pending.clear();
            self.spans.clear();
            return (emit, emit_ids);
        }
        let safe = safe_stop_prefix_len(&self.pending, &self.stops);
        if safe == 0 {
            return (String::new(), Vec::new());
        }
        let emit = self.pending[..safe].to_string();
        let emit_ids = if tracked {
            span_ids(self.spans.take_front(safe))
        } else {
            Vec::new()
        };
        self.pending.drain(..safe);
        (emit, emit_ids)
    }

    fn finish(&mut self) -> String {
        self.finish_inner(false).0
    }

    fn finish_tracked(&mut self) -> (String, Vec<usize>) {
        self.finish_inner(true)
    }

    /// Releases a held stop-sequence prefix when output switches to another channel: content on
    /// the other side of a reasoning or tool-call span is not adjacent to it, so the two parts
    /// cannot form one stop sequence.
    fn flush_held(&mut self, tracked: bool) -> (String, Vec<usize>) {
        self.finish_inner(tracked)
    }

    fn finish_inner(&mut self, tracked: bool) -> (String, Vec<usize>) {
        if self.matched || self.pending.is_empty() {
            self.pending.clear();
            self.spans.clear();
            return (String::new(), Vec::new());
        }
        if let Some(cut) = find_stop(&self.pending, &self.stops) {
            self.matched = true;
            let emit = self.pending[..cut].to_string();
            let emit_ids = if tracked {
                span_ids(self.spans.take_front(cut))
            } else {
                Vec::new()
            };
            self.pending.clear();
            self.spans.clear();
            return (emit, emit_ids);
        }
        let emit = std::mem::take(&mut self.pending);
        let emit_ids = if tracked {
            span_ids(self.spans.take_front(emit.len()))
        } else {
            Vec::new()
        };
        self.spans.clear();
        (emit, emit_ids)
    }
}

fn safe_stop_prefix_len(buf: &str, stops: &[String]) -> usize {
    let max_hold = stops
        .iter()
        .map(|s| s.len().saturating_sub(1))
        .max()
        .unwrap_or(0);
    if max_hold == 0 {
        return buf.len();
    }
    let start = buf.len().saturating_sub(max_hold);
    let mut idx = start;
    while idx < buf.len() {
        if buf.is_char_boundary(idx) {
            let suffix = &buf[idx..];
            if stops.iter().any(|s| s.starts_with(suffix)) {
                return idx;
            }
        }
        idx += 1;
    }
    buf.len()
}

/// Probe routes bypass the in-flight admission cap so they stay responsive under load.
fn is_probe_route(method: &Method, path: &str) -> bool {
    *method == Method::GET && matches!(path, "/health" | "/health_generate" | "/metrics")
}

/// Splits a request target into `(path, query)`.
fn split_target(target: &str) -> (&str, &str) {
    target.split_once('?').unwrap_or((target, ""))
}

/// Acquires an inference permit for a streaming SSE worker, aborting immediately if
/// the client disconnects while queued so in-flight permits are never pinned by dead clients.
async fn acquire_infer_permit_or_closed(
    permits: Arc<Semaphore>,
    tx: &mpsc::Sender<Bytes>,
) -> Option<OwnedSemaphorePermit> {
    tokio::select! {
        biased;
        _ = tx.closed() => None,
        res = permits.acquire_owned() => match res {
            Ok(permit) if !tx.is_closed() => Some(permit),
            _ => None,
        },
    }
}

/// Per-connection time limits. None of them applies while a response is being generated; the
/// write limit applies only while response bytes are waiting for the client to accept them.
#[derive(Clone, Copy, Debug)]
pub struct ConnTimeouts {
    /// See [`HEADER_READ_TIMEOUT`].
    pub header_read: Duration,
    /// See [`REQUEST_BODY_TIMEOUT`].
    pub body_read: Duration,
    /// See [`WRITE_PROGRESS_TIMEOUT`].
    pub write_progress: Duration,
}

impl Default for ConnTimeouts {
    fn default() -> Self {
        Self {
            header_read: HEADER_READ_TIMEOUT,
            body_read: REQUEST_BODY_TIMEOUT,
            write_progress: WRITE_PROGRESS_TIMEOUT,
        }
    }
}

/// Since when a socket write has been waiting with no byte accepted, shared between a
/// connection's IO and its watchdog.
struct WriteProgress {
    base: Instant,
    /// Milliseconds after `base` at which the current wait began; `u64::MAX` when no write waits.
    blocked_since_ms: AtomicU64,
}

impl WriteProgress {
    fn new() -> Self {
        Self {
            base: Instant::now(),
            blocked_since_ms: AtomicU64::new(u64::MAX),
        }
    }

    fn record(&self, res: &Poll<std::io::Result<usize>>) {
        match res {
            Poll::Pending => {
                let now = self.base.elapsed().as_millis() as u64;
                let _ = self.blocked_since_ms.compare_exchange(
                    u64::MAX,
                    now,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                );
            }
            Poll::Ready(Ok(n)) if *n > 0 => self.blocked_since_ms.store(u64::MAX, Ordering::Relaxed),
            Poll::Ready(_) => {}
        }
    }

    fn blocked_for(&self) -> Option<Duration> {
        let since = self.blocked_since_ms.load(Ordering::Relaxed);
        (since != u64::MAX).then(|| {
            Duration::from_millis((self.base.elapsed().as_millis() as u64).saturating_sub(since))
        })
    }
}

/// Socket wrapper that records write progress for the connection watchdog.
struct ProgressIo<T> {
    inner: T,
    progress: Arc<WriteProgress>,
}

impl<T: tokio::io::AsyncRead + Unpin> tokio::io::AsyncRead for ProgressIo<T> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut tokio::io::ReadBuf<'_>,
    ) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.inner).poll_read(cx, buf)
    }
}

impl<T: tokio::io::AsyncWrite + Unpin> tokio::io::AsyncWrite for ProgressIo<T> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        let res = Pin::new(&mut self.inner).poll_write(cx, buf);
        self.progress.record(&res);
        res
    }

    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[std::io::IoSlice<'_>],
    ) -> Poll<std::io::Result<usize>> {
        let res = Pin::new(&mut self.inner).poll_write_vectored(cx, bufs);
        self.progress.record(&res);
        res
    }

    fn is_write_vectored(&self) -> bool {
        self.inner.is_write_vectored()
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.inner).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }
}

/// Completes once a write has waited `limit` without progress. A connection with nothing to
/// write, such as one whose response is still being generated, never stalls.
async fn write_stalled(progress: &WriteProgress, limit: Duration) {
    let period = (limit / 4).clamp(Duration::from_millis(10), Duration::from_secs(1));
    loop {
        tokio::time::sleep(period).await;
        if progress.blocked_for().is_some_and(|d| d >= limit) {
            eprintln!(
                "kimi-serve: closing connection: the client accepted no response bytes for {:.1} s",
                limit.as_secs_f32()
            );
            return;
        }
    }
}

/// Serves one HTTP/1 connection. When `shutdown` changes, the connection stops accepting
/// requests and finishes the response in progress.
pub async fn serve_connection(
    stream: TcpStream,
    state: Arc<AppState>,
    timeouts: ConnTimeouts,
    mut shutdown: watch::Receiver<bool>,
) {
    let svc = service_fn(move |req| handle_request_timed(req, state.clone(), timeouts.body_read));
    let mut builder = http1::Builder::new();
    builder
        .timer(TokioTimer::new())
        .header_read_timeout(timeouts.header_read);
    let progress = Arc::new(WriteProgress::new());
    let io = ProgressIo {
        inner: stream,
        progress: progress.clone(),
    };
    let conn = builder.serve_connection(TokioIo::new(io), svc);
    tokio::pin!(conn);
    // Returning drops the connection, its socket and the response body, which cancels the
    // generation behind it.
    let stall = write_stalled(&progress, timeouts.write_progress);
    tokio::pin!(stall);
    let res = tokio::select! {
        res = &mut conn => res,
        () = &mut stall => return,
        _ = shutdown.changed() => {
            conn.as_mut().graceful_shutdown();
            tokio::select! {
                res = &mut conn => res,
                () = &mut stall => return,
            }
        }
    };
    // A header timeout is the normal end of an idle keep-alive connection.
    if let Err(e) = res
        && !e.is_timeout()
    {
        eprintln!("kimi-serve: connection error: {e}");
    }
}

/// Top-level Hyper request dispatcher with in-flight admission cap and 32 MiB request body bound.
pub async fn handle_request(
    req: Request<Incoming>,
    state: Arc<AppState>,
) -> Result<Response<RespBody>, Infallible> {
    handle_request_timed(req, state, REQUEST_BODY_TIMEOUT).await
}

async fn handle_request_timed(
    req: Request<Incoming>,
    state: Arc<AppState>,
    body_timeout: Duration,
) -> Result<Response<RespBody>, Infallible> {
    let method = req.method().clone();
    let target = req
        .uri()
        .path_and_query()
        .map_or_else(|| req.uri().path().to_string(), |pq| pq.as_str().to_string());
    if is_probe_route(&method, split_target(&target).0) {
        return Ok(dispatch_inner(method, &target, b"", state, None).await);
    }
    let Ok(in_flight_permit) = state.in_flight_permits.clone().try_acquire_owned() else {
        return Ok(err_resp(
            StatusCode::SERVICE_UNAVAILABLE,
            "server overloaded; too many in-flight requests",
        ));
    };
    // The in-flight permit is held while the body is buffered, which bounds buffered bodies.
    let limited = Limited::new(req.into_body(), MAX_REQUEST_BODY_BYTES);
    let Ok(collected) = tokio::time::timeout(body_timeout, limited.collect()).await else {
        drop(in_flight_permit);
        let mut resp = err_resp(
            StatusCode::REQUEST_TIMEOUT,
            format!(
                "request body not received within {} s",
                body_timeout.as_secs_f32()
            ),
        );
        resp.headers_mut()
            .insert(header::CONNECTION, header::HeaderValue::from_static("close"));
        return Ok(resp);
    };
    let body_bytes = match collected {
        Ok(c) => c.to_bytes(),
        Err(e) => {
            if e.downcast_ref::<LengthLimitError>().is_some() {
                return Ok(err_resp(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    format!(
                        "request body exceeds {} MiB limit",
                        MAX_REQUEST_BODY_BYTES >> 20
                    ),
                ));
            }
            return Ok(err_resp(StatusCode::BAD_REQUEST, format!("read body: {e}")));
        }
    };
    Ok(dispatch_inner(method, &target, &body_bytes, state, Some(in_flight_permit)).await)
}

/// Testable protocol dispatcher (accepts raw method, request target incl. query, and body bytes).
pub async fn dispatch(
    method: Method,
    path: &str,
    body: &[u8],
    state: Arc<AppState>,
) -> Response<RespBody> {
    if is_probe_route(&method, split_target(path).0) {
        return dispatch_inner(method, path, body, state, None).await;
    }
    let Ok(in_flight_permit) = state.in_flight_permits.clone().try_acquire_owned() else {
        return err_resp(
            StatusCode::SERVICE_UNAVAILABLE,
            "server overloaded; too many in-flight requests",
        );
    };
    dispatch_inner(method, path, body, state, Some(in_flight_permit)).await
}

async fn dispatch_inner(
    method: Method,
    target: &str,
    body: &[u8],
    state: Arc<AppState>,
    in_flight_permit: Option<OwnedSemaphorePermit>,
) -> Response<RespBody> {
    let (path, query) = split_target(target);
    if body.len() > MAX_REQUEST_BODY_BYTES {
        return err_resp(
            StatusCode::PAYLOAD_TOO_LARGE,
            format!(
                "request body exceeds {} MiB limit",
                MAX_REQUEST_BODY_BYTES >> 20
            ),
        );
    }
    match (method, path) {
        (Method::GET, "/health") => {
            if state.engine.is_healthy() {
                json_resp(StatusCode::OK, json!({"status": "ok"}))
            } else {
                json_resp(
                    StatusCode::SERVICE_UNAVAILABLE,
                    json!({"status": "unhealthy"}),
                )
            }
        }
        (Method::GET, "/health_generate") => handle_health_generate(query, state).await,
        (Method::GET, "/metrics") => text_resp(
            StatusCode::OK,
            "text/plain; version=0.0.4; charset=utf-8",
            state.metrics.render_prometheus(),
        ),
        (Method::GET, "/v1/models") => json_resp(StatusCode::OK, json!({
            "object": "list", "data": [model_description(&state)]
        })),
        (Method::GET, p) if p.starts_with("/v1/models/") => {
            let id = &p["/v1/models/".len()..];
            if state.serves_model(id) {
                json_resp(StatusCode::OK, model_description(&state))
            } else {
                err_resp(StatusCode::NOT_FOUND, format!("model not found: {id}"))
            }
        }
        (Method::POST, "/v1/chat/completions") => handle_chat(body, state, in_flight_permit).await,
        (Method::POST, "/v1/completions") => handle_completion(body, state, in_flight_permit).await,
        _ => err_resp(StatusCode::NOT_FOUND, format!("unknown route: {path}")),
    }
}

/// Parses `timeout_ms` from a query string and clamps it to the supported range.
fn parse_health_timeout(query: &str) -> Result<Duration, String> {
    let mut ms = HEALTH_GENERATE_DEFAULT_TIMEOUT_MS;
    for pair in query.split('&').filter(|p| !p.is_empty()) {
        let (key, val) = pair.split_once('=').unwrap_or((pair, ""));
        if key == "timeout_ms" {
            ms = val
                .parse::<u64>()
                .map_err(|_| format!("timeout_ms must be a non-negative integer, got {val:?}"))?;
        }
    }
    Ok(Duration::from_millis(ms.clamp(
        HEALTH_GENERATE_MIN_TIMEOUT_MS,
        HEALTH_GENERATE_MAX_TIMEOUT_MS,
    )))
}

fn health_probe_prompt(tok: &KimiTokenizer) -> Result<Vec<u32>, String> {
    let rendered = render_kimi_k3(
        &[ChatMessage::text("user", HEALTH_GENERATE_PROMPT)],
        &RenderOptions {
            think: Some(false),
            ..Default::default()
        },
    )?;
    let ids = tok.encode(&rendered.text)?;
    if ids.is_empty() {
        return Err("health probe prompt tokenized to zero tokens".into());
    }
    Ok(ids)
}

/// `GET /health_generate`: runs a real 1-token greedy generation through the serving
/// scheduler/engine and reports `200` only if it completes within `timeout_ms`.
///
/// At most `HEALTH_GENERATE_MAX_CONCURRENT` probes exist at once; an excess probe is rejected
/// with `503` immediately instead of waiting, so probes never pile up on HTTP connections.
/// On timeout the probe future is dropped, which sets its cancel flag and wakes the scheduler.
/// The probe's concurrency slot is held by the scheduler (batched) or the blocking native
/// call (single-stream) until the engine actually drops the probe, so timed-out probes
/// cannot accumulate behind a stalled native call. The probe never blocks `/health`.
///
/// In batched mode a probe that timed out before it got a sequence slot answers `200` with
/// `"status": "busy"` if the scheduler completed batch steps while the probe waited (every slot
/// is taken by a generation that is still making progress), or if the engine is deferring
/// steps for lack of capacity (it answers, and admits nothing until capacity frees up).
async fn handle_health_generate(query: &str, state: Arc<AppState>) -> Response<RespBody> {
    let timeout = match parse_health_timeout(query) {
        Ok(t) => t,
        Err(e) => return err_resp(StatusCode::BAD_REQUEST, e),
    };
    let timeout_ms = timeout.as_millis() as u64;
    let started = Instant::now();
    let steps_before = state.engine.batch_steps();
    let admitted = Arc::new(AtomicBool::new(false));
    let outcome = if !state.engine.is_healthy() {
        Err("engine unhealthy after prior fatal device/RDMA error".to_string())
    } else if let Ok(permit) = state.health_probe_permits.clone().try_acquire_owned() {
        let probe = run_health_probe(state.clone(), permit, admitted.clone());
        match tokio::time::timeout(timeout, probe).await {
            Ok(res) => res,
            Err(_) => {
                let steps = state.engine.batch_steps() - steps_before;
                let deferred = state.engine.steps_deferred();
                if (steps > 0 || deferred) && !admitted.load(Ordering::Acquire) {
                    let detail = if deferred {
                        format!(
                            "not admitted within {timeout_ms} ms; the engine is deferring batch steps for lack of capacity"
                        )
                    } else {
                        format!(
                            "no free sequence slot within {timeout_ms} ms; the engine completed {steps} batch steps meanwhile"
                        )
                    };
                    return json_resp(
                        StatusCode::OK,
                        json!({
                            "status": "busy",
                            "detail": detail,
                            "elapsed_ms": started.elapsed().as_millis() as u64,
                            "timeout_ms": timeout_ms,
                        }),
                    );
                }
                Err(format!("generation did not complete within {timeout_ms} ms"))
            }
        }
    } else {
        Err(format!(
            "too many health probes in flight (limit {HEALTH_GENERATE_MAX_CONCURRENT})"
        ))
    };
    let elapsed_ms = started.elapsed().as_millis() as u64;
    match outcome {
        Ok(generated) => json_resp(
            StatusCode::OK,
            json!({
                "status": "ok",
                "elapsed_ms": elapsed_ms,
                "timeout_ms": timeout_ms,
                "generated_tokens": generated,
            }),
        ),
        Err(error) => json_resp(
            StatusCode::SERVICE_UNAVAILABLE,
            json!({
                "status": "unhealthy",
                "error": error,
                "elapsed_ms": elapsed_ms,
                "timeout_ms": timeout_ms,
            }),
        ),
    }
}

async fn run_health_probe(
    state: Arc<AppState>,
    probe_permit: OwnedSemaphorePermit,
    admitted: Arc<AtomicBool>,
) -> Result<usize, String> {
    let prompt = health_probe_prompt(&state.tokenizer)?;
    let cancel = Arc::new(AtomicBool::new(false));
    // Dropped on success, error, or timeout (future cancellation): always releases the sequence.
    let _cancel_guard = CancelGuard::new(cancel.clone(), state.clone());

    if state.engine.supports_batching() {
        // Priority admission: the probe does not queue behind the regular request backlog.
        // The scheduler owns the probe permit and drops it only after it has discarded the
        // request (completion, error, or cancellation sweep), not when this future times out.
        let mut rx = state.engine.submit_batch_priority(
            BatchGenParams {
                prompt,
                max_tokens: 1,
                stop_ids: state.tokenizer.stop_ids().to_vec(),
                seed: 0,
                temperature: 0.0,
                top_p: 1.0,
                top_logprobs: None,
            },
            cancel,
            Box::new(probe_permit),
        )?;
        while let Some(ev) = rx.recv().await {
            match ev {
                BatchEvent::Admitted { .. } => admitted.store(true, Ordering::Release),
                BatchEvent::Tokens { .. } => {}
                BatchEvent::Done { generated, .. } => return Ok(generated),
                BatchEvent::Error(e) => return Err(e),
            }
        }
        return Err("batch scheduler closed the probe channel before completion".into());
    }

    // Single-stream engines serialize on the inference permit. Both permits move into the
    // blocking task, so a probe stuck in the native call keeps its probe slot until the call
    // returns; timed-out probes cannot pile up worker threads or bypass the probe cap. A probe
    // that times out while still waiting here never reached the engine and frees its slot.
    let permit = state
        .infer_permits
        .clone()
        .acquire_owned()
        .await
        .map_err(|_| "server shutting down".to_string())?;
    let st = state.clone();
    tokio::task::spawn_blocking(move || {
        let _permits = (permit, probe_permit);
        st.engine
            .generate_steps(
                &prompt,
                1,
                st.tokenizer.stop_ids(),
                || cancel.load(Ordering::Acquire),
                |_, _| {},
                |_| true,
            )
            .map(|(generated, _, _)| generated)
    })
    .await
    .map_err(|e| format!("probe worker failed: {e}"))?
}

fn model_description(state: &AppState) -> Value {
    #[allow(unused_mut)]
    let mut model = json!({
        "id": state.model_id, "object": "model", "created": state.created,
        "owned_by": "kimi-fast", "max_model_len": state.max_model_len,
    });
    #[cfg(feature = "KIMI_VISION")]
    if let Some(on) = state.engine.vision {
        model["vision"] = json!(on);
        model["vision_preferred_rank"] = json!(state.engine.vision_preferred_rank);
        model["vision_tower_rank"] = json!(state.engine.vision_tower_rank);
    }
    model
}

#[cfg(feature = "KIMI_VISION")]
async fn prepare_chat_images(
    state: &AppState,
    messages: &mut Vec<ChatMessage>,
) -> Result<Vec<crate::vision::Image>, Response<RespBody>> {
    if state.engine.vision != Some(true) || !crate::vision::has_images(messages) {
        return Ok(Vec::new());
    }
    match crate::vision::prepare_request(std::mem::take(messages)).await {
        Ok((prepared, images)) => {
            *messages = prepared;
            Ok(images)
        }
        Err(PrepareError::Invalid(e)) => Err(err_resp(StatusCode::BAD_REQUEST, e)),
        Err(PrepareError::Busy(e)) => Err(err_resp(StatusCode::TOO_MANY_REQUESTS, e)),
        Err(PrepareError::Worker(e)) => Err(err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string())),
    }
}

// Keep SSE headers pending until image setup can supply an HTTP status.
#[cfg(feature = "KIMI_VISION")]
fn image_response_gate(images: &[crate::vision::Image], log: &Arc<ReqLog>) -> (
    Option<tokio::sync::oneshot::Sender<String>>,
    Option<(tokio::sync::oneshot::Receiver<String>, Arc<ReqLog>)>,
) {
    if images.is_empty() { return (None, None); }
    let (setup, wait) = tokio::sync::oneshot::channel();
    (Some(setup), Some((wait, log.clone())))
}

async fn handle_chat(
    body: &[u8],
    state: Arc<AppState>,
    in_flight_permit: Option<OwnedSemaphorePermit>,
) -> Response<RespBody> {
    let started = Instant::now();
    let req: ChatCompletionReq = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => return err_resp(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}")),
    };
    #[cfg(feature = "KIMI_VISION")]
    let mut req = req;
    let req_id = state.next_id("chatcmpl");
    let log = ReqLog::new(&req_id, started);
    let stops = match validate_common(
        &req.sampling,
        req.max_tokens,
        req.stop,
        req.model.as_deref(),
        &state,
    ) {
        Ok(s) => s,
        Err(resp) => return rejected(&log, resp),
    };
    let top_logprobs = match resolve_chat_logprobs(
        req.logprobs,
        req.top_logprobs,
        state.engine.caps.supports_logprobs,
    ) {
        Ok(v) => v,
        Err(e) => return rejected(&log, err_resp(StatusCode::BAD_REQUEST, e)),
    };
    if let Some(ref ft) = req.forced_tokens {
        if ft.is_empty() {
            let resp = err_resp(StatusCode::BAD_REQUEST, "forced_tokens must not be empty");
            return rejected(&log, resp);
        }
        if req.stream || state.engine.supports_batching() {
            let resp = err_resp(
                StatusCode::BAD_REQUEST,
                "forced_tokens requires non-streaming single-stream mode (KIMI_SERVE_SINGLE_STREAM=1)",
            );
            return rejected(&log, resp);
        }
    }
    let max_ctx = state.max_model_len as usize;
    let think = req
        .enable_thinking
        .or(req.chat_template_kwargs.enable_thinking);
    let effort = req
        .reasoning_effort
        .as_deref()
        .or(req.chat_template_kwargs.reasoning_effort.as_deref())
        .or(req.chat_template_kwargs.thinking_effort.as_deref());
    let render_started = Instant::now();
    #[cfg(feature = "KIMI_VISION")]
    let images = match prepare_chat_images(&state, &mut req.messages).await {
        Ok(images) => images,
        Err(resp) => return rejected(&log, resp),
    };
    let (rendered, prompt_ids) = match state.tokenizer.chat_prompt(
        &req.messages,
        RenderOptions {
            think,
            reasoning_effort: effort,
            tools: &req.tools,
            max_bytes: Some(max_prompt_bytes(max_ctx)),
            ..Default::default()
        },
    ) {
        Ok(result) => result,
        Err(PromptError::Render(e)) => return rejected(&log, err_resp(StatusCode::BAD_REQUEST, e)),
        Err(PromptError::Tokenize(e)) => {
            return rejected(&log, err_resp(StatusCode::INTERNAL_SERVER_ERROR, e));
        }
    };
    #[cfg(feature = "KIMI_VISION")]
    if !images.is_empty() && !crate::vision::matches_prompt(&images, &prompt_ids) {
        return rejected(&log, err_resp(StatusCode::BAD_REQUEST, "tokenized media spans differ from the image patch grids"));
    }
    let prompt_len = prompt_ids.len();
    // The new turn starts at a message tag, where tokenization splits anyway, so its token
    // count is the tail of the prompt's. A first turn has no earlier answer to compare with.
    let new_turn = (rendered.new_turn_offset > 0)
        .then(|| (&rendered.text[rendered.new_turn_offset..], &state));
    log.prompt(prompt_len, render_started.elapsed(), new_turn);
    if prompt_len == 0 {
        return rejected(&log, err_resp(StatusCode::BAD_REQUEST, "prompt must not be empty"));
    }
    if prompt_len >= max_ctx {
        let resp = err_resp(
            StatusCode::BAD_REQUEST,
            format!("prompt length ({prompt_len} tokens) exceeds max_model_len ({max_ctx})"),
        );
        return rejected(&log, resp);
    }
    let max_tokens = req.max_tokens.unwrap_or(2048).min(max_ctx - prompt_len);
    let forced_tokens = req.forced_tokens;
    let stops = if forced_tokens.is_some() {
        Vec::new()
    } else {
        stops
    };
    let model_name = state.model_id.clone();
    let created = state.created;
    let (seed, temperature, top_p) = req.sampling.resolved();

    #[cfg(feature = "KIMI_VISION")]
    let images = if images.is_empty() { images } else {
        match state.engine.upload_images(images).await {
            Ok(images) => images,
            Err(e) => return rejected(&log, err_resp(StatusCode::SERVICE_UNAVAILABLE, e)),
        }
    };

    if req.stream {
        let include_usage = req.stream_options.include_usage;
        let (tx, rx) = mpsc::channel::<Bytes>(SSE_CHANNEL_CAPACITY);
        #[cfg(feature = "KIMI_VISION")]
        let (image_setup, image_setup_wait) = image_response_gate(&images, &log);
        let st = state.clone();
        if st.engine.supports_batching() {
            tokio::spawn(async move {
                let _in_flight = in_flight_permit;
                let Some(permit) =
                    acquire_infer_permit_or_closed(st.infer_permits.clone(), &tx).await
                else {
                    return;
                };
                let _guard = RequestGuard::start(st.clone());
                run_chat_stream_batched(
                    st,
                    permit,
                    req_id,
                    created,
                    model_name,
                    prompt_ids,
                    #[cfg(feature = "KIMI_VISION")]
                    images,
                    #[cfg(feature = "KIMI_VISION")]
                    image_setup,
                    rendered.starts_thinking,
                    max_tokens,
                    stops,
                    include_usage,
                    seed,
                    temperature,
                    top_p,
                    top_logprobs,
                    tx,
                    log,
                )
                .await;
            });
        } else {
            tokio::spawn(async move {
                let _in_flight = in_flight_permit;
                let Some(permit) =
                    acquire_infer_permit_or_closed(st.infer_permits.clone(), &tx).await
                else {
                    return;
                };
                let _ = tokio::task::spawn_blocking(move || {
                    let _guard = RequestGuard::start(st.clone());
                    run_chat_stream(
                        st,
                        permit,
                        req_id,
                        created,
                        model_name,
                        prompt_ids,
                        #[cfg(feature = "KIMI_VISION")]
                        images,
                        #[cfg(feature = "KIMI_VISION")]
                        image_setup,
                        rendered.starts_thinking,
                        max_tokens,
                        stops,
                        include_usage,
                        top_logprobs,
                        tx,
                        &log,
                    );
                })
                .await;
            });
        }
        #[cfg(feature = "KIMI_VISION")]
        if let Some((wait, log)) = image_setup_wait
            && let Ok(message) = wait.await
        {
            return rejected(&log, err_resp(StatusCode::SERVICE_UNAVAILABLE, message));
        }
        return sse_response(rx);
    }

    let Ok(permit) = state.infer_permits.clone().acquire_owned().await else {
        return rejected(&log, err_resp(StatusCode::SERVICE_UNAVAILABLE, "server shutting down"));
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let _cancel_guard = CancelGuard::new(cancel.clone(), state.clone());
    let res: Result<Result<ChatResult, String>, String> = if state.engine.supports_batching() {
        let _permit = permit;
        let _guard = RequestGuard::start(state.clone());
        Ok(run_chat_sync_batched(
            &state,
            prompt_ids,
            #[cfg(feature = "KIMI_VISION")]
            images,
            rendered.starts_thinking,
            max_tokens,
            &stops,
            seed,
            temperature,
            top_p,
            top_logprobs,
            cancel,
            &log,
        )
        .await)
    } else {
        let st = state.clone();
        let log = log.clone();
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let _guard = RequestGuard::start(st.clone());
            run_chat_sync(
                &st,
                &prompt_ids,
                #[cfg(feature = "KIMI_VISION")]
                images,
                rendered.starts_thinking,
                max_tokens,
                &stops,
                top_logprobs,
                forced_tokens.as_deref(),
                &cancel,
                &log,
            )
        })
        .await
        .map_err(|e| format!("worker failed: {e}"))
    };

    match res {
        Ok(Ok(ChatResult {
            reasoning,
            content,
            calls,
            logprobs,
            completion_tokens,
            cached_tokens,
            hit_stop,
            stats,
        })) => {
            let has_calls = !calls.is_empty();
            let finish_reason = chat_finish_reason(has_calls, calls.has_incomplete(), hit_stop);
            log.cached(cached_tokens);
            log.finish(completion_tokens, finish_reason);
            let include_spec = stats.steps > 0;
            let usage = make_usage(
                prompt_len,
                completion_tokens,
                cached_tokens,
                stats,
                include_spec,
            );
            let mut msg = json!({
                "role": "assistant",
                "content": if content.is_empty() && has_calls { Value::Null } else { Value::String(content) },
            });
            if !reasoning.is_empty() {
                msg["reasoning_content"] = Value::String(reasoning);
            }
            if has_calls {
                msg["tool_calls"] = serde_json::to_value(calls.into_calls()).unwrap_or(Value::Null);
            }
            let mut choice = json!({
                "index": 0,
                "message": msg,
                "finish_reason": finish_reason,
            });
            if let Some(lp_content) = logprobs {
                choice["logprobs"] = json!({ "content": lp_content });
            }
            json_resp(
                StatusCode::OK,
                json!({
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "choices": [choice],
                    "usage": usage,
                }),
            )
        }
        Ok(Err(e)) => rejected(&log, err_resp(engine_error_status(&e), e)),
        Err(e) => rejected(&log, err_resp(StatusCode::INTERNAL_SERVER_ERROR, e)),
    }
}

enum TrackedChatEvent {
    Reasoning(String),
    Content {
        text: String,
        logprobs: Vec<ChatLogprobEntry>,
    },
    /// Emitted as soon as a call header and function name are parsed.
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
        arguments: String,
    },
    /// Incremental `function.arguments` fragment for call `index`.
    ToolCallArgs {
        index: usize,
        delta: String,
    },
    /// Call closed (`complete`) or cut off by EOF/truncation.
    ToolCallEnd { complete: bool },
}

impl TrackedChatEvent {
    fn from_tool_event(ev: ParseEvent) -> Option<Self> {
        match ev {
            ParseEvent::ToolCallStart { index, id, name } => Some(Self::ToolCallStart {
                index,
                id,
                name,
                arguments: String::new(),
            }),
            ParseEvent::ToolCallArgs { index, delta } => Some(Self::ToolCallArgs { index, delta }),
            ParseEvent::ToolCallEnd { complete, .. } => Some(Self::ToolCallEnd { complete }),
            ParseEvent::Reasoning(_) | ParseEvent::Content(_) => None,
        }
    }
}

/// Resolves the OpenAI `finish_reason`: `tool_calls` only when every started call was closed.
fn chat_finish_reason(has_calls: bool, incomplete_calls: bool, hit_stop: bool) -> &'static str {
    if has_calls && !incomplete_calls {
        "tool_calls"
    } else if hit_stop {
        "stop"
    } else {
        "length"
    }
}

/// Tool-call bookkeeping for SSE streams (mirrors `ToolCallAccumulator` without buffering).
#[derive(Default)]
struct StreamToolCalls {
    started: usize,
    completed: usize,
    truncated: bool,
}

impl StreamToolCalls {
    fn any(&self) -> bool {
        self.started > 0
    }

    fn incomplete(&self) -> bool {
        self.truncated || self.completed < self.started
    }

    fn finish_reason(&self, hit_stop: bool) -> &'static str {
        chat_finish_reason(self.any(), self.incomplete(), hit_stop)
    }
}

/// Coalesces consecutive reasoning/content fragments emitted within one verified step.
fn coalesce_tracked_events(events: Vec<TrackedChatEvent>) -> Vec<TrackedChatEvent> {
    let mut out: Vec<TrackedChatEvent> = Vec::with_capacity(events.len());
    for ev in events {
        match (out.last_mut(), ev) {
            (Some(TrackedChatEvent::Reasoning(prev)), TrackedChatEvent::Reasoning(next)) => {
                prev.push_str(&next);
            }
            (
                Some(TrackedChatEvent::Content {
                    text: prev,
                    logprobs: prev_lps,
                }),
                TrackedChatEvent::Content { text, logprobs },
            ) => {
                prev.push_str(&text);
                prev_lps.extend(logprobs);
            }
            (
                Some(
                    TrackedChatEvent::ToolCallStart {
                        index: prev_idx,
                        arguments: prev,
                        ..
                    }
                    | TrackedChatEvent::ToolCallArgs {
                        index: prev_idx,
                        delta: prev,
                    },
                ),
                TrackedChatEvent::ToolCallArgs { index, delta },
            ) if *prev_idx == index => prev.push_str(&delta),
            (_, other) => out.push(other),
        }
    }
    out
}

/// Shared streaming/non-streaming token -> visible content + provenance tracker.
struct ChatOutputPipeline<'a> {
    tok: &'a KimiTokenizer,
    decoder: StreamDecoder<'a>,
    parser: ResponseParser,
    stop_filter: StopFilter,
    events: Vec<SpannedParseEvent>,
    legacy_events: Vec<ParseEvent>,
    collect_lps: bool,
    next_seq: usize,
    pending_dec_ids: Vec<usize>,
    pending_lps: VecDeque<(usize, TokenLogprob)>,
}

impl<'a> ChatOutputPipeline<'a> {
    fn new(
        tok: &'a KimiTokenizer,
        parser: ResponseParser,
        stops: Vec<String>,
        collect_lps: bool,
    ) -> Self {
        Self {
            tok,
            decoder: StreamDecoder::new(tok, true),
            parser,
            stop_filter: StopFilter::new(stops),
            events: Vec::new(),
            legacy_events: Vec::new(),
            collect_lps,
            next_seq: 0,
            pending_dec_ids: Vec::new(),
            pending_lps: VecDeque::new(),
        }
    }

    fn stop_matched(&self) -> bool {
        self.stop_filter.matched()
    }

    fn push_token(
        &mut self,
        tok_id: u32,
        lp: Option<&TokenLogprob>,
        out: &mut Vec<TrackedChatEvent>,
    ) -> bool {
        if self.stop_filter.matched() {
            return false;
        }
        if self.collect_lps {
            let seq = self.next_seq;
            self.next_seq += 1;
            self.pending_dec_ids.push(seq);
            if let Some(lp) = lp {
                self.pending_lps.push_back((seq, lp.clone()));
            }
        }
        let piece = self.decoder.push(tok_id);
        if !piece.is_empty() {
            self.feed_piece(&piece, out);
        }
        !self.stop_filter.matched()
    }

    fn finish(&mut self, out: &mut Vec<TrackedChatEvent>) {
        let tail = self.decoder.finish();
        if !tail.is_empty() && !self.stop_filter.matched() {
            self.feed_piece(&tail, out);
        }
        if !self.stop_filter.matched() {
            if self.collect_lps {
                self.parser.finish_spanned(|ev| self.events.push(ev));
                self.drain_tracked(out);
            } else {
                self.parser.finish(&mut self.legacy_events);
                self.drain_legacy(out);
            }
        }
        let (rem, rem_ids) = if self.collect_lps {
            self.stop_filter.finish_tracked()
        } else {
            (self.stop_filter.finish(), Vec::new())
        };
        if !rem.is_empty() {
            let logprobs = self.take_entries(&rem_ids);
            out.push(TrackedChatEvent::Content {
                text: rem,
                logprobs,
            });
        }
        self.pending_dec_ids.clear();
        self.pending_lps.clear();
    }

    fn feed_piece(&mut self, piece: &str, out: &mut Vec<TrackedChatEvent>) {
        if self.collect_lps {
            let ids = std::mem::take(&mut self.pending_dec_ids);
            self.parser.push_spanned(piece, ids, |ev| self.events.push(ev));
            self.drain_tracked(out);
            self.retire_logprobs();
        } else {
            self.parser.push(piece, &mut self.legacy_events);
            self.drain_legacy(out);
        }
    }

    /// Drops logprob records of tokens that can no longer be emitted as content: their bytes
    /// were consumed as reasoning or markup, or already delivered. What remains is bounded by
    /// the tokens still buffered by the decoder, parser and stop filter.
    fn retire_logprobs(&mut self) {
        let live = [
            self.pending_dec_ids.first().copied(),
            self.parser.first_pending_token(),
            self.stop_filter.spans.first_id(),
        ]
        .into_iter()
        .flatten()
        .min()
        .unwrap_or(self.next_seq);
        while self.pending_lps.front().is_some_and(|&(seq, _)| seq < live) {
            self.pending_lps.pop_front();
        }
    }

    /// Emits a stop-sequence prefix held back from earlier content before an event of another
    /// channel, so that content keeps its order and is not joined with later content.
    fn flush_held_content(&mut self, out: &mut Vec<TrackedChatEvent>) {
        let (text, ids) = self.stop_filter.flush_held(self.collect_lps);
        if !text.is_empty() {
            let logprobs = self.take_entries(&ids);
            out.push(TrackedChatEvent::Content { text, logprobs });
        }
    }

    /// `flush_held_content` for the path without logprobs.
    fn flush_held_plain(stop_filter: &mut StopFilter, out: &mut Vec<TrackedChatEvent>) {
        let (text, _) = stop_filter.flush_held(false);
        if !text.is_empty() {
            out.push(TrackedChatEvent::Content {
                text,
                logprobs: Vec::new(),
            });
        }
    }

    fn drain_legacy(&mut self, out: &mut Vec<TrackedChatEvent>) {
        for ev in self.legacy_events.drain(..) {
            match ev {
                ParseEvent::Reasoning(r) if !r.is_empty() => {
                    Self::flush_held_plain(&mut self.stop_filter, out);
                    out.push(TrackedChatEvent::Reasoning(r));
                }
                ParseEvent::Content(c) if !c.is_empty() => {
                    let emit = self.stop_filter.push(&c);
                    if !emit.is_empty() {
                        out.push(TrackedChatEvent::Content {
                            text: emit,
                            logprobs: Vec::new(),
                        });
                    }
                    if self.stop_filter.matched() {
                        break;
                    }
                }
                ParseEvent::Reasoning(_) | ParseEvent::Content(_) => {}
                tool => {
                    Self::flush_held_plain(&mut self.stop_filter, out);
                    out.extend(TrackedChatEvent::from_tool_event(tool));
                }
            }
        }
        if self.stop_filter.matched() {
            self.legacy_events.clear();
        }
    }

    fn drain_tracked(&mut self, out: &mut Vec<TrackedChatEvent>) {
        for idx in 0..self.events.len() {
            let tev = std::mem::replace(
                &mut self.events[idx],
                SpannedParseEvent {
                    event: ParseEvent::Reasoning(String::new()),
                    spans: Vec::new(),
                },
            );
            match tev.event {
                ParseEvent::Reasoning(r) if !r.is_empty() => {
                    self.flush_held_content(out);
                    out.push(TrackedChatEvent::Reasoning(r));
                }
                ParseEvent::Content(c) if !c.is_empty() => {
                    let (emit, emit_ids) = self.stop_filter.push_tracked(&c, tev.spans);
                    if !emit.is_empty() {
                        let logprobs = self.take_entries(&emit_ids);
                        out.push(TrackedChatEvent::Content {
                            text: emit,
                            logprobs,
                        });
                    }
                    if self.stop_filter.matched() {
                        break;
                    }
                }
                ParseEvent::Reasoning(_) | ParseEvent::Content(_) => {}
                tool => {
                    self.flush_held_content(out);
                    out.extend(TrackedChatEvent::from_tool_event(tool));
                }
            }
        }
        self.events.clear();
    }

    fn take_entries(&mut self, ids: &[usize]) -> Vec<ChatLogprobEntry> {
        if !self.collect_lps || ids.is_empty() {
            return Vec::new();
        }
        let mut entries = Vec::with_capacity(ids.len());
        for &target in ids {
            while let Some(&(front_id, _)) = self.pending_lps.front() {
                if front_id < target {
                    self.pending_lps.pop_front();
                } else {
                    break;
                }
            }
            if let Some(&(front_id, _)) = self.pending_lps.front()
                && front_id == target
                && let Some((_, lp)) = self.pending_lps.pop_front()
            {
                entries.push(build_chat_logprob_entry(self.tok, &lp));
            }
        }
        entries
    }
}

fn tracked_event_to_sse_chunk(
    ev: TrackedChatEvent,
    req_id: &str,
    created: u64,
    model_name: &str,
    tools: &mut StreamToolCalls,
) -> Option<Value> {
    let delta = match ev {
        TrackedChatEvent::Reasoning(r) if !r.is_empty() => json!({ "reasoning_content": r }),
        TrackedChatEvent::Content { text, logprobs } if !text.is_empty() => {
            return Some(make_chat_sse_chunk(
                req_id,
                created,
                model_name,
                json!({ "content": text }),
                (!logprobs.is_empty()).then_some(logprobs),
                None,
            ));
        }
        TrackedChatEvent::ToolCallStart {
            index,
            id,
            name,
            arguments,
        } => {
            tools.started += 1;
            json!({
                "tool_calls": [{
                    "index": index,
                    "id": id,
                    "type": "function",
                    "function": { "name": name, "arguments": arguments },
                }]
            })
        }
        TrackedChatEvent::ToolCallArgs { index, delta } if !delta.is_empty() => json!({
            "tool_calls": [{ "index": index, "function": { "arguments": delta } }]
        }),
        TrackedChatEvent::ToolCallEnd { complete } => {
            if complete {
                tools.completed += 1;
            } else {
                tools.truncated = true;
            }
            return None;
        }
        _ => return None,
    };
    Some(make_chat_sse_chunk(req_id, created, model_name, delta, None, None))
}

fn absorb_tracked_events(
    events: &mut Vec<TrackedChatEvent>,
    reasoning: &mut String,
    content: &mut String,
    calls: &mut ToolCallAccumulator,
    all_logprobs: &mut Option<Vec<ChatLogprobEntry>>,
) {
    for ev in events.drain(..) {
        match ev {
            TrackedChatEvent::Reasoning(r) => reasoning.push_str(&r),
            TrackedChatEvent::Content { text, logprobs } => {
                content.push_str(&text);
                if let Some(out) = all_logprobs {
                    out.extend(logprobs);
                }
            }
            TrackedChatEvent::ToolCallStart {
                index,
                id,
                name,
                arguments,
            } => {
                calls.start(index, id, name);
                calls.append(index, &arguments);
            }
            TrackedChatEvent::ToolCallArgs { index, delta } => calls.append(index, &delta),
            TrackedChatEvent::ToolCallEnd { complete } => calls.end(complete),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_chat_stream(
    state: Arc<AppState>,
    permit: OwnedSemaphorePermit,
    req_id: String,
    created: u64,
    model_name: String,
    prompt_ids: Vec<u32>,
    #[cfg(feature = "KIMI_VISION")]
    images: Vec<crate::vision::Image>,
    #[cfg(feature = "KIMI_VISION")] mut image_setup: Option<tokio::sync::oneshot::Sender<String>>,
    starts_thinking: bool,
    max_tokens: usize,
    stops: Vec<String>,
    include_usage: bool,
    top_logprobs: Option<usize>,
    tx: mpsc::Sender<Bytes>,
    log: &ReqLog,
) {
    log.single_stream_admitted();
    let prompt_len = prompt_ids.len();
    state.metrics.record_prompt_tokens(prompt_len as u64);
    let role_chunk = make_chat_sse_chunk(
        &req_id,
        created,
        &model_name,
        json!({ "role": "assistant" }),
        None,
        None,
    );
    if !send_sse(&tx, sse_frame(&role_chunk)) {
        drop(permit);
        return;
    }

    let mut pipeline = ChatOutputPipeline::new(
        &state.tokenizer,
        ResponseParser::new(starts_thinking),
        stops,
        top_logprobs.is_some(),
    );
    let mut tool_calls = StreamToolCalls::default();
    let mut generated_local = 0usize;
    let mut sse_aborted = false;

    let result = state.engine.generate_chat(
        &prompt_ids,
        #[cfg(feature = "KIMI_VISION")]
        images,
        #[cfg(feature = "KIMI_VISION")]
        || drop(image_setup.take()),
        max_tokens,
        state.tokenizer.stop_ids(),
        top_logprobs,
        None,
        || tx.is_closed(),
        |d, a| state.metrics.record_spec_step(d, a),
        |step_tokens, step_lps| {
            log.token(step_tokens.len());
            let mut ready = Vec::new();
            for (idx, &tok) in step_tokens.iter().enumerate() {
                generated_local += 1;
                state.metrics.record_generation_tokens(1);
                if !pipeline.push_token(tok, step_lps.get(idx), &mut ready) {
                    break;
                }
            }
            for ev in coalesce_tracked_events(ready) {
                if let Some(chunk) =
                    tracked_event_to_sse_chunk(ev, &req_id, created, &model_name, &mut tool_calls)
                    && !send_sse(&tx, sse_frame(&chunk))
                {
                    sse_aborted = true;
                    return false;
                }
            }
            if pipeline.stop_matched() {
                return false;
            }
            !tx.is_closed()
        },
    );
    // Release the engine admission permit before flushing trailing SSE frames.
    drop(permit);

    #[cfg(feature = "KIMI_VISION")]
    if let Err(e) = &result
        && matches!(e.as_str(), VISION_WORKSPACE_REJECTED | VISION_TRANSFER_REJECTED | VISION_PROJECTION_REJECTED)
        && let Some(setup) = image_setup.take()
    {
        let _ = setup.send(e.clone());
        return;
    }

    if sse_aborted || tx.is_closed() {
        return;
    }

    let mut tail_events = Vec::new();
    pipeline.finish(&mut tail_events);
    for ev in coalesce_tracked_events(tail_events) {
        if let Some(chunk) =
            tracked_event_to_sse_chunk(ev, &req_id, created, &model_name, &mut tool_calls)
            && !send_sse(&tx, sse_frame(&chunk))
        {
            return;
        }
    }

    match result {
        Ok((_engine_tokens, hit_stop, stats)) => {
            let finish_reason = tool_calls.finish_reason(hit_stop || pipeline.stop_matched());
            log.cached(stats.cached_prompt_tokens);
            log.finish(generated_local, finish_reason);
            let done_chunk = json!({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "delta": {},
                    "finish_reason": finish_reason,
                }],
            });
            if !send_sse(&tx, sse_frame(&done_chunk)) {
                return;
            }
            if include_usage {
                let include_spec = stats.steps > 0;
                let usage = make_usage(prompt_len, generated_local, 0, stats, include_spec);
                let usage_chunk = json!({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [],
                    "usage": usage,
                });
                if !send_sse(&tx, sse_frame(&usage_chunk)) {
                    return;
                }
            }
            let _ = send_sse(&tx, Bytes::from_static(b"data: [DONE]\n\n"));
        }
        Err(e) => {
            log.fail(StatusCode::OK);
            let err_chunk = json!({ "error": { "message": e } });
            let _ = send_sse(&tx, sse_frame(&err_chunk));
            let _ = send_sse(&tx, Bytes::from_static(b"data: [DONE]\n\n"));
        }
    }
}

struct ChatResult {
    reasoning: String,
    content: String,
    calls: ToolCallAccumulator,
    logprobs: Option<Vec<ChatLogprobEntry>>,
    completion_tokens: usize,
    cached_tokens: usize,
    hit_stop: bool,
    stats: SpecStats,
}

#[allow(clippy::too_many_arguments)]
async fn run_chat_stream_batched(
    state: Arc<AppState>,
    permit: OwnedSemaphorePermit,
    req_id: String,
    created: u64,
    model_name: String,
    prompt_ids: Vec<u32>,
    #[cfg(feature = "KIMI_VISION")]
    images: Vec<crate::vision::Image>,
    #[cfg(feature = "KIMI_VISION")] mut image_setup: Option<tokio::sync::oneshot::Sender<String>>,
    starts_thinking: bool,
    max_tokens: usize,
    stops: Vec<String>,
    include_usage: bool,
    seed: u64,
    temperature: f32,
    top_p: f32,
    top_logprobs: Option<usize>,
    tx: mpsc::Sender<Bytes>,
    log: Arc<ReqLog>,
) {
    let prompt_len = prompt_ids.len();
    state.metrics.record_prompt_tokens(prompt_len as u64);
    let role_chunk = make_chat_sse_chunk(
        &req_id,
        created,
        &model_name,
        json!({ "role": "assistant" }),
        None,
        None,
    );
    if !send_sse_async(&tx, sse_frame(&role_chunk)).await {
        drop(permit);
        return;
    }

    let cancel = Arc::new(AtomicBool::new(false));
    let _cancel_guard = CancelGuard::new(cancel.clone(), state.clone());
    let mut rx = match state.engine.submit_chat(
        BatchGenParams {
            prompt: prompt_ids,
            max_tokens,
            stop_ids: state.tokenizer.stop_ids().to_vec(),
            seed,
            temperature,
            top_p,
            top_logprobs,
        },
        cancel.clone(),
        #[cfg(feature = "KIMI_VISION")]
        images,
    ) {
        Ok(r) => r,
        Err(e) => {
            drop(permit);
            log.fail(StatusCode::OK);
            let err_chunk = json!({ "error": { "message": e } });
            let _ = send_sse_async(&tx, sse_frame(&err_chunk)).await;
            let _ = send_sse_async(&tx, Bytes::from_static(b"data: [DONE]\n\n")).await;
            return;
        }
    };

    let mut pipeline = ChatOutputPipeline::new(
        &state.tokenizer,
        ResponseParser::new(starts_thinking),
        stops,
        top_logprobs.is_some(),
    );
    let mut tool_calls = StreamToolCalls::default();
    let mut cached_tokens = 0usize;
    let mut final_res: Result<(usize, bool, SpecStats), String> = Err(
        "batch scheduler channel closed unexpectedly before terminal Done event".into(),
    );
    let mut generated_local = 0usize;
    let mut stats_local = SpecStats::default();

    loop {
        let ev = tokio::select! {
            biased;
            _ = tx.closed() => {
                cancel.store(true, Ordering::Release);
                state.engine.notify_cancel();
                drop(rx);
                drop(permit);
                return;
            }
            maybe = rx.recv() => match maybe {
                Some(e) => e,
                None => break,
            }
        };

        log.observe(&ev);
        match ev {
            BatchEvent::Admitted { prefix_hit_tokens, .. } => {
                #[cfg(feature = "KIMI_VISION")]
                drop(image_setup.take());
                cached_tokens = prefix_hit_tokens as usize;
            }
            BatchEvent::Tokens {
                tokens,
                logprobs,
                drafted,
                accepted,
                decode_step,
            } => {
                record_decode_step(&state.metrics, &mut stats_local, decode_step, drafted, accepted);
                let mut ready = Vec::new();
                for (idx, tok) in tokens.into_iter().enumerate() {
                    generated_local += 1;
                    state.metrics.record_generation_tokens(1);
                    if !pipeline.push_token(tok, logprobs.get(idx), &mut ready) {
                        break;
                    }
                }
                for ev in coalesce_tracked_events(ready) {
                    if let Some(chunk) =
                        tracked_event_to_sse_chunk(ev, &req_id, created, &model_name, &mut tool_calls)
                        && !send_sse_async(&tx, sse_frame(&chunk)).await
                    {
                        cancel.store(true, Ordering::Release);
                        state.engine.notify_cancel();
                        drop(rx);
                        drop(permit);
                        return;
                    }
                }
                if pipeline.stop_matched() {
                    cancel.store(true, Ordering::Release);
                    state.engine.notify_cancel();
                    final_res = Ok((generated_local, true, stats_local.clone()));
                    break;
                }
            }
            BatchEvent::Done {
                generated: _engine_gen,
                hit_stop,
                prefix_hit_tokens,
                stats,
            } => {
                cached_tokens = cached_tokens.max(prefix_hit_tokens as usize);
                final_res = Ok((generated_local, hit_stop, stats));
                break;
            }
            BatchEvent::Error(e) => {
                #[cfg(feature = "KIMI_VISION")]
                if matches!(e.as_str(), VISION_WORKSPACE_REJECTED | VISION_TRANSFER_REJECTED | VISION_PROJECTION_REJECTED)
                    && let Some(setup) = image_setup.take()
                {
                    let _ = setup.send(e);
                    return;
                }
                final_res = Err(e);
                break;
            }
        }
    }

    drop(rx);
    drop(permit);
    if tx.is_closed() {
        return;
    }

    let mut tail_events = Vec::new();
    pipeline.finish(&mut tail_events);
    for ev in coalesce_tracked_events(tail_events) {
        if let Some(chunk) =
            tracked_event_to_sse_chunk(ev, &req_id, created, &model_name, &mut tool_calls)
            && !send_sse_async(&tx, sse_frame(&chunk)).await
        {
            return;
        }
    }

    match final_res {
        Ok((completion_tokens, hit_stop, stats)) => {
            let finish_reason = tool_calls.finish_reason(hit_stop || pipeline.stop_matched());
            log.finish(completion_tokens, finish_reason);
            let done_chunk = json!({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "delta": {},
                    "finish_reason": finish_reason,
                }],
            });
            if !send_sse_async(&tx, sse_frame(&done_chunk)).await {
                return;
            }
            if include_usage {
                let include_spec = stats.steps > 0;
                let usage = make_usage(
                    prompt_len,
                    completion_tokens,
                    cached_tokens,
                    stats,
                    include_spec,
                );
                let usage_chunk = json!({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [],
                    "usage": usage,
                });
                if !send_sse_async(&tx, sse_frame(&usage_chunk)).await {
                    return;
                }
            }
            let _ = send_sse_async(&tx, Bytes::from_static(b"data: [DONE]\n\n")).await;
        }
        Err(e) => {
            log.fail(StatusCode::OK);
            let err_chunk = batch_stream_error(&e);
            let _ = send_sse_async(&tx, sse_frame(&err_chunk)).await;
            let _ = send_sse_async(&tx, Bytes::from_static(b"data: [DONE]\n\n")).await;
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_chat_sync_batched(
    state: &AppState,
    prompt_ids: Vec<u32>,
    #[cfg(feature = "KIMI_VISION")]
    images: Vec<crate::vision::Image>,
    starts_thinking: bool,
    max_tokens: usize,
    stops: &[String],
    seed: u64,
    temperature: f32,
    top_p: f32,
    top_logprobs: Option<usize>,
    cancel: Arc<AtomicBool>,
    log: &ReqLog,
) -> Result<ChatResult, String> {
    state.metrics.record_prompt_tokens(prompt_ids.len() as u64);
    let mut rx = state.engine.submit_chat(
        BatchGenParams {
            prompt: prompt_ids,
            max_tokens,
            stop_ids: state.tokenizer.stop_ids().to_vec(),
            seed,
            temperature,
            top_p,
            top_logprobs,
        },
        cancel.clone(),
        #[cfg(feature = "KIMI_VISION")]
        images,
    )?;

    collect_batch_chat_events(
        &state.tokenizer,
        &state.metrics,
        &mut rx,
        starts_thinking,
        stops,
        top_logprobs.is_some(),
        || {
            cancel.store(true, Ordering::Release);
            state.engine.notify_cancel();
        },
        Some(log),
    )
    .await
}

async fn collect_batch_chat_events(
    tokenizer: &KimiTokenizer,
    metrics: &Metrics,
    rx: &mut mpsc::Receiver<BatchEvent>,
    starts_thinking: bool,
    stops: &[String],
    collect_logprobs: bool,
    on_cancel: impl Fn(),
    log: Option<&ReqLog>,
) -> Result<ChatResult, String> {
    let mut pipeline = ChatOutputPipeline::new(
        tokenizer,
        ResponseParser::buffered(starts_thinking, stops),
        stops.to_vec(),
        collect_logprobs,
    );
    let mut events = Vec::new();
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut calls = ToolCallAccumulator::default();
    let mut all_logprobs = collect_logprobs.then(Vec::new);
    let mut generated = 0usize;
    let mut hit_stop = false;
    let mut cached_tokens = 0usize;
    let mut stats = SpecStats::default();
    let mut finished = false;

    while let Some(ev) = rx.recv().await {
        if let Some(log) = log {
            log.observe(&ev);
        }
        match ev {
            BatchEvent::Admitted { prefix_hit_tokens, .. } => {
                cached_tokens = prefix_hit_tokens as usize;
            }
            BatchEvent::Tokens {
                tokens,
                logprobs,
                drafted,
                accepted,
                decode_step,
            } => {
                record_decode_step(metrics, &mut stats, decode_step, drafted, accepted);
                for (idx, tok) in tokens.into_iter().enumerate() {
                    generated += 1;
                    metrics.record_generation_tokens(1);
                    if !pipeline.push_token(tok, logprobs.get(idx), &mut events) {
                        on_cancel();
                        break;
                    }
                }
                absorb_tracked_events(
                    &mut events,
                    &mut reasoning,
                    &mut content,
                    &mut calls,
                    &mut all_logprobs,
                );
                if pipeline.stop_matched() {
                    finished = true;
                    break;
                }
            }
            BatchEvent::Done {
                generated: _engine_gen,
                hit_stop: hs,
                prefix_hit_tokens,
                stats: st,
            } => {
                hit_stop = hs;
                cached_tokens = cached_tokens.max(prefix_hit_tokens as usize);
                stats = st;
                finished = true;
                break;
            }
            BatchEvent::Error(e) => return Err(e),
        }
    }

    if !finished {
        return Err(
            "batch scheduler channel closed unexpectedly before terminal Done event".into(),
        );
    }

    pipeline.finish(&mut events);
    absorb_tracked_events(
        &mut events,
        &mut reasoning,
        &mut content,
        &mut calls,
        &mut all_logprobs,
    );
    Ok(ChatResult {
        reasoning,
        content,
        calls,
        logprobs: all_logprobs,
        completion_tokens: generated,
        cached_tokens,
        hit_stop: hit_stop || pipeline.stop_matched(),
        stats,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_chat_sync(
    state: &AppState,
    prompt_ids: &[u32],
    #[cfg(feature = "KIMI_VISION")]
    images: Vec<crate::vision::Image>,
    starts_thinking: bool,
    max_tokens: usize,
    stops: &[String],
    top_logprobs: Option<usize>,
    forced_tokens: Option<&[u32]>,
    cancel: &AtomicBool,
    log: &ReqLog,
) -> Result<ChatResult, String> {
    log.single_stream_admitted();
    let mut pipeline = ChatOutputPipeline::new(
        &state.tokenizer,
        ResponseParser::buffered(starts_thinking, stops),
        stops.to_vec(),
        top_logprobs.is_some(),
    );
    let mut events = Vec::new();
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut calls = ToolCallAccumulator::default();
    let mut all_logprobs = top_logprobs.map(|_| Vec::new());
    let mut generated_local = 0usize;

    let is_forced = forced_tokens.is_some();
    state.metrics.record_prompt_tokens(prompt_ids.len() as u64);
    let (_engine_gen, hit_stop, stats) = state.engine.generate_chat(
        prompt_ids,
        #[cfg(feature = "KIMI_VISION")]
        images,
        #[cfg(feature = "KIMI_VISION")]
        || {},
        max_tokens,
        state.tokenizer.stop_ids(),
        top_logprobs,
        forced_tokens,
        || cancel.load(Ordering::Acquire),
        |d, a| state.metrics.record_spec_step(d, a),
        |step_tokens, step_lps| {
            log.token(step_tokens.len());
            let mut cont = true;
            for (idx, &tok) in step_tokens.iter().enumerate() {
                generated_local += 1;
                state.metrics.record_generation_tokens(1);
                if is_forced {
                    let (piece, _) = state.tokenizer.token_piece_and_bytes(tok);
                    content.push_str(&piece);
                    if let (Some(dst), Some(lp)) = (all_logprobs.as_mut(), step_lps.get(idx)) {
                        dst.push(build_chat_logprob_entry(&state.tokenizer, lp));
                    }
                } else if !pipeline.push_token(tok, step_lps.get(idx), &mut events) {
                    cont = false;
                    break;
                }
            }
            if !is_forced {
                absorb_tracked_events(
                    &mut events,
                    &mut reasoning,
                    &mut content,
                    &mut calls,
                    &mut all_logprobs,
                );
            }
            cont && !cancel.load(Ordering::Acquire)
        },
    )?;

    if !is_forced {
        pipeline.finish(&mut events);
        absorb_tracked_events(
            &mut events,
            &mut reasoning,
            &mut content,
            &mut calls,
            &mut all_logprobs,
        );
    }
    Ok(ChatResult {
        reasoning,
        content,
        calls,
        logprobs: all_logprobs,
        completion_tokens: generated_local,
        cached_tokens: stats.cached_prompt_tokens,
        hit_stop: hit_stop || pipeline.stop_matched(),
        stats,
    })
}

/// One `text_completion` SSE chunk carrying `text`.
fn text_chunk(
    req_id: &str,
    created: u64,
    model_name: &str,
    text: impl Into<Value>,
    finish_reason: Option<&str>,
) -> Value {
    json!({
        "id": req_id,
        "object": "text_completion",
        "created": created,
        "model": model_name,
        "choices": [{ "index": 0, "text": text.into(), "finish_reason": finish_reason }],
    })
}

async fn handle_completion(
    body: &[u8],
    state: Arc<AppState>,
    in_flight_permit: Option<OwnedSemaphorePermit>,
) -> Response<RespBody> {
    let started = Instant::now();
    let req_id = state.next_id("cmpl");
    let log = ReqLog::new(&req_id, started);
    let (req, stops) = match parse_completion_req(body, &state) {
        Ok(v) => v,
        Err(resp) => return rejected(&log, resp),
    };
    let prompt_text = match req.prompt {
        CompletionPrompt::Text(s) => s,
        CompletionPrompt::List(mut v) => {
            if v.len() > 1 {
                let msg = format!(
                    "batch prompt arrays with {} items are not supported yet; pass a single prompt",
                    v.len()
                );
                return rejected(&log, err_resp(StatusCode::BAD_REQUEST, msg));
            }
            v.pop().unwrap_or_default()
        }
    };
    let max_ctx = state.max_model_len as usize;
    if prompt_text.len() > max_prompt_bytes(max_ctx) {
        let msg = format!("prompt of {} bytes exceeds max_model_len ({max_ctx})", prompt_text.len());
        return rejected(&log, err_resp(StatusCode::BAD_REQUEST, msg));
    }
    let tokenize_started = Instant::now();
    let prompt_ids = match state.tokenizer.encode(&prompt_text) {
        Ok(ids) => ids,
        Err(e) => return rejected(&log, err_resp(StatusCode::INTERNAL_SERVER_ERROR, e)),
    };
    let prompt_len = prompt_ids.len();
    log.prompt(prompt_len, tokenize_started.elapsed(), None);
    if prompt_len == 0 || prompt_len >= max_ctx {
        let msg = if prompt_len == 0 {
            "prompt must not be empty".to_string()
        } else {
            format!("prompt length ({prompt_len} tokens) exceeds max_model_len ({max_ctx})")
        };
        return rejected(&log, err_resp(StatusCode::BAD_REQUEST, msg));
    }
    let max_tokens = req.max_tokens.unwrap_or(256).min(max_ctx - prompt_len);
    let model_name = state.model_id.clone();
    let created = state.created;
    let (seed, temperature, top_p) = req.sampling.resolved();

    if req.stream {
        let include_usage = req.stream_options.include_usage;
        let echo_text = req.echo.then_some(prompt_text);
        let (tx, rx) = mpsc::channel::<Bytes>(SSE_CHANNEL_CAPACITY);
        let st = state.clone();
        if st.engine.supports_batching() {
            tokio::spawn(async move {
                let _in_flight = in_flight_permit;
                let Some(permit) =
                    acquire_infer_permit_or_closed(st.infer_permits.clone(), &tx).await
                else {
                    return;
                };
                let _guard = RequestGuard::start(st.clone());
                st.metrics.record_prompt_tokens(prompt_len as u64);
                if let Some(et) = echo_text
                    && !et.is_empty()
                {
                    let chunk = text_chunk(&req_id, created, &model_name, et, None);
                    if !send_sse_async(&tx, sse_frame(&chunk)).await {
                        drop(permit);
                        return;
                    }
                }
                let cancel = Arc::new(AtomicBool::new(false));
                let _cancel_guard = CancelGuard::new(cancel.clone(), st.clone());
                let mut rx_b = match st.engine.submit_batch(
                    BatchGenParams {
                        prompt: prompt_ids,
                        max_tokens,
                        stop_ids: st.tokenizer.stop_ids().to_vec(),
                        seed,
                        temperature,
                        top_p,
                        top_logprobs: None,
                    },
                    cancel.clone(),
                ) {
                    Ok(r) => r,
                    Err(e) => {
                        drop(permit);
                        log.fail(StatusCode::OK);
                        let _ =
                            send_sse_async(&tx, sse_frame(&json!({ "error": { "message": e } })))
                                .await;
                        let _ = send_sse_async(&tx, Bytes::from_static(b"data: [DONE]\n\n")).await;
                        return;
                    }
                };
                let mut decoder = StreamDecoder::new(&st.tokenizer, false);
                let mut stop_filter = StopFilter::new(stops);
                let mut cached_tokens = 0usize;
                let mut generated_local = 0usize;
                let mut stats_local = SpecStats::default();
                let mut final_res: Result<(usize, bool, SpecStats), String> = Err(
                    "batch scheduler channel closed unexpectedly before terminal Done event".into(),
                );
                loop {
                    let ev = tokio::select! {
                        biased;
                        _ = tx.closed() => {
                            cancel.store(true, Ordering::Release);
                            st.engine.notify_cancel();
                            drop(rx_b);
                            drop(permit);
                            return;
                        }
                        maybe = rx_b.recv() => match maybe {
                            Some(e) => e,
                            None => break,
                        }
                    };
                    log.observe(&ev);
                    match ev {
                        BatchEvent::Admitted { prefix_hit_tokens, .. } => {
                            cached_tokens = prefix_hit_tokens as usize;
                        }
                        BatchEvent::Tokens {
                            tokens,
                            logprobs: _,
                            drafted,
                            accepted,
                            decode_step,
                        } => {
                            record_decode_step(&st.metrics, &mut stats_local, decode_step, drafted, accepted);
                            let mut emit_buf = String::new();
                            for tok in tokens {
                                generated_local += 1;
                                st.metrics.record_generation_tokens(1);
                                let piece = decoder.push(tok);
                                if !piece.is_empty() {
                                    emit_buf.push_str(&stop_filter.push(&piece));
                                    if stop_filter.matched() {
                                        break;
                                    }
                                }
                            }
                            if !emit_buf.is_empty() {
                                let chunk = text_chunk(&req_id, created, &model_name, emit_buf, None);
                                if !send_sse_async(&tx, sse_frame(&chunk)).await {
                                    cancel.store(true, Ordering::Release);
                                    st.engine.notify_cancel();
                                    drop(rx_b);
                                    drop(permit);
                                    return;
                                }
                            }
                            if stop_filter.matched() {
                                cancel.store(true, Ordering::Release);
                                st.engine.notify_cancel();
                                final_res = Ok((generated_local, true, stats_local.clone()));
                                break;
                            }
                        }
                        BatchEvent::Done {
                            generated: _engine_gen,
                            hit_stop,
                            prefix_hit_tokens,
                            stats,
                        } => {
                            cached_tokens = cached_tokens.max(prefix_hit_tokens as usize);
                            final_res = Ok((generated_local, hit_stop, stats));
                            break;
                        }
                        BatchEvent::Error(e) => {
                            final_res = Err(e);
                            break;
                        }
                    }
                }
                drop(rx_b);
                drop(permit);
                if tx.is_closed() {
                    return;
                }
                let tail = decoder.finish();
                if !tail.is_empty() && !stop_filter.matched() {
                    let emit = stop_filter.push(&tail);
                    if !emit.is_empty() {
                        let chunk = text_chunk(&req_id, created, &model_name, emit, None);
                        if !send_sse_async(&tx, sse_frame(&chunk)).await {
                            return;
                        }
                    }
                }
                let rem = stop_filter.finish();
                if !rem.is_empty() {
                    let chunk = text_chunk(&req_id, created, &model_name, rem, None);
                    if !send_sse_async(&tx, sse_frame(&chunk)).await {
                        return;
                    }
                }
                match final_res {
                    Ok((completion_tokens, hit_stop, stats)) => {
                        let finish_reason = if hit_stop || stop_filter.matched() {
                            "stop"
                        } else {
                            "length"
                        };
                        log.finish(completion_tokens, finish_reason);
                        let done = text_chunk(&req_id, created, &model_name, "", Some(finish_reason));
                        if !send_sse_async(&tx, sse_frame(&done)).await {
                            return;
                        }
                        if include_usage {
                            let include_spec = stats.steps > 0;
                            let usage = make_usage(
                                prompt_len,
                                completion_tokens,
                                cached_tokens,
                                stats,
                                include_spec,
                            );
                            let usage_chunk = json!({
                                "id": req_id,
                                "object": "text_completion",
                                "created": created,
                                "model": model_name,
                                "choices": [],
                                "usage": usage,
                            });
                            if !send_sse_async(&tx, sse_frame(&usage_chunk)).await {
                                return;
                            }
                        }
                        let _ = send_sse_async(&tx, Bytes::from_static(b"data: [DONE]\n\n")).await;
                    }
                    Err(e) => {
                        log.fail(StatusCode::OK);
                        let _ = send_sse_async(
                            &tx,
                            sse_frame(&batch_stream_error(&e)),
                        )
                        .await;
                        let _ = send_sse_async(&tx, Bytes::from_static(b"data: [DONE]\n\n")).await;
                    }
                }
            });
        } else {
            tokio::spawn(async move {
                let _in_flight = in_flight_permit;
                let Some(permit) =
                    acquire_infer_permit_or_closed(st.infer_permits.clone(), &tx).await
                else {
                    return;
                };
                let _ = tokio::task::spawn_blocking(move || {
                    log.single_stream_admitted();
                    let _guard = RequestGuard::start(st.clone());
                    st.metrics.record_prompt_tokens(prompt_len as u64);
                    let emit_text = |text: String| -> bool {
                        if text.is_empty() {
                            return true;
                        }
                        let chunk = text_chunk(&req_id, created, &model_name, text, None);
                        send_sse(&tx, sse_frame(&chunk))
                    };
                    if let Some(et) = echo_text
                        && !emit_text(et)
                    {
                        drop(permit);
                        return;
                    }
                    let mut decoder = StreamDecoder::new(&st.tokenizer, false);
                    let mut stop_filter = StopFilter::new(stops);
                    let mut generated_local = 0usize;
                    let mut sse_aborted = false;
                    let result = st.engine.generate_steps(
                        &prompt_ids,
                        max_tokens,
                        st.tokenizer.stop_ids(),
                        || tx.is_closed(),
                        |d, a| st.metrics.record_spec_step(d, a),
                        |step_tokens| {
                            log.token(step_tokens.len());
                            let mut emit_buf = String::new();
                            for &tok in step_tokens {
                                generated_local += 1;
                                st.metrics.record_generation_tokens(1);
                                let piece = decoder.push(tok);
                                if !piece.is_empty() {
                                    emit_buf.push_str(&stop_filter.push(&piece));
                                    if stop_filter.matched() {
                                        break;
                                    }
                                }
                            }
                            if !emit_buf.is_empty() && !emit_text(emit_buf) {
                                sse_aborted = true;
                                return false;
                            }
                            if stop_filter.matched() {
                                return false;
                            }
                            !tx.is_closed()
                        },
                    );
                    drop(permit);
                    if sse_aborted || tx.is_closed() {
                        return;
                    }
                    let tail = decoder.finish();
                    if !tail.is_empty() && !stop_filter.matched() {
                        let emit = stop_filter.push(&tail);
                        if !emit_text(emit) {
                            return;
                        }
                    }
                    let rem = stop_filter.finish();
                    if !emit_text(rem) {
                        return;
                    }
                    match result {
                        Ok((_engine_gen, hit_stop, stats)) => {
                            let finish_reason = if hit_stop || stop_filter.matched() {
                                "stop"
                            } else {
                                "length"
                            };
                            log.cached(stats.cached_prompt_tokens);
                            log.finish(generated_local, finish_reason);
                            let done = text_chunk(&req_id, created, &model_name, "", Some(finish_reason));
                            if !send_sse(&tx, sse_frame(&done)) {
                                return;
                            }
                            if include_usage {
                                let include_spec = stats.steps > 0;
                                let usage =
                                    make_usage(prompt_len, generated_local, 0, stats, include_spec);
                                let usage_chunk = json!({
                                    "id": req_id,
                                    "object": "text_completion",
                                    "created": created,
                                    "model": model_name,
                                    "choices": [],
                                    "usage": usage,
                                });
                                if !send_sse(&tx, sse_frame(&usage_chunk)) {
                                    return;
                                }
                            }
                            let _ = send_sse(&tx, Bytes::from_static(b"data: [DONE]\n\n"));
                        }
                        Err(e) => {
                            log.fail(StatusCode::OK);
                            let _ = send_sse(&tx, sse_frame(&json!({ "error": { "message": e } })));
                            let _ = send_sse(&tx, Bytes::from_static(b"data: [DONE]\n\n"));
                        }
                    }
                })
                .await;
            });
        }
        return sse_response(rx);
    }

    let Ok(permit) = state.infer_permits.clone().acquire_owned().await else {
        return rejected(&log, err_resp(StatusCode::SERVICE_UNAVAILABLE, "server shutting down"));
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let _cancel_guard = CancelGuard::new(cancel.clone(), state.clone());
    let echo = req.echo;
    struct CompletionOut {
        text: String,
        completion_tokens: usize,
        cached_tokens: usize,
        hit_stop: bool,
        stats: SpecStats,
    }
    let res: Result<CompletionOut, String> = if state.engine.supports_batching() {
        let _permit = permit;
        let _guard = RequestGuard::start(state.clone());
        state.metrics.record_prompt_tokens(prompt_len as u64);
        async {
            let mut rx_b = state.engine.submit_batch(
                BatchGenParams {
                    prompt: prompt_ids,
                    max_tokens,
                    stop_ids: state.tokenizer.stop_ids().to_vec(),
                    seed,
                    temperature,
                    top_p,
                    top_logprobs: None,
                },
                cancel.clone(),
            )?;
            let mut decoder = StreamDecoder::new(&state.tokenizer, false);
            let mut out = if echo { prompt_text } else { String::new() };
            let mut stop_filter = StopFilter::new(stops);
            let mut generated = 0usize;
            let mut cached_tokens = 0usize;
            let mut hit_stop = false;
            let mut stats = SpecStats::default();
            let mut finished = false;
            while let Some(ev) = rx_b.recv().await {
                log.observe(&ev);
                match ev {
                    BatchEvent::Admitted { prefix_hit_tokens, .. } => {
                        cached_tokens = prefix_hit_tokens as usize;
                    }
                    BatchEvent::Tokens {
                        tokens,
                        logprobs: _,
                        drafted,
                        accepted,
                        decode_step,
                    } => {
                        record_decode_step(&state.metrics, &mut stats, decode_step, drafted, accepted);
                        for tok in tokens {
                            generated += 1;
                            state.metrics.record_generation_tokens(1);
                            let piece = decoder.push(tok);
                            if !piece.is_empty() {
                                out.push_str(&stop_filter.push(&piece));
                                if stop_filter.matched() {
                                    cancel.store(true, Ordering::Release);
                                    state.engine.notify_cancel();
                                    break;
                                }
                            }
                        }
                        if stop_filter.matched() {
                            finished = true;
                            break;
                        }
                    }
                    BatchEvent::Done {
                        generated: _engine_gen,
                        hit_stop: hs,
                        prefix_hit_tokens,
                        stats: st,
                    } => {
                        hit_stop = hs;
                        cached_tokens = cached_tokens.max(prefix_hit_tokens as usize);
                        stats = st;
                        finished = true;
                        break;
                    }
                    BatchEvent::Error(e) => return Err(e),
                }
            }
            if !finished {
                return Err(
                    "batch scheduler channel closed unexpectedly before terminal Done event".into(),
                );
            }
            let tail = decoder.finish();
            if !tail.is_empty() && !stop_filter.matched() {
                out.push_str(&stop_filter.push(&tail));
            }
            out.push_str(&stop_filter.finish());
            Ok(CompletionOut {
                text: out,
                completion_tokens: generated,
                cached_tokens,
                hit_stop: hit_stop || stop_filter.matched(),
                stats,
            })
        }
        .await
    } else {
        let st = state.clone();
        let log = log.clone();
        match tokio::task::spawn_blocking(move || {
            log.single_stream_admitted();
            let _permit = permit;
            let _guard = RequestGuard::start(st.clone());
            st.metrics.record_prompt_tokens(prompt_len as u64);
            let mut decoder = StreamDecoder::new(&st.tokenizer, false);
            let mut out = if echo { prompt_text } else { String::new() };
            let mut stop_filter = StopFilter::new(stops);
            let mut generated_local = 0usize;
            let (_engine_gen, hit_stop, stats) = st.engine.generate_steps(
                &prompt_ids,
                max_tokens,
                st.tokenizer.stop_ids(),
                || cancel.load(Ordering::Acquire),
                |d, a| st.metrics.record_spec_step(d, a),
                |step_tokens| {
                    log.token(step_tokens.len());
                    for &tok in step_tokens {
                        generated_local += 1;
                        st.metrics.record_generation_tokens(1);
                        let piece = decoder.push(tok);
                        if !piece.is_empty() {
                            out.push_str(&stop_filter.push(&piece));
                            if stop_filter.matched() {
                                return false;
                            }
                        }
                    }
                    !cancel.load(Ordering::Acquire)
                },
            )?;
            let tail = decoder.finish();
            if !tail.is_empty() && !stop_filter.matched() {
                out.push_str(&stop_filter.push(&tail));
            }
            out.push_str(&stop_filter.finish());
            Ok::<_, String>(CompletionOut {
                text: out,
                completion_tokens: generated_local,
                cached_tokens: stats.cached_prompt_tokens,
                hit_stop: hit_stop || stop_filter.matched(),
                stats,
            })
        })
        .await
        {
            Ok(inner) => inner,
            Err(e) => Err(format!("worker failed: {e}")),
        }
    };

    match res {
        Ok(CompletionOut {
            text,
            completion_tokens,
            cached_tokens,
            hit_stop,
            stats,
        }) => {
            let finish_reason = if hit_stop { "stop" } else { "length" };
            log.cached(cached_tokens);
            log.finish(completion_tokens, finish_reason);
            let include_spec = stats.steps > 0;
            let usage = make_usage(
                prompt_len,
                completion_tokens,
                cached_tokens,
                stats,
                include_spec,
            );
            json_resp(
                StatusCode::OK,
                json!({
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "text": text,
                        "finish_reason": finish_reason,
                    }],
                    "usage": usage,
                }),
            )
        }
        Err(e) => rejected(&log, err_resp(engine_error_status(&e), e)),
    }
}

fn find_stop(text: &str, stops: &[String]) -> Option<usize> {
    stops.iter().filter_map(|s| text.find(s.as_str())).min()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_filter_holds_prefix_across_chunks_and_matches_at_eof() {
        let mut f = StopFilter::new(vec!["END!".into(), "STOP".into()]);
        let mut out = String::new();
        for piece in ["hello ", "EN", "D", "!", " trailing"] {
            out.push_str(&f.push(piece));
            assert!(!out.contains("EN"), "leaked stop prefix: {out:?}");
            if f.matched() {
                break;
            }
        }
        out.push_str(&f.finish());
        assert!(f.matched());
        assert_eq!(out, "hello ");

        // Partial stop prefix that never completes flushes cleanly on EOF.
        let mut f2 = StopFilter::new(vec!["END!".into()]);
        let mut out2 = String::new();
        out2.push_str(&f2.push("hi EN"));
        assert_eq!(out2, "hi ");
        out2.push_str(&f2.finish());
        assert!(!f2.matched());
        assert_eq!(out2, "hi EN");

        // Stop completed purely on EOF tail is caught by finish().
        let mut f3 = StopFilter::new(vec!["XYZ".into()]);
        let mut out3 = String::new();
        out3.push_str(&f3.push("abc XY"));
        assert_eq!(out3, "abc ");
        out3.push_str(&f3.push("Z"));
        out3.push_str(&f3.finish());
        assert!(f3.matched());
        assert_eq!(out3, "abc ");
    }

    #[test]
    fn chat_output_pipeline_excludes_reasoning_tools_and_stops_and_preserves_split_utf8() {
        let bl_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 0, "content": "<|open|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
                {"id": 1, "content": "<|close|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
                {"id": 2, "content": "<|sep|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
                {"id": 3, "content": "<|end_of_msg|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
            "model": {
                "type": "WordLevel",
                "unk_token": "<unk>",
                "vocab": {
                    "<|open|>": 0, "<|close|>": 1, "<|sep|>": 2, "<|end_of_msg|>": 3, "<unk>": 4,
                    "plan": 10, "think": 11, "response": 12, "caf": 13,
                    "\u{00C3}": 14, "\u{00A9}": 15, "tools": 16, "call": 17, "ST": 18, "OP": 19
                }
            }
        });
        let tok = KimiTokenizer::from_bytes(&serde_json::to_vec(&bl_json).unwrap()).unwrap();
        // Sequence: reasoning ("plan") -> markup -> visible ("caf", C3, A9) -> held stop prefix ("ST", "OP") -> never emitted.
        let toks = [10u32, 1, 11, 2, 0, 12, 2, 13, 14, 15, 18, 19, 13];
        let mut pipe = ChatOutputPipeline::new(&tok, ResponseParser::new(true), vec!["STOP".into()], true);
        let mut evs = Vec::new();
        for (i, &t) in toks.iter().enumerate() {
            let lp = TokenLogprob {
                token_id: t,
                logprob: -0.1 * (i as f32 + 1.0),
                top_alternatives: vec![(t, -0.1 * (i as f32 + 1.0))],
            };
            if !pipe.push_token(t, Some(&lp), &mut evs) {
                break;
            }
        }
        pipe.finish(&mut evs);
        let mut r = String::new();
        let mut c = String::new();
        let mut calls = ToolCallAccumulator::default();
        let mut out_lps = Some(Vec::new());
        absorb_tracked_events(&mut evs, &mut r, &mut c, &mut calls, &mut out_lps);
        let lps = out_lps.unwrap();

        assert_eq!(r, "plan");
        assert_eq!(c, "café");
        assert_eq!(lps.len(), 3, "only visible tokens (caf, C3, A9) must be emitted");
        assert_eq!(lps[0].token, "caf");
        assert_eq!(lps[0].bytes.as_deref(), Some(b"caf".as_slice()));
        assert_eq!(lps[1].token, "\u{FFFD}");
        assert_eq!(lps[1].bytes.as_deref(), Some(&[0xC3u8][..]));
        assert_eq!(lps[2].token, "\u{FFFD}");
        assert_eq!(lps[2].bytes.as_deref(), Some(&[0xA9u8][..]));
    }

    /// Byte-level tokenizer with XTML markers, a few words and one tool-call header piece.
    fn pipeline_tokenizer() -> KimiTokenizer {
        let added: Vec<Value> = ["<|open|>", "<|close|>", "<|sep|>", "<|end_of_msg|>"]
            .iter()
            .enumerate()
            .map(|(i, c)| {
                json!({"id": i, "content": c, "single_word": false, "lstrip": false,
                       "rstrip": false, "normalized": false, "special": i == 3})
            })
            .collect();
        let tok_json = json!({
            "version": "1.0", "truncation": null, "padding": null, "added_tokens": added,
            "normalizer": null,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
            "model": {"type": "WordLevel", "unk_token": "<unk>", "vocab": {
                "<|open|>": 0, "<|close|>": 1, "<|sep|>": 2, "<|end_of_msg|>": 3, "<unk>": 4,
                "plan": 10, "think": 11, "response": 12, "caf": 13, "tools": 16, "call": 17,
                "ST": 18, "OP": 19, "\u{0120}tool=\"f\"\u{0120}index=\"1\"": 20
            }}
        });
        KimiTokenizer::from_bytes(&serde_json::to_vec(&tok_json).unwrap()).unwrap()
    }

    /// Token ids of a reply that closes its response with `ST`, makes one tool call, then
    /// continues with `OP` caf.
    const CONTENT_TOOL_CONTENT: [u32; 30] = [
        10, 1, 11, 2, // plan </think>
        0, 12, 2, 13, 18, 1, 12, 2, // <response> caf ST </response>
        0, 16, 2, 0, 17, 20, 2, 1, 17, 2, 1, 16, 2, // tools: call f, closed
        0, 12, 2, 19, 13, // <response> OP caf
    ];

    fn logprob_for(i: usize, t: u32) -> TokenLogprob {
        TokenLogprob {
            token_id: t,
            logprob: -0.01 * (i as f32 + 1.0),
            top_alternatives: vec![(t, -0.01 * (i as f32 + 1.0))],
        }
    }

    #[test]
    fn disabled_thinking_emits_an_sse_content_delta_on_the_first_plain_token() {
        let tok = pipeline_tokenizer();
        for collect_lps in [false, true] {
            let mut pipe = ChatOutputPipeline::new(&tok, ResponseParser::new(false), vec![], collect_lps);
            let mut events = Vec::new();
            assert!(pipe.push_token(10, Some(&logprob_for(0, 10)), &mut events));
            assert_eq!(events.len(), 1);
            let chunk = tracked_event_to_sse_chunk(
                events.pop().unwrap(), "id", 0, "kimi", &mut StreamToolCalls::default(),
            ).unwrap();
            assert_eq!(chunk["choices"][0]["delta"], json!({ "content": "plan" }));
        }
    }

    #[test]
    fn held_stop_prefix_does_not_join_content_across_a_tool_call_or_reasoning() {
        let tok = pipeline_tokenizer();
        for lps in [false, true] {
            let mut pipe = ChatOutputPipeline::new(&tok, ResponseParser::new(true), vec!["STOP".into()], lps);
            let mut evs = Vec::new();
            for (i, &t) in CONTENT_TOOL_CONTENT.iter().enumerate() {
                assert!(pipe.push_token(t, Some(&logprob_for(i, t)), &mut evs), "lps={lps}");
            }
            pipe.finish(&mut evs);
            assert!(!pipe.stop_matched(), "lps={lps}");
            // The held `ST` is emitted before the tool call, not merged with the later `OP`.
            let order: Vec<&str> = evs
                .iter()
                .map(|e| match e {
                    TrackedChatEvent::Reasoning(_) => "r",
                    TrackedChatEvent::Content { .. } => "c",
                    _ => "t",
                })
                .collect();
            let first_tool = order.iter().position(|k| *k == "t").unwrap();
            let (mut r, mut c, mut calls, mut out_lps) =
                (String::new(), String::new(), ToolCallAccumulator::default(), Some(Vec::new()));
            let before_tool: String = evs[..first_tool]
                .iter()
                .filter_map(|e| match e {
                    TrackedChatEvent::Content { text, .. } => Some(text.as_str()),
                    _ => None,
                })
                .collect();
            assert_eq!(before_tool, "cafST", "lps={lps}");
            absorb_tracked_events(&mut evs, &mut r, &mut c, &mut calls, &mut out_lps);
            assert_eq!((r.as_str(), c.as_str()), ("plan", "cafSTOPcaf"), "lps={lps}");
            assert_eq!(calls.into_calls().len(), 1);
            if lps {
                let toks: Vec<String> = out_lps.unwrap().into_iter().map(|e| e.token).collect();
                assert_eq!(toks, ["caf", "ST", "OP", "caf"]);
            }
        }

        // The same holds across a reasoning span, and a stop inside one channel still matches.
        let toks = [13u32, 18, 0, 11, 2, 10, 1, 11, 2, 0, 12, 2, 19, 13];
        let mut pipe = ChatOutputPipeline::new(&tok, ResponseParser::new(false), vec!["STOP".into()], false);
        let mut evs = Vec::new();
        for &t in &toks {
            pipe.push_token(t, None, &mut evs);
        }
        pipe.finish(&mut evs);
        let (mut r, mut c, mut calls, mut none) =
            (String::new(), String::new(), ToolCallAccumulator::default(), None);
        absorb_tracked_events(&mut evs, &mut r, &mut c, &mut calls, &mut none);
        assert_eq!((r.as_str(), c.as_str(), pipe.stop_matched()), ("plan", "cafSTOPcaf", false));
        let mut pipe = ChatOutputPipeline::new(&tok, ResponseParser::new(false), vec!["STOP".into()], false);
        let mut evs = Vec::new();
        for &t in &[13u32, 18, 19, 13] {
            if !pipe.push_token(t, None, &mut evs) {
                break;
            }
        }
        assert!(pipe.stop_matched());
    }

    #[test]
    fn logprob_records_of_reasoning_and_markup_are_retired_while_streaming() {
        let tok = pipeline_tokenizer();
        let reasoning_tokens = 5000usize;
        let mut toks: Vec<u32> = vec![10; reasoning_tokens];
        toks.extend_from_slice(&CONTENT_TOOL_CONTENT[1..]);
        let mut pipe = ChatOutputPipeline::new(&tok, ResponseParser::new(true), Vec::new(), true);
        let mut evs = Vec::new();
        let mut max_pending = 0usize;
        for (i, &t) in toks.iter().enumerate() {
            assert!(pipe.push_token(t, Some(&logprob_for(i, t)), &mut evs));
            max_pending = max_pending.max(pipe.pending_lps.len());
        }
        pipe.finish(&mut evs);
        assert!(max_pending <= 4, "records retained: {max_pending}");

        let (mut r, mut c, mut calls, mut out_lps) =
            (String::new(), String::new(), ToolCallAccumulator::default(), Some(Vec::new()));
        absorb_tracked_events(&mut evs, &mut r, &mut c, &mut calls, &mut out_lps);
        assert_eq!(r.len(), 4 * reasoning_tokens);
        assert_eq!(c, "cafSTOPcaf");
        // Content logprobs are exactly the records of the visible content tokens, in order.
        let content_at: Vec<usize> = toks
            .iter()
            .enumerate()
            .filter(|&(i, &t)| i >= reasoning_tokens && [13u32, 18, 19].contains(&t))
            .map(|(i, _)| i)
            .collect();
        let got = out_lps.unwrap();
        assert_eq!(got.len(), content_at.len());
        for (entry, &i) in got.iter().zip(&content_at) {
            let want = build_chat_logprob_entry(&tok, &logprob_for(i, toks[i]));
            assert_eq!(serde_json::to_value(entry).unwrap(), serde_json::to_value(&want).unwrap());
        }
    }

    #[test]
    fn request_log_line_reports_cache_use_and_timings() {
        let started = Instant::now() - Duration::from_millis(50);
        let log = ReqLog::new("chatcmpl-7", started);
        log.prompt(1000, Duration::from_millis(3), None);
        log.observe(&BatchEvent::Admitted {
            prefix_hit_tokens: 768,
            active: 2,
        });
        for n in [1usize, 3] {
            log.observe(&BatchEvent::Tokens {
                tokens: vec![1; n],
                logprobs: vec![],
                drafted: 0,
                accepted: 0,
                decode_step: false,
            });
        }
        let line = log.line(Some(40));
        assert!(line.starts_with("REQ id=chatcmpl-7 prompt=1000 cached=768 fresh=232 expected_fresh=40 completion=4 render_tokenize_ms=3.0 ttft_ms="), "{line}");
        assert!(line.ends_with(" finish=aborted status=200 active=2"), "{line}");
        let ttft: f64 = line.split(" ttft_ms=").nth(1).unwrap().split(' ').next().unwrap().parse().unwrap();
        assert!(ttft >= 50.0, "{line}");
        log.finish(3, "tool_calls");
        assert!(log.line(None).contains(" completion=3 ") && log.line(None).contains(" finish=tool_calls "));
        // A failure after admission is an error and keeps the tokens counted so far.
        log.fail(StatusCode::OK);
        assert!(log.line(None).contains(" completion=3 ") && log.line(None).contains(" finish=error status=200 "));

        // Turned away before admission: the HTTP status, nothing unknown made up.
        let log = ReqLog::new("cmpl-1", Instant::now());
        log.fail(StatusCode::BAD_REQUEST);
        let line = log.line(None);
        assert!(line.contains(" prompt=0 ") && line.contains(" expected_fresh=na "), "{line}");
        assert!(line.contains(" render_tokenize_ms=na ttft_ms=na "), "{line}");
        assert!(line.ends_with(" finish=rejected status=400 active=na"), "{line}");
        let log = ReqLog::new("cmpl-2", Instant::now());
        log.single_stream_admitted();
        assert!(log.line(None).ends_with(" active=1"));
    }

    #[test]
    fn expected_fresh_counts_only_a_short_new_turn() {
        assert!(countable_new_turn("<|open|>message role=\"user\"<|sep|>more"));
        assert!(!countable_new_turn(""));
        assert!(countable_new_turn(&"x".repeat(EXPECTED_FRESH_MAX_BYTES)));
        assert!(!countable_new_turn(&"x".repeat(EXPECTED_FRESH_MAX_BYTES + 1)));
    }

    #[test]
    fn effective_max_model_len_caps_per_request_context_independently_of_kv_pool() {
        assert_eq!(resolve_effective_max_model_len(131_072, 2_097_152), 131_072);
        assert_eq!(resolve_effective_max_model_len(524_288, 262_144), 262_144);
        assert_eq!(resolve_effective_max_model_len(131_072, 0), 131_072);
        assert_eq!(resolve_effective_max_model_len(0, 1_048_576), 1_048_576);
    }

    #[test]
    fn absent_seed_is_fresh_per_sampled_request_and_explicit_seed_is_kept() {
        let sampled = SamplingParams {
            temperature: Some(0.7),
            ..Default::default()
        };
        let seeds: std::collections::HashSet<u64> =
            (0..256).map(|_| sampled.resolved().0).collect();
        assert_eq!(seeds.len(), 256, "an absent seed must differ between requests");
        for s in [0i64, 1, 42, -1] {
            let p = SamplingParams {
                seed: Some(s),
                ..sampled
            };
            assert_eq!(p.resolved(), (s as u64, 0.7f32, 1.0f32));
        }
        let greedy = [
            SamplingParams::default(),
            SamplingParams {
                temperature: Some(0.0),
                ..Default::default()
            },
            SamplingParams {
                temperature: Some(0.7),
                top_k: Some(1),
                ..Default::default()
            },
        ];
        for p in greedy {
            assert_eq!(p.resolved(), (0, 0.0f32, 1.0f32));
        }
        // Single-stream serving reports no T>0 support: sampled requests are rejected.
        let err = sampled.validate(false).unwrap_err();
        assert!(err.contains("temperature=0.7"), "{err}");
    }

    #[test]
    fn stop_sequences_are_limited_in_count_and_length() {
        let many = |n: usize, len: usize| StopSpec::Many(vec!["s".repeat(len); n]);
        assert_eq!(
            many(MAX_STOP_SEQUENCES, MAX_STOP_SEQUENCE_BYTES)
                .into_vec()
                .unwrap()
                .len(),
            MAX_STOP_SEQUENCES
        );
        assert!(many(MAX_STOP_SEQUENCES + 1, 1).into_vec().is_err());
        assert!(many(1, MAX_STOP_SEQUENCE_BYTES + 1).into_vec().is_err());
        assert!(
            StopSpec::One("s".repeat(MAX_STOP_SEQUENCE_BYTES + 1))
                .into_vec()
                .is_err()
        );
        assert_eq!(StopSpec::One(String::new()).into_vec().unwrap(), Vec::<String>::new());
        assert_eq!(
            StopSpec::Many(vec![String::new(), "x".into()]).into_vec().unwrap(),
            ["x"]
        );
    }

    #[test]
    fn sampling_params_validate_bounds_and_non_finite_values() {
        for t in [0.0, 0.7, 2.0] {
            let p = SamplingParams {
                temperature: Some(t),
                top_p: Some(1.0),
                ..Default::default()
            };
            assert!(p.validate(true).is_ok(), "temperature={t} should be valid");
        }
        for t in [-0.01, 2.01, 10.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e-50] {
            let p = SamplingParams {
                temperature: Some(t),
                ..Default::default()
            };
            assert!(p.validate(true).is_err(), "temperature={t} must be rejected");
        }
        for tp in [0.0, -0.5, 1.0001, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e-50] {
            let p = SamplingParams {
                temperature: Some(0.0),
                top_p: Some(tp),
                ..Default::default()
            };
            assert!(p.validate(true).is_err(), "top_p={tp} must be rejected");
        }
    }

    #[tokio::test]
    async fn err_resp_classifies_http_error_types() {
        assert_eq!(engine_error_status(KV_CAP_REJECTED), StatusCode::SERVICE_UNAVAILABLE);
        #[cfg(feature = "KIMI_VISION")]
        assert_eq!(engine_error_status(VISION_WORKSPACE_REJECTED), StatusCode::SERVICE_UNAVAILABLE);
        for (status, expected_type) in [
            (StatusCode::BAD_REQUEST, "invalid_request_error"),
            (StatusCode::TOO_MANY_REQUESTS, "rate_limit_error"),
            (StatusCode::SERVICE_UNAVAILABLE, "overloaded"),
            (StatusCode::INTERNAL_SERVER_ERROR, "server_error"),
        ] {
            let resp = err_resp(status, "boom");
            assert_eq!(resp.status(), status);
            let bytes = resp.into_body().collect().await.unwrap().to_bytes();
            let v: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(v["error"]["type"], expected_type);
            assert_eq!(v["error"]["message"], "boom");
        }
    }

    #[tokio::test]
    async fn batched_chat_requires_explicit_terminal_done_event() {
        let tok_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "unk_token": "<unk>",
                "vocab": { "<unk>": 0, "hello": 1 }
            }
        });
        let tok = KimiTokenizer::from_bytes(&serde_json::to_vec(&tok_json).unwrap()).unwrap();
        let metrics = Metrics::new(1024);

        // Channel closes after partial tokens WITHOUT terminal Done -> must return Err (500).
        let (tx, mut rx) = mpsc::channel(4);
        tx.send(BatchEvent::Tokens {
            tokens: vec![1],
            logprobs: vec![],
            drafted: 0,
            accepted: 0,
            decode_step: false,
        })
        .await
        .unwrap();
        drop(tx);
        let res = collect_batch_chat_events(&tok, &metrics, &mut rx, false, &[], false, || {}, None).await;
        assert!(res.is_err(), "truncated channel without Done must error");

        // Channel sends explicit Done -> succeeds.
        let (tx2, mut rx2) = mpsc::channel(4);
        tx2.send(BatchEvent::Tokens {
            tokens: vec![1],
            logprobs: vec![],
            drafted: 0,
            accepted: 0,
            decode_step: false,
        })
        .await
        .unwrap();
        tx2.send(BatchEvent::Done {
            generated: 1,
            hit_stop: true,
            prefix_hit_tokens: 0,
            stats: SpecStats::default(),
        })
        .await
        .unwrap();
        drop(tx2);
        let ok = collect_batch_chat_events(&tok, &metrics, &mut rx2, false, &[], false, || {}, None)
            .await
            .unwrap();
        assert_eq!(ok.content, "hello");
        assert!(ok.hit_stop);
    }

    #[tokio::test]
    async fn step_metrics_count_the_same_decode_steps_as_usage() {
        let tok = pipeline_tokenizer();
        let metrics = Metrics::new(1024);
        let (tx, mut rx) = mpsc::channel(8);
        let mut done_stats = SpecStats::default();
        // Prefill token, a drafted step, a root-only step, a drafted step.
        for (tokens, drafted, accepted, decode_step) in [
            (vec![13u32], 0u64, 0u64, false),
            (vec![13, 13, 13], 4, 2, true),
            (vec![13], 0, 0, true),
            (vec![13, 13], 2, 1, true),
        ] {
            if decode_step {
                done_stats.record(drafted, accepted);
            }
            tx.send(BatchEvent::Tokens {
                tokens,
                logprobs: vec![],
                drafted,
                accepted,
                decode_step,
            })
            .await
            .unwrap();
        }
        tx.send(BatchEvent::Done {
            generated: 7,
            hit_stop: true,
            prefix_hit_tokens: 0,
            stats: done_stats,
        })
        .await
        .unwrap();
        let res = collect_batch_chat_events(&tok, &metrics, &mut rx, false, &[], false, || {}, None)
            .await
            .unwrap();
        let usage = serde_json::to_value(make_usage(10, res.completion_tokens, 0, res.stats, true)).unwrap();
        assert_eq!(usage["step_stats"], json!({"steps": 3, "draft_tokens": 6, "accepted_tokens": 3}));
        let prom = metrics.render_prometheus();
        for line in [
            "tessera:spec_verify_steps_total 3",
            "tessera:spec_draft_tokens_total 6",
            "tessera:spec_accepted_tokens_total 3",
        ] {
            assert!(prom.contains(line), "missing {line}:\n{prom}");
        }
        // Without drafting, usage still reports the decode steps but no `speculative` block.
        let mut plain = SpecStats::default();
        plain.record(0, 0);
        let usage = serde_json::to_value(make_usage(10, 2, 0, plain, true)).unwrap();
        assert_eq!(usage["step_stats"]["steps"], 1);
        assert!(usage.get("speculative").is_none());
    }

    #[tokio::test]
    async fn sse_worker_permit_wait_aborts_immediately_on_client_disconnect() {
        let permits = Arc::new(Semaphore::new(0));
        let (tx, rx) = mpsc::channel::<Bytes>(1);
        drop(rx);
        let acquired = tokio::time::timeout(
            Duration::from_millis(200),
            acquire_infer_permit_or_closed(permits, &tx),
        )
        .await
        .expect("should wake immediately when SSE receiver is dropped");
        assert!(acquired.is_none());
    }

    #[test]
    fn health_generate_timeout_parsing_defaults_and_clamps() {
        let ms = |q: &str| parse_health_timeout(q).map(|d| d.as_millis() as u64);
        assert_eq!(ms(""), Ok(HEALTH_GENERATE_DEFAULT_TIMEOUT_MS));
        assert_eq!(ms("other=1"), Ok(HEALTH_GENERATE_DEFAULT_TIMEOUT_MS));
        assert_eq!(ms("timeout_ms=2500"), Ok(2500));
        assert_eq!(ms("a=b&timeout_ms=0"), Ok(HEALTH_GENERATE_MIN_TIMEOUT_MS));
        assert_eq!(ms("timeout_ms=999999999"), Ok(HEALTH_GENERATE_MAX_TIMEOUT_MS));
        assert!(ms("timeout_ms=-5").is_err());
        assert!(ms("timeout_ms=").is_err());
        assert!(ms("timeout_ms=1.5").is_err());
        assert_eq!(
            split_target("/health_generate?timeout_ms=5"),
            ("/health_generate", "timeout_ms=5")
        );
        assert!(is_probe_route(&Method::GET, "/health_generate"));
        assert!(!is_probe_route(&Method::POST, "/health_generate"));
    }

    #[test]
    fn tool_call_events_coalesce_and_map_to_openai_sse_deltas() {
        let evs = coalesce_tracked_events(vec![
            TrackedChatEvent::Content {
                text: "Hi".into(),
                logprobs: Vec::new(),
            },
            TrackedChatEvent::ToolCallStart {
                index: 0,
                id: "call_1".into(),
                name: "f".into(),
                arguments: String::new(),
            },
            TrackedChatEvent::ToolCallArgs {
                index: 0,
                delta: "{\"a\":".into(),
            },
            TrackedChatEvent::ToolCallArgs {
                index: 0,
                delta: "1}".into(),
            },
            TrackedChatEvent::ToolCallEnd { complete: true },
            TrackedChatEvent::ToolCallStart {
                index: 1,
                id: "call_2".into(),
                name: "g".into(),
                arguments: String::new(),
            },
            TrackedChatEvent::ToolCallArgs {
                index: 1,
                delta: "{\"b\"".into(),
            },
        ]);
        assert_eq!(evs.len(), 4, "args merge into the preceding header of the same call");

        let mut tools = StreamToolCalls::default();
        let chunks: Vec<Value> = evs
            .into_iter()
            .filter_map(|ev| tracked_event_to_sse_chunk(ev, "id", 0, "m", &mut tools))
            .collect();
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0]["choices"][0]["delta"]["content"], "Hi");
        assert_eq!(
            chunks[1]["choices"][0]["delta"]["tool_calls"],
            json!([{"index": 0, "id": "call_1", "type": "function",
                    "function": {"name": "f", "arguments": "{\"a\":1}"}}])
        );
        assert_eq!(
            chunks[2]["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"],
            "{\"b\""
        );
        assert!(tools.incomplete(), "call 2 never closed");
        assert_eq!(tools.finish_reason(true), "stop");
        assert_eq!(tools.finish_reason(false), "length");

        // A call cut inside its header emits only an incomplete end marker: no SSE delta, but
        // the stream is flagged truncated so `finish_reason` is not `tool_calls`.
        let mut tools = StreamToolCalls::default();
        for ev in [
            TrackedChatEvent::ToolCallStart {
                index: 0,
                id: "call_1".into(),
                name: "f".into(),
                arguments: "{}".into(),
            },
            TrackedChatEvent::ToolCallEnd { complete: true },
        ] {
            let _ = tracked_event_to_sse_chunk(ev, "id", 0, "m", &mut tools);
        }
        assert_eq!(tools.finish_reason(false), "tool_calls");
        assert!(
            tracked_event_to_sse_chunk(
                TrackedChatEvent::ToolCallEnd { complete: false },
                "id",
                0,
                "m",
                &mut tools
            )
            .is_none()
        );
        assert!(tools.incomplete());
        assert_eq!(tools.finish_reason(false), "length");

        // A bare argument delta carries only `index` + `function.arguments`.
        let mut tools = StreamToolCalls::default();
        let chunk = tracked_event_to_sse_chunk(
            TrackedChatEvent::ToolCallArgs {
                index: 3,
                delta: "x".into(),
            },
            "id",
            0,
            "m",
            &mut tools,
        )
        .unwrap();
        assert_eq!(
            chunk["choices"][0]["delta"],
            json!({"tool_calls": [{"index": 3, "function": {"arguments": "x"}}]})
        );
    }

    #[test]
    fn chat_finish_reason_requires_every_tool_call_to_complete() {
        assert_eq!(chat_finish_reason(true, false, false), "tool_calls");
        assert_eq!(chat_finish_reason(true, false, true), "tool_calls");
        assert_eq!(chat_finish_reason(true, true, false), "length");
        assert_eq!(chat_finish_reason(false, false, true), "stop");
        assert_eq!(chat_finish_reason(false, false, false), "length");
    }
}
