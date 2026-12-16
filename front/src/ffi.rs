use crate::tokenizer::{IncrementalTokenize, KimiTokenizer};
use serde::Serialize;
use std::collections::VecDeque;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, TryLockError};
use std::time::{Duration, Instant};
use tokio::sync::mpsc as tokio_mpsc;

pub const KIMI_MAX_DECODE_M: usize = 16;
pub const KIMI_BATCH_ABI_VERSION: u32 = 1;
pub const KIMI_BATCH_MAX_CONCURRENCY: usize = 16;
pub const KIMI_BATCH_MAX_STEP_TOKENS: usize = 16;
pub const KIMI_MAX_TOP_LOGPROBS: usize = 20;

pub const KIMI_BATCH_ERR_ADMISSION: i32 = -10;
pub const KIMI_BATCH_ERR_NOT_FOUND: i32 = -11;
/// A rank could not allocate host memory for one request; every rank rejected it before creating
/// any state, so the engine stays healthy.
pub const KIMI_BATCH_ERR_HOST_OOM: i32 = -13;
const KIMI_BATCH_ERR_PREFIX_WAIT: i32 = -14;
/// The request's lifetime KV budget cannot be guaranteed (engine run with the KV admission cap); the
/// request is refused on every rank before any state is created.
pub const KIMI_BATCH_ERR_KV_CAP: i32 = -15;
#[cfg(feature = "KIMI_VISION")]
const KIMI_BATCH_ERR_VISION_WORKSPACE: i32 = -16;
#[cfg(feature = "KIMI_VISION")]
pub(crate) const VISION_WORKSPACE_REJECTED: &str =
    "engine could not allocate the vision workspace; retry later";
#[cfg(feature = "KIMI_VISION")]
pub(crate) const VISION_PROJECTION_REJECTED: &str = "image projection failed; retry later";
#[cfg(feature = "KIMI_VISION")]
pub(crate) const VISION_TRANSFER_REJECTED: &str =
    "image patch transfer to the vision tower failed; retry later";

#[cfg(feature = "KIMI_VISION")]
fn vision_rejection(rc: i32) -> Option<&'static str> {
    const KIMI_BATCH_ERR_VISION_TRANSFER: i32 = -17;
    const KIMI_BATCH_ERR_VISION_PROJECTION: i32 = -18;
    match rc {
        KIMI_BATCH_ERR_VISION_WORKSPACE => Some(VISION_WORKSPACE_REJECTED),
        KIMI_BATCH_ERR_VISION_PROJECTION => Some(VISION_PROJECTION_REJECTED),
        KIMI_BATCH_ERR_VISION_TRANSFER => Some(VISION_TRANSFER_REJECTED),
        _ => None,
    }
}

pub const KV_CAP_REJECTED: &str = "insufficient KV capacity for this prompt and output budget";
/// Error text for a request rejected with `KIMI_BATCH_ERR_HOST_OOM` (HTTP 503).
pub const HOST_OOM_REJECTED: &str =
    "engine could not allocate host memory for this request; retry later";
/// Error text for a request ended because the engine kept rejecting batch steps for lack of
/// capacity before it produced any token (HTTP 503).
pub const CAPACITY_REJECTED: &str =
    "engine has no capacity to continue this request; retry later";
/// Consecutive rejected batch steps, with no sequence released in between, after which one
/// active sequence is ended to free capacity for the others.
const STEP_REJECT_LIMIT: u32 = 5;
pub const KIMI_BATCH_RES_PREFILLING: u32 = 1 << 0;
pub const KIMI_BATCH_RES_FINISHED: u32 = 1 << 1;
pub const KIMI_BATCH_RES_PREFIX_HIT: u32 = 1 << 2;

const BATCH_EVENT_CHANNEL_CAPACITY: usize = 256;
/// How often an idle scheduler retries terminal events that found their channel full.
const UNDELIVERED_DONE_RETRY: std::time::Duration = std::time::Duration::from_millis(2);

/// Shared atomic counters updated when the native engine checks a request's prefix.
#[derive(Default)]
pub struct PrefixCacheCounters {
    pub queries_total: AtomicU64,
    pub hits_total: AtomicU64,
    pub tokens_total: AtomicU64,
}

impl PrefixCacheCounters {
    pub fn record_acquire(&self, hit_tokens: u64) {
        self.queries_total.fetch_add(1, Ordering::Relaxed);
        if hit_tokens > 0 {
            self.hits_total.fetch_add(1, Ordering::Relaxed);
            self.tokens_total.fetch_add(hit_tokens, Ordering::Relaxed);
        }
    }
}

/// Rank-0 decode counters published by the worker after successful steps.
#[derive(Default)]
pub struct GraphCacheCounters {
    pub c1_captures: AtomicU64,
    pub c1_replays: AtomicU64,
    pub batch_captures: AtomicU64,
    pub batch_replays: AtomicU64,
    pub wide_copy_active: AtomicBool,
    pub wide_copy: [AtomicU64; 10],
    pub dynk_steps: [AtomicU64; 6],
}

impl GraphCacheCounters {
    fn record_wide_copy(&self, engine: &HandleGuard) {
        if let Some(read) = engine.lib.wide_copy_histogram {
            let mut buckets = [0; 10];
            // Safety: the worker owns the engine and supplies ten writable counters.
            if unsafe { read(engine.handle, buckets.as_mut_ptr()) } == 0 {
                for (counter, value) in self.wide_copy.iter().zip(buckets) {
                    counter.store(value, Ordering::Relaxed);
                }
                self.wide_copy_active.store(true, Ordering::Release);
            }
        }
    }

    fn record_dynk(&self, engine: &HandleGuard) {
        if let Some(read) = engine.lib.dynk_histogram {
            let mut buckets = [0; 6];
            // Safety: the worker owns the engine and supplies six writable counters.
            if unsafe { read(engine.handle, buckets.as_mut_ptr()) } == 0 {
                for (counter, value) in self.dynk_steps.iter().zip(buckets) {
                    counter.store(value, Ordering::Relaxed);
                }
            }
        }
    }

    pub fn record(&self, stats: &[u64; 4]) {
        self.c1_captures.store(stats[0], Ordering::Relaxed);
        self.c1_replays.store(stats[1], Ordering::Relaxed);
        self.batch_captures.store(stats[2], Ordering::Relaxed);
        self.batch_replays.store(stats[3], Ordering::Relaxed);
    }
}

#[repr(C)]
pub struct KimiFastHandle {
    _opaque: [u8; 0],
}

#[repr(C)]
pub struct KimiFastConfig {
    pub rank: u32,
    pub world_size: u32,
    pub max_context: u32,
    pub max_batch_rows: u32,
    pub enable_ec_mxfp8: u32,
    pub enable_dspark: u32,
    pub enable_l2_prefetch: u32,
    pub pack_path: *const c_char,
    pub rdma_devs: *const c_char,
    pub peers: *const c_char,
}

/// Versioned options for `kimi_fast_init_v2` (`include/kimi_fast.h::KimiFastInitOptions`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KimiFastInitOptions {
    pub struct_size: u32,
    pub enable_turbo: u32,
    pub kv_admission_cap: u32,
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct KimiStepState {
    pub active_rows: u32,
    pub seq_id: u32,
    pub kv_len: u32,
    pub step_seq: u32,
    pub tokens: [u32; KIMI_MAX_DECODE_M],
    pub positions: [u32; KIMI_MAX_DECODE_M],
    pub tree_parent: [i32; KIMI_MAX_DECODE_M],
    pub ancestor_mask: [u32; KIMI_MAX_DECODE_M],
    pub accepted_path: [u32; KIMI_MAX_DECODE_M],
    pub accepted_count: u32,
    pub bonus_token: u32,
    pub dspark_branches: u32,
    pub flags: u32,
    pub kv_block_table_ptr: u64,
    pub rdma_ctl_ptr: u64,
}

impl Default for KimiStepState {
    fn default() -> Self {
        Self {
            active_rows: 1,
            seq_id: 0,
            kv_len: 0,
            step_seq: 0,
            tokens: [0; KIMI_MAX_DECODE_M],
            positions: [0; KIMI_MAX_DECODE_M],
            tree_parent: [-1; KIMI_MAX_DECODE_M],
            ancestor_mask: [0; KIMI_MAX_DECODE_M],
            accepted_path: [0; KIMI_MAX_DECODE_M],
            accepted_count: 0,
            bonus_token: 0,
            dspark_branches: 1,
            flags: 1,
            kv_block_table_ptr: 0,
            rdma_ctl_ptr: 0,
        }
    }
}

/// C17/C++17 ABI struct matching `include/kimi_fast_batch.h::KimiFastCaps` (64 bytes, align 64).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Default)]
pub struct KimiFastCaps {
    pub abi_version: u32,
    pub max_context_tokens: u32,
    pub max_concurrency: u32,
    pub supports_t_gt_0: u32,
    pub supports_batching: u32,
    pub supports_prefix_cache: u32,
    pub kv_precision: u32,
    pub supports_logprobs: u32,
    pub kv_pool_tokens: u64,
    pub reserved: [u64; 3],
}

/// C17/C++17 ABI struct matching `include/kimi_fast_batch.h::KimiTokenLogprob` (176 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KimiTokenLogprob {
    pub token_id: u32,
    pub logprob: f32,
    pub top_k: u32,
    pub reserved: u32,
    pub top_token_ids: [u32; KIMI_MAX_TOP_LOGPROBS],
    pub top_logprobs: [f32; KIMI_MAX_TOP_LOGPROBS],
}

impl Default for KimiTokenLogprob {
    fn default() -> Self {
        Self {
            token_id: 0,
            logprob: 0.0,
            top_k: 0,
            reserved: 0,
            top_token_ids: [0; KIMI_MAX_TOP_LOGPROBS],
            top_logprobs: [0.0; KIMI_MAX_TOP_LOGPROBS],
        }
    }
}

/// Exact full-vocab token logprob + top-K alternatives passed to HTTP/SSE handlers.
#[derive(Clone, Debug)]
pub struct TokenLogprob {
    pub token_id: u32,
    pub logprob: f32,
    pub top_alternatives: Vec<(u32, f32)>,
}

impl KimiTokenLogprob {
    pub fn into_token_logprob(self, max_alts: usize) -> TokenLogprob {
        let k = (self.top_k as usize)
            .min(KIMI_MAX_TOP_LOGPROBS)
            .min(max_alts);
        let mut top_alternatives = Vec::with_capacity(k);
        for i in 0..k {
            top_alternatives.push((self.top_token_ids[i], self.top_logprobs[i]));
        }
        TokenLogprob {
            token_id: self.token_id,
            logprob: self.logprob,
            top_alternatives,
        }
    }
}

/// C17/C++17 ABI struct matching `include/kimi_fast_batch.h::KimiBatchSeqResult` (128 bytes, align 64).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct KimiBatchSeqResult {
    pub seq_id: u32,
    pub num_tokens: u32,
    pub tokens: [u32; KIMI_BATCH_MAX_STEP_TOKENS],
    pub drafted_tokens: u32,
    pub accepted_draft_tokens: u32,
    pub kv_pos: u32,
    pub flags: u32,
    pub status: i32,
    pub reserved0: u32,
    /// `KIMI_BATCH_GSTAT_*` decode graph cache counters (zero from a library that predates them).
    pub graph_stats: [u64; 4],
}

impl KimiBatchSeqResult {
    fn step_tokens<'a>(&'a self, tail: &'a [u32]) -> impl Iterator<Item = u32> + 'a {
        self.tokens
            .iter()
            .chain(tail)
            .take(self.num_tokens as usize)
            .copied()
    }
}

impl Default for KimiBatchSeqResult {
    fn default() -> Self {
        Self {
            seq_id: 0,
            num_tokens: 0,
            tokens: [0; KIMI_BATCH_MAX_STEP_TOKENS],
            drafted_tokens: 0,
            accepted_draft_tokens: 0,
            kv_pos: 0,
            flags: 0,
            status: 0,
            reserved0: 0,
            graph_stats: [0; 4],
        }
    }
}

/// Resolved runtime capabilities exposed to HTTP frontend & metrics.
#[derive(Clone, Copy, Debug)]
pub struct EngineCaps {
    pub max_context_tokens: u32,
    pub max_concurrency: u32,
    pub kv_pool_tokens: u64,
    pub supports_t_gt_0: bool,
    pub supports_batching: bool,
    pub supports_prefix_cache: bool,
    pub kv_precision: u32,
    pub supports_logprobs: bool,
}

/// Largest context of the single-stream path: its KV cache is sized apart from the batched
/// pool and never exceeds 262,144 tokens.
const SINGLE_STREAM_MAX_CONTEXT: u32 = 262_144;
/// Single-stream context of an engine that shards the batched KV cache across ranks. Whether it
/// does is not reported to the front, so every multi-rank engine is held to this limit.
const SINGLE_STREAM_MULTI_RANK_CONTEXT: u32 = 4_096;
const CAP_SINGLE_NATIVE_CONTEXT: u64 = 1 << 63;

impl EngineCaps {
    /// Capabilities of the single-stream serving path, which decodes one greedy request at a
    /// time without the batched prefix cache, within its own (smaller) KV cache.
    fn single_stream(self, supports_logprobs: bool, world_size: u32, native_context: bool) -> Self {
        let context_cap = if native_context {
            self.max_context_tokens
        } else if world_size > 1 {
            SINGLE_STREAM_MULTI_RANK_CONTEXT
        } else {
            SINGLE_STREAM_MAX_CONTEXT
        };
        Self {
            max_context_tokens: self.max_context_tokens.min(context_cap),
            max_concurrency: 1,
            supports_t_gt_0: false,
            supports_batching: false,
            supports_prefix_cache: false,
            supports_logprobs,
            ..self
        }
    }
}

type FnInit = unsafe extern "C" fn(*const KimiFastConfig, *mut *mut KimiFastHandle) -> c_int;
type FnInitEdv = unsafe extern "C" fn(
    *const KimiFastConfig, u32, *const u32, u32, *mut *mut KimiFastHandle,
) -> c_int;
#[repr(C)]
struct GlpOptions {
    struct_size: u32,
    flags: u32,
    alpha: f32,
    reserved: u32,
    path: *const c_char,
    base_ack: *const c_char,
}

type FnInitGlpTurbo = unsafe extern "C" fn(
    *const KimiFastConfig, *const KimiFastInitOptions, *const GlpOptions,
    *const u32, u32, *mut *mut KimiFastHandle,
) -> c_int;
type FnInitV3 = unsafe extern "C" fn(
    *const KimiFastConfig, *const KimiFastInitOptions, *const GlpOptions, *mut *mut KimiFastHandle,
) -> c_int;

type FnInitV2 = unsafe extern "C" fn(
    *const KimiFastConfig,
    *const KimiFastInitOptions,
    *mut *mut KimiFastHandle,
) -> c_int;
/// Looks up `kimi_fast_init_v2` in a loaded library handle when versioned options are requested.
type InitV2Resolver = fn(*mut c_void) -> Option<FnInitV2>;
type FnVerify =
    unsafe extern "C" fn(*mut KimiFastHandle, *const KimiStepState, *mut u32, *mut u32) -> c_int;
type FnPrefill =
    unsafe extern "C" fn(*mut KimiFastHandle, u32, *const u32, u32, u32, *mut u32) -> c_int;
type FnPrefillRemaining =
    unsafe extern "C" fn(*mut KimiFastHandle, u32, *const u32, u32, u32, u32, *mut u32) -> c_int;
type FnCommit = unsafe extern "C" fn(*mut KimiFastHandle, u32, *const u32, u32) -> c_int;
type FnFollower = unsafe extern "C" fn(*mut KimiFastHandle) -> c_int;
type FnFree = unsafe extern "C" fn(*mut KimiFastHandle);
type FnSetTopLogprobs = unsafe extern "C" fn(*mut KimiFastHandle, u32) -> c_int;
type FnHistogram = unsafe extern "C" fn(*mut KimiFastHandle, *mut u64) -> c_int;
type FnSetSampling = unsafe extern "C" fn(*mut KimiFastHandle, f32, u64) -> c_int;
type FnLookupPrefix = unsafe extern "C" fn(*mut KimiFastHandle, *const u32, u32, *mut u32, *mut u32) -> c_int;
type FnSavePrefix = unsafe extern "C" fn(*mut KimiFastHandle, *const u32, u32, u32) -> c_int;

#[derive(Clone, Copy)]
struct SinglePrefixVtable {
    lookup: FnLookupPrefix,
    save: FnSavePrefix,
}

type FnGetStepLogprobs =
    unsafe extern "C" fn(*mut KimiFastHandle, *mut KimiTokenLogprob, u32, *mut u32) -> c_int;

// Optional v8 continuous-batching symbols (`include/kimi_fast_batch.h`)
type FnQueryCaps = unsafe extern "C" fn(*mut KimiFastHandle, *mut KimiFastCaps) -> i32;
type FnSeqAcquire = unsafe extern "C" fn(
    *mut KimiFastHandle,
    *const u32,
    u32,
    u64,
    f32,
    f32,
    u32,
    *mut u32,
    *mut u32,
) -> i32;
#[cfg(feature = "KIMI_VISION")]
#[repr(C)]
struct VisionImage {
    patches: *const f32,
    num_floats: u64,
    gh: u32,
    gw: u32,
}

#[cfg(feature = "KIMI_VISION")]
type FnImageCancel = unsafe extern "C" fn(*mut KimiFastHandle, Option<extern "C" fn(*const c_void) -> i32>, *const c_void);

#[cfg(feature = "KIMI_VISION")]
type FnUploadImages = unsafe extern "C" fn(*mut KimiFastHandle, *const VisionImage, u32, *mut u64,
    extern "C" fn(*const c_void) -> i32, *const c_void) -> i32;
#[cfg(feature = "KIMI_VISION")]
type FnSetUpload = unsafe extern "C" fn(*mut KimiFastHandle, u64);
#[cfg(feature = "KIMI_VISION")]
type FnSingleImages =
    unsafe extern "C" fn(*mut KimiFastHandle, *const u32, u32, *const VisionImage, u32) -> i32;

#[cfg(feature = "KIMI_VISION")]
type FnAcquireImages = unsafe extern "C" fn(
    *mut KimiFastHandle,
    *const u32,
    u32,
    u64,
    f32,
    f32,
    u32,
    *mut u32,
    *mut u32,
    *const VisionImage,
    u32,
) -> i32;

#[cfg(feature = "KIMI_VISION")]
type FnAcquireImagesHashed = unsafe extern "C" fn(
    *mut KimiFastHandle,
    *const u32,
    u32,
    u64,
    f32,
    f32,
    u32,
    *mut u32,
    *mut u32,
    *const VisionImage,
    u32,
    *const [u64; 2],
) -> i32;

type FnBatchStep =
    unsafe extern "C" fn(*mut KimiFastHandle, *const u32, u32, *mut KimiBatchSeqResult) -> i32;
const BATCH_TAIL_TOKENS: usize = 48;
type BatchTail = [u32; BATCH_TAIL_TOKENS];
type FnBatchStepWide = unsafe extern "C" fn(
    *mut KimiFastHandle,
    *const u32,
    u32,
    *mut KimiBatchSeqResult,
    *mut BatchTail,
) -> i32;
type FnBatchStepWideStops = unsafe extern "C" fn(
    *mut KimiFastHandle, *const u32, u32, *mut KimiBatchSeqResult, *mut BatchTail, *const u32, u32,
) -> i32;
type FnSeqRelease = unsafe extern "C" fn(*mut KimiFastHandle, u32) -> i32;
type FnSeqSetLogprobs = unsafe extern "C" fn(*mut KimiFastHandle, u32, u32) -> i32;
type FnSeqStepLogprobs =
    unsafe extern "C" fn(*mut KimiFastHandle, u32, *mut KimiTokenLogprob, u32, *mut u32) -> i32;

#[derive(Clone, Copy)]
struct SingleLogprobsVtable {
    set_top_logprobs: FnSetTopLogprobs,
    get_step_logprobs: FnGetStepLogprobs,
}

#[derive(Clone, Copy)]
struct BatchVtable {
    #[cfg(feature = "KIMI_VISION")]
    acquire_images: Option<FnAcquireImages>,
    #[cfg(feature = "KIMI_VISION")]
    acquire_images_hashed: Option<FnAcquireImagesHashed>,
    seq_acquire: FnSeqAcquire,
    batch_step: FnBatchStep,
    batch_step_wide_stops: Option<FnBatchStepWideStops>,
    batch_step_wide: Option<FnBatchStepWide>,
    seq_release: FnSeqRelease,
    seq_set_logprobs: Option<FnSeqSetLogprobs>,
    seq_step_logprobs: Option<FnSeqStepLogprobs>,
}

#[cfg(unix)]
const RTLD_NOW: c_int = 2;
#[cfg(target_os = "macos")]
const RTLD_LOCAL: c_int = 4;
#[cfg(all(unix, not(target_os = "macos")))]
const RTLD_LOCAL: c_int = 0;

#[cfg(unix)]
#[cfg_attr(target_os = "linux", link(name = "dl"))]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *const c_char;
}

struct DlHandle(*mut c_void);

// Safety: dynamic library handle is immutable and released once on drop.
unsafe impl Send for DlHandle {}
unsafe impl Sync for DlHandle {}

impl Drop for DlHandle {
    fn drop(&mut self) {
        #[cfg(unix)]
        if !self.0.is_null() {
            // Safety: handle came from dlopen.
            unsafe {
                dlclose(self.0);
            }
        }
    }
}

pub struct KimiFastLib {
    #[cfg(feature = "KIMI_VISION")]
    upload_images: Option<FnUploadImages>,
    #[cfg(feature = "KIMI_VISION")]
    set_image_upload: Option<FnSetUpload>,
    #[cfg(feature = "KIMI_VISION")]
    set_image_cancel: Option<FnImageCancel>,
    #[cfg(feature = "KIMI_VISION")]
    single_images: Option<FnSingleImages>,
    _dl: DlHandle,
    init: FnInit,
    resolve_init_v2: InitV2Resolver,
    step_verify: FnVerify,
    prefill_chunk: FnPrefill,
    prefill_remaining: Option<FnPrefillRemaining>,
    commit: FnCommit,
    run_follower: FnFollower,
    free: FnFree,
    single_logprobs: Option<SingleLogprobsVtable>,
    single_prefix: Option<SinglePrefixVtable>,
    /// `kimi_fast_set_sampling`: the single-stream sampling mode. A library without it has no
    /// sampling control and decodes greedily.
    set_sampling: Option<FnSetSampling>,
    query_caps: Option<FnQueryCaps>,
    dynk_histogram: Option<FnHistogram>,
    wide_copy_histogram: Option<FnHistogram>,
    batch: Option<BatchVtable>,
}

// Safety: loaded shared library function pointers are immutable and thread-safe.
unsafe impl Send for KimiFastLib {}
unsafe impl Sync for KimiFastLib {}

impl KimiFastLib {
    #[cfg(unix)]
    pub fn load(explicit: Option<&Path>) -> Result<Self, String> {
        let mut candidates: Vec<String> = Vec::new();
        if let Some(p) = explicit {
            let path_str = p.to_string_lossy().into_owned();
            if path_str.is_empty() {
                return Err("explicit --lib path must not be empty".into());
            }
            candidates.push(path_str);
        } else {
            if let Ok(env_p) = std::env::var("KIMI_FAST_LIB")
                && !env_p.is_empty()
            {
                candidates.push(env_p);
            }
            candidates.push("./build/libkimi_fast.so".into());
            candidates.push("libkimi_fast.so".into());
            candidates.push("/usr/local/lib/libkimi_fast.so".into());
            #[cfg(target_os = "macos")]
            {
                candidates.push("./build/libkimi_fast.dylib".into());
                candidates.push("libkimi_fast.dylib".into());
            }
        }

        let mut last_err = String::from("libkimi_fast.so not found");
        for path in &candidates {
            let cpath = match CString::new(path.as_str()) {
                Ok(c) => c,
                Err(_) => {
                    last_err = format!("library path contains interior NUL byte: {path:?}");
                    continue;
                }
            };
            // Safety: valid NUL-terminated path passed to POSIX dlopen.
            let raw = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if raw.is_null() {
                // Safety: dlerror returns static/TLS NUL-terminated string.
                let err = unsafe { dlerror() };
                if !err.is_null() {
                    last_err = unsafe { CStr::from_ptr(err) }
                        .to_string_lossy()
                        .into_owned();
                }
                continue;
            }
            // Immediately bind RAII guard so any missing symbol closes the handle cleanly.
            let dl = DlHandle(raw);
            let sym = |name: &str| -> Result<*mut c_void, String> {
                let cname = CString::new(name).map_err(|e| e.to_string())?;
                // Safety: valid dl handle and NUL-terminated symbol name.
                let ptr = unsafe { dlsym(dl.0, cname.as_ptr()) };
                if ptr.is_null() {
                    return Err(format!("missing symbol {name} in {path}"));
                }
                Ok(ptr)
            };
            let opt_sym = |name: &str| -> Option<*mut c_void> {
                let cname = CString::new(name).ok()?;
                // Safety: valid dl handle and NUL-terminated symbol name.
                let ptr = unsafe { dlsym(dl.0, cname.as_ptr()) };
                (!ptr.is_null()).then_some(ptr)
            };

            let resolved = (|| -> Result<(FnInit, FnVerify, FnPrefill, FnCommit, FnFollower, FnFree), String> {
                // Safety: symbol signatures match `include/kimi_fast.h` C ABI.
                Ok((
                    unsafe { std::mem::transmute::<*mut c_void, FnInit>(sym("kimi_fast_init")?) },
                    unsafe {
                        std::mem::transmute::<*mut c_void, FnVerify>(sym("kimi_fast_step_verify")?)
                    },
                    unsafe {
                        std::mem::transmute::<*mut c_void, FnPrefill>(sym(
                            "kimi_fast_prefill_chunk",
                        )?)
                    },
                    unsafe {
                        std::mem::transmute::<*mut c_void, FnCommit>(sym("kimi_fast_commit")?)
                    },
                    unsafe {
                        std::mem::transmute::<*mut c_void, FnFollower>(sym(
                            "kimi_fast_run_follower",
                        )?)
                    },
                    unsafe { std::mem::transmute::<*mut c_void, FnFree>(sym("kimi_fast_free")?) },
                ))
            })();

            match resolved {
                Ok((init, step_verify, prefill_chunk, commit, run_follower, free)) => {
                    // Dynamically probe optional logprobs + v8 batched serving symbols.
                    // Safety: symbol signatures match `include/kimi_fast.h` & `include/kimi_fast_batch.h`.
                    let single_logprobs = match (
                        opt_sym("kimi_fast_set_top_logprobs"),
                        opt_sym("kimi_fast_get_step_logprobs"),
                    ) {
                        (Some(set_fn), Some(get_fn)) => Some(SingleLogprobsVtable {
                            set_top_logprobs: unsafe {
                                std::mem::transmute::<*mut c_void, FnSetTopLogprobs>(set_fn)
                            },
                            get_step_logprobs: unsafe {
                                std::mem::transmute::<*mut c_void, FnGetStepLogprobs>(get_fn)
                            },
                        }),
                        _ => None,
                    };
                    let prefill_remaining = opt_sym("kimi_fast_prefill_chunk_remaining").map(|p| unsafe {
                        std::mem::transmute::<*mut c_void, FnPrefillRemaining>(p)
                    });
                    let query_caps = opt_sym("kimi_fast_query_caps")
                        .map(|p| unsafe { std::mem::transmute::<*mut c_void, FnQueryCaps>(p) });
                    let wide_copy_histogram = opt_sym("kimi_fast_wide_copy_histogram").map(|p| unsafe {
                        std::mem::transmute::<*mut c_void, FnHistogram>(p)
                    });
                    let dynk_histogram = opt_sym("kimi_fast_decode_dynk_histogram").map(|p| unsafe {
                        std::mem::transmute::<*mut c_void, FnHistogram>(p)
                    });
                    let set_sampling = opt_sym("kimi_fast_set_sampling")
                        .map(|p| unsafe { std::mem::transmute::<*mut c_void, FnSetSampling>(p) });
                    let (seq_set_logprobs, seq_step_logprobs) = match (
                        opt_sym("kimi_fast_seq_set_logprobs"),
                        opt_sym("kimi_fast_seq_step_logprobs"),
                    ) {
                        (Some(set_fn), Some(step_fn)) => (
                            Some(unsafe {
                                std::mem::transmute::<*mut c_void, FnSeqSetLogprobs>(set_fn)
                            }),
                            Some(unsafe {
                                std::mem::transmute::<*mut c_void, FnSeqStepLogprobs>(step_fn)
                            }),
                        ),
                        _ => (None, None),
                    };
                    let batch = match (
                        opt_sym("kimi_fast_seq_acquire"),
                        opt_sym("kimi_fast_batch_step"),
                        opt_sym("kimi_fast_seq_release"),
                    ) {
                        (Some(acq), Some(step), Some(rel)) => Some(BatchVtable {
                            #[cfg(feature = "KIMI_VISION")]
                            acquire_images_hashed: opt_sym("kimi_fast_seq_acquire_images_hashed").map(|p| unsafe {
                                std::mem::transmute::<*mut c_void, FnAcquireImagesHashed>(p)
                            }),
                            #[cfg(feature = "KIMI_VISION")]
                            acquire_images: opt_sym("kimi_fast_seq_acquire_images").map(|p| unsafe {
                                std::mem::transmute::<*mut c_void, FnAcquireImages>(p)
                            }),
                            seq_acquire: unsafe {
                                std::mem::transmute::<*mut c_void, FnSeqAcquire>(acq)
                            },
                            batch_step: unsafe {
                                std::mem::transmute::<*mut c_void, FnBatchStep>(step)
                            },
                            batch_step_wide_stops: opt_sym("kimi_fast_batch_step_wide_stops").map(|ptr| unsafe {
                                std::mem::transmute::<*mut c_void, FnBatchStepWideStops>(ptr)
                            }),
                            batch_step_wide: opt_sym("kimi_fast_batch_step_wide").map(
                                |ptr| unsafe {
                                    std::mem::transmute::<*mut c_void, FnBatchStepWide>(ptr)
                                },
                            ),
                            seq_release: unsafe {
                                std::mem::transmute::<*mut c_void, FnSeqRelease>(rel)
                            },
                            seq_set_logprobs,
                            seq_step_logprobs,
                        }),
                        _ => None,
                    };

                    let single_prefix = match (
                        opt_sym("kimi_fast_single_lookup_prefix"),
                        opt_sym("kimi_fast_single_save_prefix"),
                    ) {
                        (Some(lookup), Some(save)) => Some(SinglePrefixVtable {
                            lookup: unsafe { std::mem::transmute::<*mut c_void, FnLookupPrefix>(lookup) },
                            save: unsafe { std::mem::transmute::<*mut c_void, FnSavePrefix>(save) },
                        }),
                        _ => None,
                    };
                    return Ok(Self {
                        #[cfg(feature = "KIMI_VISION")]
                        upload_images: opt_sym("kimi_fast_upload_images").map(|p| unsafe {
                            std::mem::transmute::<*mut c_void, FnUploadImages>(p)
                        }),
                        #[cfg(feature = "KIMI_VISION")]
                        set_image_upload: opt_sym("kimi_fast_set_image_upload").map(|p| unsafe {
                            std::mem::transmute::<*mut c_void, FnSetUpload>(p)
                        }),
                        #[cfg(feature = "KIMI_VISION")]
                        set_image_cancel: opt_sym("kimi_fast_set_image_cancel").map(|p| unsafe {
                            std::mem::transmute::<*mut c_void, FnImageCancel>(p)
                        }),
                        #[cfg(feature = "KIMI_VISION")]
                        single_images: opt_sym("kimi_fast_single_images").map(|p| unsafe {
                            std::mem::transmute::<*mut c_void, FnSingleImages>(p)
                        }),
                        _dl: dl,
                        init,
                        resolve_init_v2: dl_resolve_init_v2,
                        step_verify,
                        prefill_chunk,
                        prefill_remaining,
                        commit,
                        run_follower,
                        free,
                        single_logprobs,
                        single_prefix,
                        set_sampling,
                        query_caps,
                        dynk_histogram,
                        wide_copy_histogram,
                        batch,
                    });
                }
                Err(e) => {
                    last_err = e;
                    // `dl` drops here, invoking dlclose before trying the next candidate.
                }
            }
        }
        if let Some(p) = explicit {
            return Err(format!(
                "failed to load explicitly specified --lib {}: {last_err}",
                p.display()
            ));
        }
        Err(format!("failed to load libkimi_fast.so ({last_err})"))
    }

    #[cfg(not(unix))]
    pub fn load(_explicit: Option<&Path>) -> Result<Self, String> {
        Err("kimi-serve requires Unix dlopen".into())
    }

    fn edv_initializer(&self) -> Option<FnInitEdv> {
        #[cfg(unix)]
        if !self._dl.0.is_null() {
            // Safety: the optional symbol has the signature declared in kimi_fast.h.
            let p = unsafe { dlsym(self._dl.0, c"kimi_fast_init_edv_special".as_ptr()) };
            return (!p.is_null()).then(|| unsafe { std::mem::transmute::<*mut c_void, FnInitEdv>(p) });
        }
        None
    }

    fn glp_turbo_initializer(&self) -> Option<FnInitGlpTurbo> {
        #[cfg(unix)]
        if !self._dl.0.is_null() {
            // Safety: the optional symbol has the signature declared in kimi_fast.h.
            let p = unsafe { dlsym(self._dl.0, c"kimi_fast_init_glp_turbo".as_ptr()) };
            return (!p.is_null()).then(|| unsafe { std::mem::transmute::<*mut c_void, FnInitGlpTurbo>(p) });
        }
        None
    }

    /// Uses legacy init unless the caller requests versioned options.
    fn init_handle(
        &self,
        cfg: &KimiFastConfig,
        enable_turbo: bool,
        kv_admission_cap: bool,
        edv: Option<(FnInitEdv, &[u32])>,
        glp: Option<&crate::cli::Glp>,
    ) -> Result<*mut KimiFastHandle, String> {
        let mut handle: *mut KimiFastHandle = std::ptr::null_mut();
        let (name, rc) = if let Some(g) = glp {
            let file = CString::new(g.file.as_str()).map_err(|e| e.to_string())?;
            let base = CString::new(g.base.as_str()).map_err(|e| e.to_string())?;
            let opts = KimiFastInitOptions {
                struct_size: std::mem::size_of::<KimiFastInitOptions>() as u32,
                enable_turbo: enable_turbo.into(),
                kv_admission_cap: kv_admission_cap.into(),
            };
            let glp_opts = GlpOptions {
                struct_size: std::mem::size_of::<GlpOptions>() as u32,
                flags: g.alpha.is_some().into(),
                alpha: g.alpha.unwrap_or_default(),
                reserved: 0,
                path: file.as_ptr(),
                base_ack: base.as_ptr(),
            };
            if enable_turbo {
                let init = self.glp_turbo_initializer()
                    .ok_or("--turbo --glp requires a library exporting kimi_fast_init_glp_turbo")?;
                let (ptr, count) = match edv {
                    Some((_, ids)) => (ids.as_ptr(), u32::try_from(ids.len())
                        .map_err(|_| "too many tokenizer special IDs")?),
                    None => (std::ptr::null(), 0),
                };
                // Safety: option strings and tokenizer IDs are borrowed only during init.
                ("kimi_fast_init_glp_turbo", unsafe {
                    init(cfg, &opts, &glp_opts, ptr, count, &mut handle)
                })
            } else {
                let init = dl_resolve_init_v3(self._dl.0)
                    .ok_or("--glp requires a library exporting kimi_fast_init_v3")?;
                // Safety: the strings and both option records live until the native call returns.
                ("kimi_fast_init_v3", unsafe { init(cfg, &opts, &glp_opts, &mut handle) })
            }
        } else if let Some((init, ids)) = edv {
            let count = u32::try_from(ids.len()).map_err(|_| "too many tokenizer special IDs")?;
            // Safety: the native initializer copies the borrowed slice during this call.
            ("kimi_fast_init_edv_special", unsafe {
                init(cfg, kv_admission_cap.into(), ids.as_ptr(), count, &mut handle)
            })
        } else if enable_turbo || kv_admission_cap {
            let init_v2 = (self.resolve_init_v2)(self._dl.0).ok_or_else(|| {
                let flag = if kv_admission_cap { "--kv-admission-cap" } else { "--turbo" };
                format!("{flag} requires a libkimi_fast that exports kimi_fast_init_v2")
            })?;
            let opts = KimiFastInitOptions {
                // Keep the original options layout for turbo-only calls into older libraries.
                struct_size: if kv_admission_cap {
                    size_of::<KimiFastInitOptions>()
                } else {
                    std::mem::offset_of!(KimiFastInitOptions, kv_admission_cap)
                } as u32,
                enable_turbo: enable_turbo.into(),
                kv_admission_cap: kv_admission_cap.into(),
            };
            // Safety: `cfg`, `opts` and their string pointers stay valid for the call.
            ("kimi_fast_init_v2", unsafe { init_v2(cfg, &opts, &mut handle) })
        } else {
            // Safety: config pointers remain valid for the duration of `kimi_fast_init`.
            ("kimi_fast_init", unsafe { (self.init)(cfg, &mut handle) })
        };
        if rc != 0 || handle.is_null() {
            return Err(format!("{name} failed with status {rc}"));
        }
        Ok(handle)
    }
}

#[cfg(unix)]
fn dl_resolve_init_v2(dl: *mut c_void) -> Option<FnInitV2> {
    if dl.is_null() {
        return None;
    }
    // Safety: valid dl handle and NUL-terminated symbol name.
    let ptr = unsafe { dlsym(dl, c"kimi_fast_init_v2".as_ptr()) };
    // Safety: the symbol signature matches `include/kimi_fast.h`.
    (!ptr.is_null()).then(|| unsafe { std::mem::transmute::<*mut c_void, FnInitV2>(ptr) })
}

#[cfg(not(unix))]
fn dl_resolve_init_v2(_dl: *mut c_void) -> Option<FnInitV2> {
    None
}

#[cfg(unix)]
fn dl_resolve_init_v3(dl: *mut c_void) -> Option<FnInitV3> {
    if dl.is_null() {
        return None;
    }
    // Safety: valid dl handle and NUL-terminated symbol name.
    let ptr = unsafe { dlsym(dl, c"kimi_fast_init_v3".as_ptr()) };
    // Safety: the symbol signature matches `include/kimi_fast.h`.
    (!ptr.is_null()).then(|| unsafe { std::mem::transmute::<*mut c_void, FnInitV3>(ptr) })
}

#[cfg(not(unix))]
fn dl_resolve_init_v3(_dl: *mut c_void) -> Option<FnInitV3> {
    None
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct SpecStats {
    pub steps: u64,
    pub drafted: u64,
    pub accepted: u64,
    #[serde(skip)]
    pub cached_prompt_tokens: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub accepted_hist: Vec<u64>,
}

impl SpecStats {
    pub fn record(&mut self, drafted: u64, accepted: u64) {
        self.steps += 1;
        self.drafted += drafted;
        self.accepted += accepted;
        let idx = accepted as usize;
        if self.accepted_hist.len() <= idx {
            self.accepted_hist.resize(idx + 1, 0);
        }
        self.accepted_hist[idx] += 1;
    }
}

pub struct InitParams<'a> {
    pub rank: u32,
    pub world_size: u32,
    pub max_context: u32,
    pub max_batch_rows: u32,
    pub enable_ec_mxfp8: bool,
    pub enable_dspark: bool,
    pub enable_l2_prefetch: bool,
    pub pack_path: &'a Path,
    pub rdma_devs: &'a str,
    pub peers: &'a str,
    pub spec_len: usize,
    pub tree_budget: Option<u32>,
}

/// Parameters for one request submitted to the async continuous-batching scheduler.
pub struct BatchGenParams {
    pub prompt: Vec<u32>,
    pub max_tokens: usize,
    pub stop_ids: Vec<u32>,
    pub seed: u64,
    pub temperature: f32,
    pub top_p: f32,
    pub top_logprobs: Option<usize>,
}

/// Asynchronous events streamed from the continuous-batching worker to an HTTP handler.
#[derive(Debug)]
pub enum BatchEvent {
    Admitted {
        prefix_hit_tokens: u32,
        /// Sequences active once this one was admitted, itself included.
        active: usize,
    },
    Tokens {
        tokens: Vec<u32>,
        logprobs: Vec<TokenLogprob>,
        drafted: u64,
        accepted: u64,
        /// The step was a decode step of this sequence (with or without a draft); the step that
        /// completes the prefill and returns the first token is not.
        decode_step: bool,
    },
    Done {
        generated: usize,
        hit_stop: bool,
        prefix_hit_tokens: u32,
        stats: SpecStats,
    },
    Error(String),
}

struct NativeHandle {
    lib: KimiFastLib,
    handle: *mut KimiFastHandle,
}

// Serving calls retain their exclusive scheduler/generation owner. Only the
// independent payload socket API can run concurrently on a shared handle.
unsafe impl Send for NativeHandle {}
unsafe impl Sync for NativeHandle {}

struct HandleGuard {
    native: Arc<NativeHandle>,
    step_seq: u32,
    last_single_top_logprobs: u32,
    /// The single-stream sampling mode was set to greedy (temperature 0).
    greedy_sampling_set: bool,
}

impl std::ops::Deref for HandleGuard {
    type Target = NativeHandle;
    fn deref(&self) -> &NativeHandle { &self.native }
}

impl HandleGuard {
    fn commit(&self, path: &[u32], counters: &GraphCacheCounters) -> c_int {
        // Safety: the worker holds the engine lock and the accepted path lives through the call.
        let rc = unsafe { (self.lib.commit)(self.handle, 0, path.as_ptr(), path.len() as u32) };
        if rc == 0 {
            counters.record_dynk(self);
        }
        rc
    }

    fn prefill(&self, chunk: &[u32], pos: u32, remaining: u32, out: &mut u32) -> c_int {
        let n = chunk.len() as u32;
        // Safety: the worker holds the engine lock, and the slice and output live through the call.
        unsafe {
            match self.lib.prefill_remaining {
                Some(run) => run(self.handle, 0, chunk.as_ptr(), n, pos, remaining, out),
                None => (self.lib.prefill_chunk)(self.handle, 0, chunk.as_ptr(), n, pos, out),
            }
        }
    }

    fn single_logprobs(&mut self, top_logprobs: Option<usize>) -> Result<Option<SingleLogprobsVtable>, String> {
        Ok(match top_logprobs {
            Some(_) => {
                let vt = self.lib.single_logprobs.ok_or_else(|| {
                    "logprobs symbols unavailable in loaded libkimi_fast.so".to_string()
                })?;
                Some(vt)
            }
            None => {
                if self.last_single_top_logprobs != 0
                    && let Some(vt) = self.lib.single_logprobs
                {
                    // Reset only when previously non-zero so disabled requests avoid RDMA control bcast.
                    // Safety: handle owned by locked mutex.
                    if unsafe { (vt.set_top_logprobs)(self.handle, 0) } == 0 {
                        self.last_single_top_logprobs = 0;
                    }
                }
                None
            }
        })
    }

    /// Puts the single-stream path in greedy mode once, whatever temperature the engine booted
    /// with: every single-stream request is greedy.
    fn ensure_greedy_sampling(&mut self, healthy: &AtomicBool) -> Result<(), String> {
        let Some(set_sampling) = self.lib.set_sampling else {
            return Ok(());
        };
        if self.greedy_sampling_set {
            return Ok(());
        }
        // Safety: the caller holds the engine lock; the handle is valid.
        let rc = unsafe { set_sampling(self.handle, 0.0, 0) };
        if rc != 0 {
            if rc <= -2 {
                healthy.store(false, Ordering::Release);
            }
            return Err(format!("kimi_fast_set_sampling(greedy) failed: {rc}"));
        }
        self.greedy_sampling_set = true;
        Ok(())
    }
}

impl Drop for NativeHandle {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // Safety: handle returned by `kimi_fast_init`.
            unsafe {
                (self.lib.free)(self.handle);
            }
        }
    }
}

struct PendingBatchReq {
    #[cfg(feature = "KIMI_VISION")]
    images: Vec<crate::vision::Image>,
    params: BatchGenParams,
    cancel: Arc<AtomicBool>,
    tx: tokio_mpsc::Sender<BatchEvent>,
    /// Jumps the admission queue (used by tiny health probes so a deep backlog of
    /// regular requests cannot starve them). Bounded by `MAX_CONSECUTIVE_PRIORITY_ADMISSIONS`.
    priority: bool,
    /// Opaque caller resource (e.g. a concurrency permit) released only when the scheduler
    /// drops this request: on completion, error, cancellation sweep, or shutdown.
    hold: Option<SubmitHold>,
    /// Set while the request waits for capacity after a rejected admission.
    gate: Option<AdmissionGate>,
    /// Producer slot, prefill position (None after its first token), and release count at the last wait.
    prefix_wait: Option<(u32, Option<u32>, u64)>,
    /// Later requests admitted ahead of this one while it waited for capacity.
    bypassed: u32,
}

/// Later queue entries considered when the request due next is waiting for capacity.
pub const ADMISSION_LOOKAHEAD: usize = 4;
/// Later requests that may be admitted ahead of a waiting request; after that, nothing is
/// admitted ahead of it, so freed capacity goes to it.
pub const MAX_ADMISSION_BYPASSES: u32 = 4;
const ADMISSION_RETRY_MIN: Duration = Duration::from_millis(50);
const ADMISSION_RETRY_MAX: Duration = Duration::from_secs(1);

/// A request whose admission was rejected for lack of capacity. Each attempt sends the whole
/// prompt to every rank, so it is retried only once a sequence has been released since, or
/// after a backoff (50 ms doubling up to 1 s) for capacity the engine frees on its own.
#[derive(Clone, Copy, Debug)]
struct AdmissionGate {
    released_at: u64,
    retry_at: Instant,
    failures: u32,
}

impl AdmissionGate {
    fn after_failure(prev: Option<Self>, released: u64, now: Instant) -> Self {
        let failures = prev.map_or(1, |g| g.failures.saturating_add(1));
        let backoff = ADMISSION_RETRY_MIN
            .saturating_mul(1u32 << (failures - 1).min(5))
            .min(ADMISSION_RETRY_MAX);
        Self {
            released_at: released,
            retry_at: now + backoff,
            failures,
        }
    }

    fn is_open(&self, released: u64, now: Instant) -> bool {
        released != self.released_at || now >= self.retry_at
    }
}

/// Chooses which request to try: `head` (the request due next) when it may be tried, else the
/// first of the next `ADMISSION_LOOKAHEAD` requests that may, unless `head` has already been
/// bypassed `MAX_ADMISSION_BYPASSES` times.
fn choose_ready(
    mut candidates: impl Iterator<Item = usize>,
    ready: impl Fn(usize) -> bool,
    head_bypassed: u32,
) -> Option<usize> {
    let head = candidates.next()?;
    if ready(head) {
        return Some(head);
    }
    if head_bypassed >= MAX_ADMISSION_BYPASSES {
        return None;
    }
    candidates.take(ADMISSION_LOOKAHEAD).find(|&i| ready(i))
}

struct ActiveBatchSeq {
    seq_id: u32,
    prefill_pos: u32,
    max_tokens: usize,
    stop_ids: Vec<u32>,
    top_logprobs: Option<usize>,
    generated: usize,
    prefix_hit_tokens: u32,
    stats: SpecStats,
    cancel: Arc<AtomicBool>,
    tx: tokio_mpsc::Sender<BatchEvent>,
    /// A step has returned tokens for this sequence; the first such step completes the prefill.
    emitted_any: bool,
    /// Terminal `Done` event that did not fit into the channel when the sequence finished.
    undelivered_done: Option<BatchEvent>,
    /// Released after `seq_release` when the sequence leaves the active set.
    _hold: Option<SubmitHold>,
}

impl ActiveBatchSeq {
    fn prefix_wait_position(&self) -> Option<u32> {
        (!self.emitted_any).then_some(self.prefill_pos)
    }
}

/// Terminal event (`Done` or `Error`) of a released sequence, retried on later scheduler
/// iterations until the handler has room for it or goes away.
struct PendingDone {
    event: Option<BatchEvent>,
    cancel: Arc<AtomicBool>,
    tx: tokio_mpsc::Sender<BatchEvent>,
    _hold: Option<SubmitHold>,
}

impl PendingDone {
    fn from_finished(seq: ActiveBatchSeq) -> Option<Self> {
        Some(Self {
            event: Some(seq.undelivered_done?),
            cancel: seq.cancel,
            tx: seq.tx,
            _hold: seq._hold,
        })
    }
}

/// Retries every pending terminal event without blocking; keeps those that still do not fit.
fn retry_pending_done(pending: &mut Vec<PendingDone>) {
    pending.retain_mut(|p| {
        if p.cancel.load(Ordering::Acquire) {
            return false;
        }
        match p.event.take().map(|ev| p.tx.try_send(ev)) {
            Some(Err(tokio_mpsc::error::TrySendError::Full(ev))) => {
                p.event = Some(ev);
                true
            }
            _ => false,
        }
    });
}

/// Opaque resource tied to the scheduler-side lifetime of a submitted request.
pub type SubmitHold = Box<dyn std::any::Any + Send>;

/// Maximum priority (probe) admissions in a row while a regular request is waiting; the next
/// free slot then goes to the oldest waiting regular request so probes cannot starve it.
pub const MAX_CONSECUTIVE_PRIORITY_ADMISSIONS: usize = 2;

/// Chooses which pending request to admit next, given each entry's priority flag in queue
/// order. The queue head goes first, except after `MAX_CONSECUTIVE_PRIORITY_ADMISSIONS`
/// consecutive priority admissions, when the oldest regular entry (if any) is chosen instead.
fn pick_admission(
    priorities: impl IntoIterator<Item = bool>,
    consecutive_priority: usize,
) -> Option<usize> {
    let mut iter = priorities.into_iter().enumerate();
    let (_, head_priority) = iter.next()?;
    if !head_priority || consecutive_priority < MAX_CONSECUTIVE_PRIORITY_ADMISSIONS {
        return Some(0);
    }
    Some(iter.find(|&(_, priority)| !priority).map_or(0, |(idx, _)| idx))
}

struct SchedInbox {
    queue: VecDeque<PendingBatchReq>,
    shutdown: bool,
}

impl SchedInbox {
    /// Queues a request. Requests whose handler already went away are dropped first: while the
    /// worker is stuck in a native call it does not drain the inbox, and their prompts would
    /// otherwise pile up behind it as clients time out and retry.
    fn push(&mut self, req: PendingBatchReq) {
        self.queue.retain(|r| !r.cancel.load(Ordering::Acquire) && !r.tx.is_closed());
        self.queue.push_back(req);
    }
}

/// Marks the engine unhealthy when the scheduler thread ends other than by shutdown, a panic
/// included: requests would otherwise queue with nothing left to serve them.
struct WorkerExitGuard {
    inbox: Arc<(Mutex<SchedInbox>, Condvar)>,
    healthy: Arc<AtomicBool>,
}

impl Drop for WorkerExitGuard {
    fn drop(&mut self) {
        let shutdown = self.inbox.0.lock().is_ok_and(|g| g.shutdown);
        if !shutdown {
            eprintln!("kimi-serve: the batch scheduler thread stopped; marking the engine unhealthy");
            self.healthy.store(false, Ordering::Release);
        }
    }
}

struct BatchScheduler {
    inbox: Arc<(Mutex<SchedInbox>, Condvar)>,
    /// Batch steps that completed successfully.
    steps: Arc<AtomicU64>,
    /// The engine is rejecting batch steps for lack of capacity; nothing is admitted meanwhile.
    deferred: Arc<AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl BatchScheduler {
    fn start(
        guard: HandleGuard,
        vtable: BatchVtable,
        max_concurrency: usize,
        healthy: Arc<AtomicBool>,
        prefix_counters: Arc<PrefixCacheCounters>,
        graph_counters: Arc<GraphCacheCounters>,
    ) -> Result<Self, String> {
        let inbox = Arc::new((
            Mutex::new(SchedInbox {
                queue: VecDeque::new(),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let inbox_bg = inbox.clone();
        let steps = Arc::new(AtomicU64::new(0));
        let steps_bg = steps.clone();
        let deferred = Arc::new(AtomicBool::new(false));
        let deferred_bg = deferred.clone();
        let max_c = max_concurrency.clamp(1, KIMI_BATCH_MAX_CONCURRENCY);
        let exit_guard = WorkerExitGuard {
            inbox: inbox.clone(),
            healthy: healthy.clone(),
        };
        let worker = std::thread::Builder::new()
            .name("kimi-batch-sched".into())
            .spawn(move || {
                let _exit_guard = exit_guard;
                run_batch_worker(
                    guard,
                    vtable,
                    max_c,
                    inbox_bg,
                    healthy,
                    prefix_counters,
                    graph_counters,
                    steps_bg,
                    deferred_bg,
                );
            })
            .map_err(|e| format!("failed to spawn kimi-batch-sched thread: {e}"))?;
        Ok(Self {
            inbox,
            steps,
            deferred,
            worker: Some(worker),
        })
    }

    fn submit(
        &self,
        params: BatchGenParams,
        cancel: Arc<AtomicBool>,
        priority: bool,
        hold: Option<SubmitHold>,
        #[cfg(feature = "KIMI_VISION")]
        images: Vec<crate::vision::Image>,
    ) -> Result<tokio_mpsc::Receiver<BatchEvent>, String> {
        let (tx, rx) = tokio_mpsc::channel(BATCH_EVENT_CHANNEL_CAPACITY);
        let (lock, cvar) = &*self.inbox;
        let mut g = lock.lock().map_err(|_| "batch scheduler inbox poisoned")?;
        if g.shutdown {
            return Err("batch scheduler shutting down".into());
        }
        let req = PendingBatchReq {
            #[cfg(feature = "KIMI_VISION")]
            images,
            params,
            cancel,
            tx,
            priority,
            hold,
            gate: None,
            prefix_wait: None,
            bypassed: 0,
        };
        g.push(req);
        cvar.notify_one();
        Ok(rx)
    }

    fn notify(&self) {
        let (lock, cvar) = &*self.inbox;
        if let Ok(_g) = lock.lock() {
            cvar.notify_one();
        }
    }
}

impl Drop for BatchScheduler {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.inbox;
        if let Ok(mut g) = lock.lock() {
            g.shutdown = true;
            cvar.notify_all();
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

/// Rejects result contents that would corrupt the front's counters or buffers.
fn check_step_result(res: &KimiBatchSeqResult, tail_len: usize) -> Result<(), String> {
    let count = res.num_tokens as usize;
    if count > res.tokens.len() + tail_len {
        return Err(format!(
            "kimi_fast_batch_step returned {count} tokens for seq {} (at most {})",
            res.seq_id,
            res.tokens.len() + tail_len
        ));
    }
    if res.accepted_draft_tokens > res.drafted_tokens {
        return Err(format!(
            "kimi_fast_batch_step reported {} accepted of {} drafted tokens for seq {}",
            res.accepted_draft_tokens, res.drafted_tokens, res.seq_id
        ));
    }
    Ok(())
}

/// A logprob record must describe the token it is delivered with.
fn check_logprob_token(rec: &KimiTokenLogprob, tok: u32) -> Result<(), String> {
    if rec.token_id == tok {
        return Ok(());
    }
    let e = format!(
        "logprob record is for token {} but the engine emitted token {tok}",
        rec.token_id
    );
    eprintln!("kimi-serve: {e}");
    Err(e)
}

/// Maps each result of a batch step to the index of the sequence it belongs to in `seq_ids`.
/// Every submitted sequence must appear exactly once; otherwise tokens could reach the wrong
/// request, and the whole step is rejected.
fn match_step_results(
    seq_ids: &[u32],
    results: &[KimiBatchSeqResult],
) -> Result<[usize; KIMI_BATCH_MAX_CONCURRENCY], String> {
    let mut routes = [0usize; KIMI_BATCH_MAX_CONCURRENCY];
    let mut seen = [false; KIMI_BATCH_MAX_CONCURRENCY];
    for (r, res) in results.iter().enumerate() {
        let Some(a) = seq_ids.iter().position(|&id| id == res.seq_id) else {
            return Err(format!(
                "kimi_fast_batch_step returned seq_id {} in result {r}, which was not submitted",
                res.seq_id
            ));
        };
        if std::mem::replace(&mut seen[a], true) {
            return Err(format!(
                "kimi_fast_batch_step returned seq_id {} more than once",
                res.seq_id
            ));
        }
        routes[r] = a;
    }
    Ok(routes)
}

/// Routes one sequence's batch-step result to its HTTP handler. Returns true when the
/// sequence finished, failed, or lost its client and must be released.
fn route_step_result(
    seq: &mut ActiveBatchSeq,
    res: &KimiBatchSeqResult,
    vtable: &BatchVtable,
    handle: *mut KimiFastHandle,
    raw_lps: &mut Vec<KimiTokenLogprob>,
    tail: &[u32],
) -> bool {
    if res.status != 0 {
        let msg = format!("kimi_fast_batch_step seq {} failed: {}", seq.seq_id, res.status);
        return fail_seq(seq, msg);
    }

    if let Err(e) = check_step_result(res, tail.len()) {
        eprintln!("kimi-serve: {e}");
        return fail_seq(seq, e);
    }
    if !seq.emitted_any {
        seq.prefill_pos = seq.prefill_pos.max(res.kv_pos);
    }
    let drafted = u64::from(res.drafted_tokens);
    let accepted_draft = u64::from(res.accepted_draft_tokens);
    // Wide steps return tokens beyond KIMI_BATCH_MAX_STEP_TOKENS in `tail`.
    let count = res.num_tokens as usize;
    let decode_step = count > 0 && (seq.emitted_any || drafted > 0);
    seq.emitted_any |= count > 0;
    if decode_step {
        seq.stats.record(drafted, accepted_draft);
    }
    let mut lp_ready = false;
    if count > 0
        && let Some(req_k) = seq.top_logprobs
    {
        let Some(step_lp) = vtable.seq_step_logprobs else {
            return fail_seq(seq, "kimi_fast_seq_step_logprobs unavailable".into());
        };
        if raw_lps.len() < KIMI_BATCH_MAX_STEP_TOKENS {
            raw_lps.resize(KIMI_BATCH_MAX_STEP_TOKENS, KimiTokenLogprob::default());
        }
        let mut lp_cnt: u32 = 0;
        // Safety: handle owned exclusively by worker; raw_lps sized to KIMI_BATCH_MAX_STEP_TOKENS.
        let lprc = unsafe {
            step_lp(
                handle,
                seq.seq_id,
                raw_lps.as_mut_ptr(),
                KIMI_BATCH_MAX_STEP_TOKENS as u32,
                &mut lp_cnt,
            )
        };
        if lprc != 0 || (lp_cnt as usize) < count {
            let msg = format!(
                "kimi_fast_seq_step_logprobs failed for seq {}: rc={lprc}, count={lp_cnt}/{count}",
                seq.seq_id
            );
            return fail_seq(seq, msg);
        }
        lp_ready = req_k <= KIMI_MAX_TOP_LOGPROBS;
    }

    let mut emit_toks: Vec<u32> = Vec::with_capacity(count);
    let mut emit_logprobs: Vec<TokenLogprob> = if lp_ready {
        Vec::with_capacity(count)
    } else {
        Vec::new()
    };
    let mut hit_stop = false;
    let mut hit_len = false;
    for (tok_idx, tok) in res.step_tokens(tail).enumerate() {
        if seq.stop_ids.contains(&tok) {
            hit_stop = true;
            break;
        }
        emit_toks.push(tok);
        if lp_ready && let Some(req_k) = seq.top_logprobs {
            if let Err(e) = check_logprob_token(&raw_lps[tok_idx], tok) {
                return fail_seq(seq, e);
            }
            emit_logprobs.push(raw_lps[tok_idx].into_token_logprob(req_k));
        }
        seq.generated += 1;
        if seq.generated >= seq.max_tokens {
            hit_len = true;
            break;
        }
    }

    let client_gone = seq.cancel.load(Ordering::Acquire) || seq.tx.is_closed();
    if client_gone {
        return true;
    }
    if !emit_toks.is_empty() || decode_step {
        let tokens = BatchEvent::Tokens {
            tokens: emit_toks,
            logprobs: emit_logprobs,
            drafted,
            accepted: accepted_draft,
            decode_step,
        };
        match seq.tx.try_send(tokens) {
            Ok(()) => {}
            Err(tokio_mpsc::error::TrySendError::Closed(_)) => return true,
            Err(tokio_mpsc::error::TrySendError::Full(_)) => {
                // The handler is this far behind: end the sequence to bound the worker's memory,
                // and tell the handler once it has caught up.
                return fail_seq(seq, "response consumer fell behind the engine; request aborted".into());
            }
        }
    }

    let engine_finished = (res.flags & KIMI_BATCH_RES_FINISHED) != 0;
    if hit_stop || hit_len || engine_finished {
        let done = BatchEvent::Done {
            generated: seq.generated,
            hit_stop: hit_stop || (engine_finished && !hit_len),
            prefix_hit_tokens: seq.prefix_hit_tokens,
            stats: seq.stats.clone(),
        };
        send_terminal(seq, done);
        true
    } else {
        false
    }
}

/// Sends the terminal event of a sequence that is about to be released. When the channel is
/// full the event is kept in `undelivered_done` and delivered by `PendingDone` once there is
/// room; a handler that went away gets nothing.
fn send_terminal(seq: &mut ActiveBatchSeq, ev: BatchEvent) {
    if let Err(tokio_mpsc::error::TrySendError::Full(ev)) = seq.tx.try_send(ev) {
        seq.undelivered_done = Some(ev);
    }
}

/// Ends a sequence with an error; returns `true` (release it).
fn fail_seq(seq: &mut ActiveBatchSeq, msg: String) -> bool {
    send_terminal(seq, BatchEvent::Error(msg));
    true
}


#[cfg(feature = "KIMI_VISION")]
fn image_descriptors(images: &[crate::vision::Image]) -> Vec<VisionImage> {
    images
        .iter()
        .map(|im| VisionImage {
            patches: im.patches.as_ptr(),
            num_floats: im.patches.len() as u64,
            gh: im.gh,
            gw: im.gw,
        })
        .collect()
}

#[cfg(feature = "KIMI_VISION")]
struct ImageCancelGuard<'a, F> {
    engine: &'a HandleGuard,
    _probe: &'a F,
}

#[cfg(feature = "KIMI_VISION")]
impl<'a, F: Fn() -> bool> ImageCancelGuard<'a, F> {
    fn new(engine: &'a HandleGuard, probe: &'a F, image: &crate::vision::Image) -> Self {
        extern "C" fn check<F: Fn() -> bool>(ptr: *const c_void) -> i32 {
            // The synchronous call holds the guard and its borrowed closure.
            unsafe { (&*ptr.cast::<F>())() as i32 }
        }
        if let Some(set) = engine.lib.set_image_upload {
            unsafe { set(engine.handle, image.upload.as_ref().map_or(0, |u| u.ticket)) }
        }
        if let Some(set) = engine.lib.set_image_cancel {
            unsafe { set(engine.handle, Some(check::<F>), (probe as *const F).cast()) }
        }
        Self { engine, _probe: probe }
    }
}

#[cfg(feature = "KIMI_VISION")]
impl<F> Drop for ImageCancelGuard<'_, F> {
    fn drop(&mut self) {
        if let Some(set) = self.engine.lib.set_image_upload {
            unsafe { set(self.engine.handle, 0) }
        }
        if let Some(set) = self.engine.lib.set_image_cancel {
            unsafe { set(self.engine.handle, None, std::ptr::null()) }
        }
    }
}

#[cfg(feature = "KIMI_VISION")]
struct SingleImageGuard<'a> {
    handle: *mut KimiFastHandle,
    set: FnSingleImages,
    healthy: &'a AtomicBool,
}

#[cfg(feature = "KIMI_VISION")]
impl Drop for SingleImageGuard<'_> {
    fn drop(&mut self) {
        // The generation mutex still owns the handle, including on early return or cancellation.
        if unsafe { (self.set)(self.handle, std::ptr::null(), 0, std::ptr::null(), 0) } != 0 {
            self.healthy.store(false, Ordering::Release);
        }
    }
}

#[cfg(feature = "KIMI_VISION")]
fn install_single_images<'a>(
    eng: &HandleGuard,
    healthy: &'a AtomicBool,
    prompt: &[u32],
    images: Vec<crate::vision::Image>,
) -> Result<Option<SingleImageGuard<'a>>, String> {
    if images.is_empty() {
        return Ok(None);
    }
    let set = eng
        .lib
        .single_images
        .ok_or("single-stream image input unavailable")?;
    let descriptors = image_descriptors(&images);
    let n = u32::try_from(prompt.len()).map_err(|_| "image prompt too long")?;
    let rc = unsafe {
        set(
            eng.handle,
            prompt.as_ptr(),
            n,
            descriptors.as_ptr(),
            descriptors.len() as u32,
        )
    };
    drop(images);
    if let Some(message) = vision_rejection(rc) {
        return Err(message.into());
    }
    if rc != 0 {
        if rc <= -2 {
            healthy.store(false, Ordering::Release);
        }
        return Err(format!("image prefill setup failed: {rc}"));
    }
    Ok(Some(SingleImageGuard {
        handle: eng.handle,
        set,
        healthy,
    }))
}

fn acquire_request(
    guard: &HandleGuard,
    vt: BatchVtable,
    req: &PendingBatchReq,
    sid: &mut u32,
    hit: &mut u32,
) -> i32 {
    let p = &req.params;
    let n = p.prompt.len() as u32;
    let max = p.max_tokens.max(1) as u32;
    // The scheduler exclusively owns the handle. All borrowed buffers live until acquire returns.
    unsafe {
        #[cfg(feature = "KIMI_VISION")]
        if !req.images.is_empty() {
            let Some(acquire) = vt.acquire_images else {
                return -1;
            };
            let cancelled = || req.cancel.load(Ordering::Acquire) || req.tx.is_closed();
            let _probe = ImageCancelGuard::new(guard, &cancelled, &req.images[0]);
            let images = image_descriptors(&req.images);
            if let Some(acquire_hashed) = vt.acquire_images_hashed {
                let hashes: Vec<_> = req.images.iter().map(|im| im.hash).collect();
                return acquire_hashed(guard.handle, p.prompt.as_ptr(), n, p.seed, p.temperature, p.top_p,
                                      max, sid, hit, images.as_ptr(), images.len() as u32, hashes.as_ptr());
            }
            return acquire(
                guard.handle,
                p.prompt.as_ptr(),
                n,
                p.seed,
                p.temperature,
                p.top_p,
                max,
                sid,
                hit,
                images.as_ptr(),
                images.len() as u32,
            );
        }
        (vt.seq_acquire)(
            guard.handle,
            p.prompt.as_ptr(),
            n,
            p.seed,
            p.temperature,
            p.top_p,
            max,
            sid,
            hit,
        )
    }
}

fn admit_pending(
    guard: &HandleGuard,
    vtable: BatchVtable,
    max_concurrency: usize,
    active: &mut Vec<ActiveBatchSeq>,
    pending: &mut VecDeque<PendingBatchReq>,
    zombie_releases: &mut Vec<u32>,
    healthy: &AtomicBool,
    prefix_counters: &PrefixCacheCounters,
    release_seq: &impl Fn(u32, &mut Vec<u32>),
    consecutive_priority: &mut usize,
    released: u64,
) {
    let now = Instant::now();
    // With nothing running no capacity will be freed: every request may be tried now.
    let force = active.is_empty();
    // 3. Admit pending requests up to `max_concurrency` (counting unreleased zombie slots!).
    while active.len() + zombie_releases.len() < max_concurrency {
        let eligible = pending.iter().enumerate().filter(|(_, req)| {
            req.prefix_wait.is_none_or(|(sid, pos, at_release)| {
                released != at_release || !active.iter().any(|s| s.seq_id == sid && s.prefix_wait_position() == pos)
            })
        });
        let Some(head_pos) = pick_admission(eligible.clone().map(|(_, r)| r.priority), *consecutive_priority)
        else {
            break;
        };
        let Some((head, head_req)) = eligible.clone().nth(head_pos) else { break };
        let ready = |i: usize| force || pending[i].gate.is_none_or(|g| g.is_open(released, now));
        let indices = eligible.skip(head_pos).map(|(i, _)| i);
        let Some(idx) = choose_ready(indices, ready, head_req.bypassed) else { break };
        let Some(mut req) = pending.remove(idx) else {
            break;
        };
        if req.cancel.load(Ordering::Acquire) || req.tx.is_closed() {
            continue;
        }
        if req.params.prompt.is_empty() {
            let _ = req.tx.try_send(BatchEvent::Error("empty prompt".into()));
            continue;
        }
        if !healthy.load(Ordering::Acquire) {
            let _ = req.tx.try_send(BatchEvent::Error(
                "engine unhealthy after prior fatal device/RDMA error".into(),
            ));
            continue;
        }

        let mut seq_id: u32 = 0;
        let mut prefix_hit: u32 = 0;
        let rc = acquire_request(guard, vtable, &req, &mut seq_id, &mut prefix_hit);

        #[cfg(feature = "KIMI_VISION")]
        if let Some(message) = vision_rejection(rc) {
            let _ = req.tx.try_send(BatchEvent::Error(message.into()));
            continue;
        }

        // A probe that loses capacity to an incumbent waits for progress within its health deadline.
        let rc = if rc == KIMI_BATCH_ERR_KV_CAP && req.priority && !active.is_empty() {
            KIMI_BATCH_ERR_ADMISSION
        } else {
            rc
        };
        if rc == 0 && idx > head {
            pending[head].bypassed += 1;
        }
        if rc == 0 {
            // Native acquire has finished reading the host patches into the projection slab.
            #[cfg(feature = "KIMI_VISION")]
            drop(std::mem::take(&mut req.images));
            let prompt_len_u32 = req.params.prompt.len() as u32;
            // Not page aligned in general: with KIMI_PARTIAL_TIP_CACHE a hit ends inside the cached partial page
            // of a finished sequence (full pages + tip length).
            if prefix_hit > prompt_len_u32 {
                release_seq(seq_id, zombie_releases);
                let _ = req.tx.try_send(BatchEvent::Error(format!(
                    "kimi_fast_seq_acquire returned invalid prefix_hit_tokens={prefix_hit} for prompt_len={prompt_len_u32}"
                )));
                continue;
            }
            prefix_counters.record_acquire(u64::from(prefix_hit));
            if let Some(req_k) = req.params.top_logprobs {
                let Some(set_lp) = vtable.seq_set_logprobs else {
                    release_seq(seq_id, zombie_releases);
                    let _ = req.tx.try_send(BatchEvent::Error(
                        "logprobs symbols unavailable in loaded libkimi_fast.so".into(),
                    ));
                    continue;
                };
                let extract_k = (req_k as u32).clamp(1, KIMI_MAX_TOP_LOGPROBS as u32);
                // Safety: seq_id was just acquired and guard.handle is exclusively owned here.
                let lprc = unsafe { set_lp(guard.handle, seq_id, extract_k) };
                if lprc != 0 {
                    release_seq(seq_id, zombie_releases);
                    let _ = req.tx.try_send(BatchEvent::Error(format!(
                        "kimi_fast_seq_set_logprobs failed: {lprc}"
                    )));
                    continue;
                }
            }
            if req
                .tx
                .try_send(BatchEvent::Admitted {
                    prefix_hit_tokens: prefix_hit,
                    active: active.len() + 1,
                })
                .is_err()
            {
                release_seq(seq_id, zombie_releases);
                continue;
            }
            *consecutive_priority = if req.priority {
                *consecutive_priority + 1
            } else {
                0
            };
            active.push(ActiveBatchSeq {
                seq_id,
                prefill_pos: prefix_hit,
                max_tokens: req.params.max_tokens.max(1),
                stop_ids: req.params.stop_ids,
                top_logprobs: req.params.top_logprobs,
                generated: 0,
                prefix_hit_tokens: prefix_hit,
                stats: SpecStats::default(),
                cancel: req.cancel,
                tx: req.tx,
                emitted_any: false,
                undelivered_done: None,
                _hold: req.hold,
            });
        } else if rc == KIMI_BATCH_ERR_PREFIX_WAIT
            && let Some(producer) = active.iter().find(|seq| seq.seq_id == seq_id)
        {
            req.prefix_wait = Some((seq_id, producer.prefix_wait_position(), released));
            req.gate = None;
            pending.insert(idx, req);
        } else if rc == KIMI_BATCH_ERR_KV_CAP {
            let _ = req.tx.try_send(BatchEvent::Error(KV_CAP_REJECTED.into()));
        } else if rc == KIMI_BATCH_ERR_HOST_OOM {
            let _ = req.tx.try_send(BatchEvent::Error(HOST_OOM_REJECTED.into()));
        } else if active.is_empty() && rc == KIMI_BATCH_ERR_ADMISSION {
            // Nothing runs that could free capacity: the engine has rejected this request.
            let _ = req.tx.try_send(BatchEvent::Error(
                "engine memory admission rejected request".into(),
            ));
        } else if rc == KIMI_BATCH_ERR_ADMISSION || (rc == -2 && !active.is_empty()) {
            // Transient admission backpressure: keep the queue position, wait for capacity
            // (measured from the end of the failed call), and send no other prompt in vain
            // during this pass.
            req.gate = Some(AdmissionGate::after_failure(req.gate, released, Instant::now()));
            pending.insert(idx, req);
            break;
        } else {
            if rc <= -2 && rc != KIMI_BATCH_ERR_ADMISSION && rc != -11 && rc != -12 {
                healthy.store(false, Ordering::Release);
            }
            let _ = req.tx.try_send(BatchEvent::Error(format!(
                "kimi_fast_seq_acquire failed: {rc}"
            )));
        }
    }
}

/// Releases a sequence, retrying once after an error. `NOT_FOUND` on the first call means the
/// sequence is already gone. `NOT_FOUND` after a failed call is not a clean release: the failed
/// call may have retired the sequence on some ranks but not others, so the engine state is no
/// longer trusted and the engine is latched unhealthy. A release that fails twice also latches
/// it; the sequence keeps its slot and is not released again.
fn release_sequence(
    vtable: &BatchVtable,
    handle: *mut KimiFastHandle,
    seq_id: u32,
    healthy: &AtomicBool,
    zombies: &mut Vec<u32>,
) {
    // Safety: the worker owns the handle exclusively; seq_id came from seq_acquire.
    let first = unsafe { (vtable.seq_release)(handle, seq_id) };
    if first == 0 || first == KIMI_BATCH_ERR_NOT_FOUND {
        return;
    }
    // Safety: as above.
    let retry = unsafe { (vtable.seq_release)(handle, seq_id) };
    if retry == 0 {
        return;
    }
    healthy.store(false, Ordering::Release);
    if retry == KIMI_BATCH_ERR_NOT_FOUND {
        eprintln!(
            "kimi-serve: release of seq {seq_id} failed ({first}) and its retry found no sequence; engine state is inconsistent, marking the engine unhealthy"
        );
    } else {
        eprintln!(
            "kimi-serve: release of seq {seq_id} failed twice ({first}, {retry}); marking the engine unhealthy"
        );
        if !zombies.contains(&seq_id) {
            zombies.push(seq_id);
        }
    }
}

/// Recovery from batch steps the engine rejects with `KIMI_BATCH_ERR_ADMISSION`: no forward ran
/// and every sequence is unchanged, so any subset may be stepped instead. A rejected step is
/// retried after a backoff (50 ms doubling, from the end of the failed call); any change of the
/// active set starts over. While steps are being rejected no request is admitted.
///
/// After `STEP_REJECT_LIMIT` rejections of the whole batch, its sequences are stepped one at a
/// time, each until it runs or has been rejected `STEP_REJECT_LIMIT` times alone with nothing
/// else changing; only such a sequence is ended. Once every sequence has run alone, the whole
/// batch is tried again, and one more rejection returns to stepping them one at a time.
#[derive(Default)]
struct StepRejection {
    /// Backoff before the next attempt; `None` while steps are not being rejected.
    gate: Option<AdmissionGate>,
    /// Index into the active set of the sequence stepped alone.
    solo: Option<usize>,
}

impl StepRejection {
    fn rejecting(&self) -> bool {
        self.gate.is_some()
    }

    /// Starts over when the active set changed since the last rejection.
    fn observe_releases(&mut self, released: u64) {
        if self.gate.is_some_and(|g| g.released_at != released) {
            *self = Self::default();
        }
    }

    fn retry_at(&self) -> Option<Instant> {
        self.gate.map(|g| g.retry_at)
    }

    /// Active-set indices of the sequences in the next step.
    fn members(&self, n_active: usize) -> std::ops::Range<usize> {
        match self.solo {
            Some(i) => i..i + 1,
            None => 0..n_active,
        }
    }

    fn immediate(released: u64, failures: u32) -> Option<AdmissionGate> {
        Some(AdmissionGate {
            released_at: released,
            retry_at: Instant::now(),
            failures,
        })
    }

    /// Records a rejected step; returns the active-set index of a sequence to end, if any.
    fn rejected(&mut self, released: u64, n_active: usize) -> Option<usize> {
        let gate = AdmissionGate::after_failure(self.gate, released, Instant::now());
        if gate.failures < STEP_REJECT_LIMIT {
            self.gate = Some(gate);
            return None;
        }
        match self.solo {
            None if n_active > 1 => {
                self.solo = Some(0);
                self.gate = Self::immediate(released, 0);
                None
            }
            solo => {
                *self = Self::default();
                Some(solo.unwrap_or(0))
            }
        }
    }

    /// Records a step that ran. `released` is the count from before its results were routed, so
    /// a sequence finishing in this step still counts as a change of the active set.
    fn succeeded(&mut self, released: u64, n_active: usize) {
        match self.solo {
            None => *self = Self::default(),
            Some(i) if i + 1 < n_active => {
                self.solo = Some(i + 1);
                self.gate = Self::immediate(released, 0);
            }
            Some(_) => {
                self.solo = None;
                self.gate = Self::immediate(released, STEP_REJECT_LIMIT - 1);
            }
        }
    }
}

/// A cancelled or abandoned request is waiting to be swept: the worker must not sleep.
fn any_abandoned(active: &[ActiveBatchSeq], pending: &VecDeque<PendingBatchReq>) -> bool {
    active
        .iter()
        .any(|s| s.cancel.load(Ordering::Acquire) || s.tx.is_closed())
        || pending
            .iter()
            .any(|r| r.cancel.load(Ordering::Acquire) || r.tx.is_closed())
}

/// Ends a sequence the engine has no capacity to continue: `Done` (reported as
/// `finish_reason: "length"`) when it has produced output, else a retryable error.
fn finish_for_capacity(seq: &mut ActiveBatchSeq) {
    eprintln!(
        "kimi-serve: ending seq {} after {} tokens: the engine keeps rejecting batch steps for lack of capacity",
        seq.seq_id, seq.generated
    );
    let ev = if seq.generated > 0 {
        BatchEvent::Done {
            generated: seq.generated,
            hit_stop: false,
            prefix_hit_tokens: seq.prefix_hit_tokens,
            stats: seq.stats.clone(),
        }
    } else {
        BatchEvent::Error(CAPACITY_REJECTED.into())
    };
    send_terminal(seq, ev);
}

fn run_batch_worker(
    guard: HandleGuard,
    vtable: BatchVtable,
    max_concurrency: usize,
    inbox: Arc<(Mutex<SchedInbox>, Condvar)>,
    healthy: Arc<AtomicBool>,
    prefix_counters: Arc<PrefixCacheCounters>,
    graph_counters: Arc<GraphCacheCounters>,
    steps: Arc<AtomicU64>,
    deferred: Arc<AtomicBool>,
) {
    let mut pending: VecDeque<PendingBatchReq> = VecDeque::new();
    let mut active: Vec<ActiveBatchSeq> = Vec::with_capacity(max_concurrency);
    let mut zombie_releases: Vec<u32> = Vec::new();
    let mut raw_lps: Vec<KimiTokenLogprob> = Vec::new();
    let mut consecutive_priority: usize = 0;
    let mut pending_done: Vec<PendingDone> = Vec::new();
    // Sequences released so far: a change may let a waiting request in.
    let released = std::cell::Cell::new(0u64);
    let mut rejection = StepRejection::default();

    let release_seq = |seq_id: u32, zombies: &mut Vec<u32>| {
        released.set(released.get() + 1);
        release_sequence(&vtable, guard.handle, seq_id, &healthy, zombies);
    };

    loop {
        // 1. Drain newly arrived requests (sleep on condvar only when completely idle).
        let shutdown = {
            let (lock, cvar) = &*inbox;
            let Ok(mut g) = lock.lock() else {
                break;
            };
            while !g.shutdown && g.queue.is_empty() && active.is_empty() && pending.is_empty() {
                if !pending_done.is_empty() {
                    g = match cvar.wait_timeout(g, UNDELIVERED_DONE_RETRY) {
                        Ok((ng, _)) => ng,
                        Err(_) => return,
                    };
                    break;
                }
                g = match cvar.wait(g) {
                    Ok(ng) => ng,
                    Err(_) => return,
                };
            }
            // Backoff after a rejected step. Cancellation flags are checked under the inbox lock
            // that `notify` takes, so a cancellation before the wait is seen here and one after
            // it wakes the wait.
            if let Some(retry_at) = rejection.retry_at()
                && g.queue.is_empty()
                && !g.shutdown
                && Instant::now() < retry_at
                && !any_abandoned(&active, &pending)
            {
                let wait = retry_at.saturating_duration_since(Instant::now());
                g = match cvar.wait_timeout(g, wait) {
                    Ok((ng, _)) => ng,
                    Err(_) => return,
                };
            }
            while let Some(req) = g.queue.pop_front() {
                if req.priority {
                    // FIFO among priority requests, ahead of every regular request.
                    let pos = pending.iter().take_while(|r| r.priority).count();
                    pending.insert(pos, req);
                } else {
                    pending.push_back(req);
                }
            }
            g.shutdown
        };

        retry_pending_done(&mut pending_done);

        if shutdown {
            for mut seq in active.drain(..) {
                send_terminal(&mut seq, BatchEvent::Error("server shutting down".into()));
                release_seq(seq.seq_id, &mut zombie_releases);
            }
            for req in pending.drain(..) {
                let _ = req
                    .tx
                    .try_send(BatchEvent::Error("server shutting down".into()));
            }
            break;
        }

        // 2. Immediate cancellation sweep across BOTH pending and active sequences!
        pending.retain(|req| !req.cancel.load(Ordering::Acquire) && !req.tx.is_closed());
        let mut i = 0;
        while i < active.len() {
            if active[i].cancel.load(Ordering::Acquire) || active[i].tx.is_closed() {
                let seq = active.swap_remove(i);
                release_seq(seq.seq_id, &mut zombie_releases);
            } else {
                i += 1;
            }
        }

        rejection.observe_releases(released.get());
        deferred.store(rejection.rejecting(), Ordering::Release);
        // While steps are rejected for lack of capacity, admitting more would only add to it.
        if !rejection.rejecting() {
            admit_pending(
                &guard,
                vtable,
                max_concurrency,
                &mut active,
                &mut pending,
                &mut zombie_releases,
                &healthy,
                &prefix_counters,
                &release_seq,
                &mut consecutive_priority,
                released.get(),
            );
        }

        if active.is_empty() {
            rejection = StepRejection::default();
            // With nothing running, admission has tried every queued request (and answered
            // each one the engine rejected); requests left over can only be refused because
            // the engine is unhealthy and released slots are still held.
            if !healthy.load(Ordering::Acquire) {
                for req in pending.drain(..) {
                    let _ = req.tx.try_send(BatchEvent::Error(
                        "engine unhealthy after prior fatal device/RDMA error".into(),
                    ));
                }
            }
            continue;
        }

        if rejection.retry_at().is_some_and(|t| Instant::now() < t) {
            continue;
        }

        // 4. Execute ONE heterogeneous continuous-batching step across the active sequences
        // (or the one being stepped alone).
        let members = rejection.members(active.len().min(KIMI_BATCH_MAX_CONCURRENCY));
        let first_member = members.start;
        let n_active = members.len();
        let mut seq_ids = [0u32; KIMI_BATCH_MAX_CONCURRENCY];
        let mut results = [KimiBatchSeqResult::default(); KIMI_BATCH_MAX_CONCURRENCY];
        for (idx, seq) in active[members].iter().enumerate() {
            seq_ids[idx] = seq.seq_id;
        }

        let mut tails = [[0; BATCH_TAIL_TOKENS]; KIMI_BATCH_MAX_CONCURRENCY];
        // Safety: the worker owns the handle and both output arrays cover every active sequence.
        let rc = unsafe {
            if let Some(step) = vtable.batch_step_wide_stops {
                // A wide bet is possible only for a single stepped sequence.
                let stops = if n_active == 1 { active[first_member].stop_ids.as_slice() } else { &[] };
                step(guard.handle, seq_ids.as_ptr(), n_active as u32, results.as_mut_ptr(),
                     tails.as_mut_ptr(), stops.as_ptr(), stops.len() as u32)
            } else if let Some(step) = vtable.batch_step_wide {
                step(
                    guard.handle,
                    seq_ids.as_ptr(),
                    n_active as u32,
                    results.as_mut_ptr(),
                    tails.as_mut_ptr(),
                )
            } else {
                (vtable.batch_step)(
                    guard.handle,
                    seq_ids.as_ptr(),
                    n_active as u32,
                    results.as_mut_ptr(),
                )
            }
        };

        if rc == KIMI_BATCH_ERR_ADMISSION {
            let n_all = active.len().min(KIMI_BATCH_MAX_CONCURRENCY);
            if let Some(idx) = rejection.rejected(released.get(), n_all) {
                let mut seq = active.swap_remove(idx);
                finish_for_capacity(&mut seq);
                release_seq(seq.seq_id, &mut zombie_releases);
                pending_done.extend(PendingDone::from_finished(seq));
            }
            continue;
        }
        let released_before = released.get();
        let routes = if rc != 0 {
            rejection = StepRejection::default();
            // A step that failed after the engine committed to it (-12 included) leaves the
            // ranks out of step: every code below -1 but the agreed rejection is fatal.
            if rc <= -2 && rc != KIMI_BATCH_ERR_NOT_FOUND {
                healthy.store(false, Ordering::Release);
            }
            Err(format!("kimi_fast_batch_step failed: {rc}"))
        } else {
            match_step_results(&seq_ids[..n_active], &results[..n_active]).inspect_err(|e| {
                eprintln!("kimi-serve: {e}; marking the engine unhealthy");
                healthy.store(false, Ordering::Release);
            })
        };
        let routes = match routes {
            Ok(r) => r,
            Err(msg) => {
                for mut seq in active.drain(..) {
                    send_terminal(&mut seq, BatchEvent::Error(msg.clone()));
                    release_seq(seq.seq_id, &mut zombie_releases);
                    pending_done.extend(PendingDone::from_finished(seq));
                }
                continue;
            }
        };
        rejection.succeeded(released_before, active.len().min(KIMI_BATCH_MAX_CONCURRENCY));
        steps.fetch_add(1, Ordering::Release);
        graph_counters.record(&results[0].graph_stats);
        graph_counters.record_dynk(&guard);
        graph_counters.record_wide_copy(&guard);

        // 5. Route per-sequence results back to each async HTTP handler and release finished/cancelled seqs.
        let mut finished_indices: Vec<usize> = Vec::new();
        for (res_idx, res) in results.iter().take(n_active).enumerate() {
            let active_idx = first_member + routes[res_idx];
            let tail: &[u32] = if vtable.batch_step_wide_stops.is_some() || vtable.batch_step_wide.is_some() {
                &tails[res_idx]
            } else {
                &[]
            };
            if route_step_result(
                &mut active[active_idx],
                res,
                &vtable,
                guard.handle,
                &mut raw_lps,
                tail,
            ) {
                finished_indices.push(active_idx);
            }
        }

        // Remove & release finished/cancelled sequences in descending index order.
        finished_indices.sort_unstable();
        finished_indices.dedup();
        for idx in finished_indices.into_iter().rev() {
            let seq = active.swap_remove(idx);
            release_seq(seq.seq_id, &mut zombie_releases);
            pending_done.extend(PendingDone::from_finished(seq));
        }
    }
}

/// Turns single-stream logprobs off again when a request that enabled them ends.
struct LogprobResetGuard<'a> {
    eng: &'a mut HandleGuard,
    vt: Option<SingleLogprobsVtable>,
}

impl Drop for LogprobResetGuard<'_> {
    fn drop(&mut self) {
        if let Some(vt) = self.vt
            && !self.eng.handle.is_null()
            && self.eng.last_single_top_logprobs != 0
        {
            // Safety: handle still valid while mutex guard `eng` is alive.
            if unsafe { (vt.set_top_logprobs)(self.eng.handle, 0) } == 0 {
                self.eng.last_single_top_logprobs = 0;
            }
        }
    }
}

enum EngineMode {
    SingleStream(Mutex<HandleGuard>),
    Batched(BatchScheduler),
}

pub struct FastEngine {
    #[cfg(feature = "KIMI_VISION")]
    uploader: Option<(Arc<NativeHandle>, Arc<tokio::sync::Semaphore>)>,
    #[cfg(feature = "KIMI_VISION")]
    pub vision: Option<bool>,
    #[cfg(feature = "KIMI_VISION")]
    pub vision_preferred_rank: Option<u64>,
    #[cfg(feature = "KIMI_VISION")]
    pub vision_tower_rank: Option<u64>,
    mode: EngineMode,
    healthy: Arc<AtomicBool>,
    prefix_counters: Arc<PrefixCacheCounters>,
    graph_counters: Arc<GraphCacheCounters>,
    pub caps: EngineCaps,
    pub max_batch_rows: usize,
    pub spec_len: usize,
    pub use_dspark: bool,
    pub tree_budget: Option<u32>,
}

impl FastEngine {
    pub fn open(lib: KimiFastLib, p: &InitParams<'_>) -> Result<Self, String> {
        Self::open_with_turbo(lib, p, false)
    }

    /// Like [`FastEngine::open`]; `enable_turbo` selects the opt-in lossy W4A8 / W6A8 dense decode weights
    /// (`--turbo`, mix fixed by the library's build profile). Every rank of a cluster must pass the same value (checked by the startup digest).
    pub fn open_with_turbo(
        lib: KimiFastLib,
        p: &InitParams<'_>,
        enable_turbo: bool,
    ) -> Result<Self, String> {
        Self::open_with_options(lib, p, enable_turbo, false)
    }

    pub fn open_with_options(
        lib: KimiFastLib,
        p: &InitParams<'_>,
        enable_turbo: bool,
        kv_admission_cap: bool,
    ) -> Result<Self, String> {
        Self::open_for_serving(lib, p, enable_turbo, kv_admission_cap, IncrementalTokenize::Off)
            .map(|(engine, _)| engine)
    }

    /// Guarded turbo engines need every rank's tokenizer before startup agreement.
    /// Return it for reuse by the HTTP server on rank zero.
    pub fn open_for_serving(
        lib: KimiFastLib,
        p: &InitParams<'_>,
        enable_turbo: bool,
        kv_admission_cap: bool,
        mode: IncrementalTokenize,
    ) -> Result<(Self, Option<KimiTokenizer>), String> {
        Self::open_with_glp(lib, p, enable_turbo, kv_admission_cap, mode, None)
    }

    pub fn open_with_glp(
        lib: KimiFastLib,
        p: &InitParams<'_>,
        enable_turbo: bool,
        kv_admission_cap: bool,
        mode: IncrementalTokenize,
        glp: Option<&crate::cli::Glp>,
    ) -> Result<(Self, Option<KimiTokenizer>), String> {
        let init = if enable_turbo { lib.edv_initializer() } else { None };
        let tokenizer = init
            .map(|_| KimiTokenizer::open_dir_with_mode(p.pack_path, mode))
            .transpose()?;
        let ids = tokenizer.as_ref().map(KimiTokenizer::edv_special_ids);
        let edv = init.zip(ids.as_deref());
        let force_single = std::env::var("KIMI_SERVE_SINGLE_STREAM")
            .ok()
            .as_deref()
            == Some("1");
        let engine = Self::open_mode(lib, p, enable_turbo, kv_admission_cap, force_single, edv, glp)?;
        Ok((engine, tokenizer))
    }

    fn open_mode(
        lib: KimiFastLib,
        p: &InitParams<'_>,
        enable_turbo: bool,
        kv_admission_cap: bool,
        force_single: bool,
        edv: Option<(FnInitEdv, &[u32])>,
        glp: Option<&crate::cli::Glp>,
    ) -> Result<Self, String> {
        let pack_c =
            CString::new(p.pack_path.to_string_lossy().as_ref()).map_err(|e| e.to_string())?;
        let rdma_c = CString::new(p.rdma_devs).map_err(|e| e.to_string())?;
        let peers_c = CString::new(p.peers).map_err(|e| e.to_string())?;

        let cfg = KimiFastConfig {
            rank: p.rank,
            world_size: p.world_size,
            max_context: p.max_context,
            max_batch_rows: p.max_batch_rows,
            enable_ec_mxfp8: u32::from(p.enable_ec_mxfp8),
            enable_dspark: u32::from(p.enable_dspark),
            enable_l2_prefetch: u32::from(p.enable_l2_prefetch),
            pack_path: pack_c.as_ptr(),
            rdma_devs: rdma_c.as_ptr(),
            peers: peers_c.as_ptr(),
        };

        let handle = lib.init_handle(&cfg, enable_turbo, kv_admission_cap, edv, glp)?;

        // Fail-closed capability negotiation via `kimi_fast_query_caps`.
        // Batched mode & stochastic sampling require a valid `abi_version == 1` caps response.
        let batch_vtable = lib.batch;
        let mut raw_caps = KimiFastCaps::default();
        let has_valid_caps = match lib.query_caps {
            Some(qfn) => {
                // Safety: handle just returned by `kimi_fast_init`.
                unsafe {
                    qfn(handle, &mut raw_caps) == 0
                        && raw_caps.abi_version == KIMI_BATCH_ABI_VERSION
                }
            }
            None => false,
        };

        let caps = if has_valid_caps {
            let can_batch = batch_vtable.is_some()
                && raw_caps.supports_batching != 0
                && raw_caps.max_concurrency > 0;
            EngineCaps {
                max_context_tokens: if raw_caps.max_context_tokens > 0 {
                    raw_caps.max_context_tokens
                } else {
                    p.max_context
                },
                max_concurrency: if can_batch {
                    raw_caps
                        .max_concurrency
                        .clamp(1, KIMI_BATCH_MAX_CONCURRENCY as u32)
                } else {
                    1
                },
                kv_pool_tokens: if raw_caps.kv_pool_tokens > 0 {
                    raw_caps.kv_pool_tokens
                } else {
                    u64::from(p.max_context)
                },
                supports_t_gt_0: can_batch && raw_caps.supports_t_gt_0 != 0,
                supports_batching: can_batch,
                supports_prefix_cache: can_batch && raw_caps.supports_prefix_cache != 0,
                kv_precision: raw_caps.kv_precision,
                supports_logprobs: if can_batch {
                    raw_caps.supports_logprobs != 0
                        && batch_vtable.is_some_and(|b| {
                            b.seq_set_logprobs.is_some() && b.seq_step_logprobs.is_some()
                        })
                } else {
                    lib.single_logprobs.is_some()
                },
            }
        } else {
            EngineCaps {
                max_context_tokens: p.max_context,
                max_concurrency: 1,
                kv_pool_tokens: u64::from(p.max_context),
                supports_t_gt_0: false,
                supports_batching: false,
                supports_prefix_cache: false,
                kv_precision: 0,
                supports_logprobs: lib.single_logprobs.is_some(),
            }
        };
        let native_single_context = has_valid_caps
            && raw_caps.max_context_tokens != 0
            && (raw_caps.reserved[0] & CAP_SINGLE_NATIVE_CONTEXT) != 0;

        #[cfg(feature = "KIMI_VISION")]
        let vision_api = if !force_single && caps.supports_batching {
            batch_vtable.is_some_and(|vt| vt.acquire_images.is_some())
        } else {
            lib.single_images.is_some()
        };
        #[cfg(feature = "KIMI_VISION")]
        let vision = vision_api.then_some(has_valid_caps && (raw_caps.reserved[0] & 1) != 0 && p.rank == 0 &&
            (raw_caps.reserved[2] <= 1 || (lib.upload_images.is_some() && lib.set_image_upload.is_some())));
        let aligned_chunk = {
            let m = (p.max_batch_rows as usize).max(6);
            m - (m % 6)
        };
        let single_logprobs = lib.single_logprobs.is_some() && (!native_single_context || raw_caps.supports_logprobs != 0);
        let single_prefix = native_single_context && raw_caps.supports_prefix_cache != 0 && lib.single_prefix.is_some();

        let native = Arc::new(NativeHandle { lib, handle });
        #[cfg(feature = "KIMI_VISION")]
        let uploader = (vision == Some(true) && raw_caps.reserved[2] > 1)
            .then(|| (native.clone(), Arc::new(tokio::sync::Semaphore::new(1))));
        let guard = HandleGuard {
            native,
            step_seq: 0,
            last_single_top_logprobs: 0,
            greedy_sampling_set: false,
        };
        let healthy = Arc::new(AtomicBool::new(true));
        let prefix_counters = Arc::new(PrefixCacheCounters::default());
        let graph_counters = Arc::new(GraphCacheCounters::default());

        if p.rank == 0 {
            graph_counters.record_wide_copy(&guard);
        }

        // Follower ranks (rank > 0) stay in SingleStream mode to call `run_follower`.
        let (mode, caps) = if p.rank == 0 && caps.supports_batching && !force_single {
            let vt = batch_vtable.expect("batch vtable present when supports_batching is true");
            let sched = BatchScheduler::start(
                guard,
                vt,
                caps.max_concurrency as usize,
                healthy.clone(),
                prefix_counters.clone(),
                graph_counters.clone(),
            )?;
            (EngineMode::Batched(sched), caps)
        } else {
            (
                EngineMode::SingleStream(Mutex::new(guard)),
                EngineCaps {
                    supports_prefix_cache: single_prefix,
                    ..caps.single_stream(single_logprobs, p.world_size, native_single_context)
                },
            )
        };

        Ok(Self {
            #[cfg(feature = "KIMI_VISION")]
            uploader,
            #[cfg(feature = "KIMI_VISION")]
            vision,
            #[cfg(feature = "KIMI_VISION")]
            vision_preferred_rank: has_valid_caps.then(|| raw_caps.reserved[1].checked_sub(1)).flatten(),
            #[cfg(feature = "KIMI_VISION")]
            // Older vision libraries exclusively load on rank zero and leave reserved[2] zero.
            vision_tower_rank: vision.filter(|on| *on).map(|_| raw_caps.reserved[2].saturating_sub(1)),
            mode,
            healthy,
            prefix_counters,
            graph_counters,
            caps,
            max_batch_rows: aligned_chunk,
            spec_len: p.spec_len.clamp(1, KIMI_MAX_DECODE_M),
            use_dspark: p.enable_dspark,
            tree_budget: p.tree_budget,
        })
    }

    pub fn supports_batching(&self) -> bool {
        matches!(self.mode, EngineMode::Batched(_))
    }

    pub fn prefix_counters(&self) -> Arc<PrefixCacheCounters> {
        self.prefix_counters.clone()
    }

    pub fn graph_counters(&self) -> Arc<GraphCacheCounters> {
        self.graph_counters.clone()
    }

    /// Submits a request to the async continuous-batching scheduler (zero global mutex!).
    pub fn submit_batch(
        &self,
        params: BatchGenParams,
        cancel: Arc<AtomicBool>,
    ) -> Result<tokio_mpsc::Receiver<BatchEvent>, String> {
        self.submit_batch_inner(params, cancel, false, None, #[cfg(feature = "KIMI_VISION")] Vec::new())
    }

    /// Like `submit_batch`, but admitted ahead of queued regular requests (at most
    /// `MAX_CONSECUTIVE_PRIORITY_ADMISSIONS` in a row while a regular request waits). Intended
    /// only for minimal health probes (`max_tokens = 1`).
    ///
    /// `hold` is dropped only when the scheduler worker discards the request (completion,
    /// error, cancellation sweep, or shutdown), never merely because the caller stopped
    /// waiting. Passing a concurrency permit therefore bounds requests that are still owned
    /// by a stalled native call.
    pub fn submit_batch_priority(
        &self,
        params: BatchGenParams,
        cancel: Arc<AtomicBool>,
        hold: SubmitHold,
    ) -> Result<tokio_mpsc::Receiver<BatchEvent>, String> {
        self.submit_batch_inner(params, cancel, true, Some(hold), #[cfg(feature = "KIMI_VISION")] Vec::new())
    }

    #[cfg(all(feature = "KIMI_VISION", not(unix)))]
    pub(crate) async fn upload_images(&self, images: Vec<crate::vision::Image>)
        -> Result<Vec<crate::vision::Image>, &'static str>
    {
        if self.uploader.is_some() { Err(VISION_TRANSFER_REJECTED) } else { Ok(images) }
    }

    #[cfg(all(feature = "KIMI_VISION", unix))]
    pub(crate) async fn upload_images(&self, mut images: Vec<crate::vision::Image>)
        -> Result<Vec<crate::vision::Image>, &'static str>
    {
        let Some((native, slots)) = &self.uploader else { return Ok(images) };
        let permit = tokio::time::timeout(Duration::from_secs(30), slots.clone().acquire_owned())
            .await.map_err(|_| VISION_TRANSFER_REJECTED)?.map_err(|_| VISION_TRANSFER_REJECTED)?;
        let native = native.clone();
        let (probe, _request) = tokio::sync::oneshot::channel::<()>();
        tokio::task::spawn_blocking(move || {
            extern "C" fn cancelled(ctx: *const c_void) -> i32 {
                unsafe { &*ctx.cast::<tokio::sync::oneshot::Sender<()>>() }.is_closed() as i32
            }
            use std::os::fd::FromRawFd;
            let descriptors = image_descriptors(&images);
            let upload = native.lib.upload_images.ok_or(VISION_TRANSFER_REJECTED)?;
            let mut ticket = 0;
            let fd = unsafe { upload(native.handle, descriptors.as_ptr(), descriptors.len() as u32,
                                     &mut ticket, cancelled, (&raw const probe).cast()) };
            if fd < 0 { return Err(VISION_TRANSFER_REJECTED); }
            // The native API transfers ownership of this connected payload socket.
            let socket = unsafe { std::fs::File::from_raw_fd(fd) };
            if ticket == 0 { return Err(VISION_TRANSFER_REJECTED); }
            images[0].upload = Some(crate::vision::Upload { ticket, _socket: socket, _slot: permit });
            Ok(images)
        }).await.map_err(|_| VISION_TRANSFER_REJECTED)?
    }

    pub(crate) fn submit_chat(
        &self, params: BatchGenParams, cancel: Arc<AtomicBool>,
        #[cfg(feature = "KIMI_VISION")]
        images: Vec<crate::vision::Image>,
    ) -> Result<tokio_mpsc::Receiver<BatchEvent>, String> {
        self.submit_batch_inner(params, cancel, false, None, #[cfg(feature = "KIMI_VISION")] images)
    }

    fn submit_batch_inner(
        &self,
        params: BatchGenParams,
        cancel: Arc<AtomicBool>,
        priority: bool,
        hold: Option<SubmitHold>,
        #[cfg(feature = "KIMI_VISION")]
        images: Vec<crate::vision::Image>,
    ) -> Result<tokio_mpsc::Receiver<BatchEvent>, String> {
        if !self.healthy.load(Ordering::Acquire) {
            return Err("engine unhealthy after prior fatal device/RDMA error".into());
        }
        match &self.mode {
            EngineMode::Batched(sched) => sched.submit(params, cancel, priority, hold, #[cfg(feature = "KIMI_VISION")] images),
            EngineMode::SingleStream(_) => {
                Err("batched API unavailable on single-stream libkimi_fast.so".into())
            }
        }
    }

    /// Batch steps the continuous-batching scheduler has completed successfully (0 in
    /// single-stream mode).
    pub fn batch_steps(&self) -> u64 {
        match &self.mode {
            EngineMode::Batched(sched) => sched.steps.load(Ordering::Acquire),
            EngineMode::SingleStream(_) => 0,
        }
    }

    /// Whether the engine is currently rejecting batch steps for lack of capacity (false in
    /// single-stream mode). Queued requests wait meanwhile.
    pub fn steps_deferred(&self) -> bool {
        match &self.mode {
            EngineMode::Batched(sched) => sched.deferred.load(Ordering::Acquire),
            EngineMode::SingleStream(_) => false,
        }
    }

    /// Wakes the continuous-batching worker promptly after a client cancels.
    pub fn notify_cancel(&self) {
        if let EngineMode::Batched(sched) = &self.mode {
            sched.notify();
        }
    }

    /// Returns true if the native engine handle is initialized and not poisoned.
    pub fn is_healthy(&self) -> bool {
        if !self.healthy.load(Ordering::Acquire) {
            return false;
        }
        match &self.mode {
            EngineMode::SingleStream(inner) => match inner.try_lock() {
                Ok(g) => !g.handle.is_null(),
                Err(TryLockError::WouldBlock) => true,
                Err(TryLockError::Poisoned(_)) => false,
            },
            EngineMode::Batched(_) => true,
        }
    }

    /// Blocks on follower lockstep command loop until rank 0 sends SHUTDOWN.
    pub fn run_follower(self) -> Result<(), String> {
        let inner = match &self.mode {
            EngineMode::SingleStream(m) => m,
            EngineMode::Batched(_) => {
                return Err("run_follower cannot be invoked on rank 0 batched scheduler".into());
            }
        };
        let guard = inner.lock().map_err(|_| "engine lock poisoned")?;
        // Safety: handle is valid; runs follower loop until shutdown.
        let rc = unsafe { (guard.lib.run_follower)(guard.handle) };
        if rc != 0 {
            return Err(format!("kimi_fast_run_follower exited with status {rc}"));
        }
        Ok(())
    }

    /// Prefills `prompt` in chunks (checking `is_cancelled` between chunks) and streams
    /// each verified step's accepted token slice into `on_step`.
    /// Used for legacy single-stream `libkimi_fast.so` builds (100% backward-compatible).
    pub fn generate_steps<F, C>(
        &self,
        prompt: &[u32],
        max_tokens: usize,
        stop_ids: &[u32],
        is_cancelled: C,
        on_spec_step: impl Fn(u64, u64),
        mut on_step: F,
    ) -> Result<(usize, bool, SpecStats), String>
    where
        F: FnMut(&[u32]) -> bool,
        C: Fn() -> bool,
    {
        self.generate_steps_with_logprobs(
            prompt,
            max_tokens,
            stop_ids,
            None,
            is_cancelled,
            on_spec_step,
            |toks, _lps| on_step(toks),
        )
    }

    /// Prefills `prompt` in chunks and streams each verified step's accepted tokens
    /// alongside optional exact top-K logprobs into `on_step`.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_steps_with_logprobs<F, C>(
        &self,
        prompt: &[u32],
        max_tokens: usize,
        stop_ids: &[u32],
        top_logprobs: Option<usize>,
        is_cancelled: C,
        on_spec_step: impl Fn(u64, u64),
        on_step: F,
    ) -> Result<(usize, bool, SpecStats), String>
    where
        F: FnMut(&[u32], &[TokenLogprob]) -> bool,
        C: Fn() -> bool,
    {
        self.generate_steps_with_logprobs_forced(
            prompt,
            max_tokens,
            stop_ids,
            top_logprobs,
            None,
            is_cancelled,
            on_spec_step,
            on_step,
        )
    }

    /// Diagnostic variant supporting optional teacher-forced token trajectories (`forced_tokens`):
    /// runs the exact target forward pass at every position, emits the engine's exact logprobs,
    /// and feeds `forced_tokens[t]` into step `t + 1` without stopping early.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_steps_with_logprobs_forced<F, C>(
        &self,
        prompt: &[u32],
        max_tokens: usize,
        stop_ids: &[u32],
        top_logprobs: Option<usize>,
        forced_tokens: Option<&[u32]>,
        is_cancelled: C,
        on_spec_step: impl Fn(u64, u64),
        on_step: F,
    ) -> Result<(usize, bool, SpecStats), String>
    where
        F: FnMut(&[u32], &[TokenLogprob]) -> bool,
        C: Fn() -> bool,
    {
        self.generate_chat(prompt, #[cfg(feature = "KIMI_VISION")] Vec::new(), #[cfg(feature = "KIMI_VISION")] || {},
                           max_tokens, stop_ids, top_logprobs, forced_tokens,
                           is_cancelled, on_spec_step, on_step)
    }

    pub(crate) fn generate_chat<F, C>(
        &self,
        prompt: &[u32],
        #[cfg(feature = "KIMI_VISION")]
        images: Vec<crate::vision::Image>,
        #[cfg(feature = "KIMI_VISION")] on_image_setup: impl FnOnce(),
        max_tokens: usize,
        stop_ids: &[u32],
        top_logprobs: Option<usize>,
        forced_tokens: Option<&[u32]>,
        is_cancelled: C,
        on_spec_step: impl Fn(u64, u64),
        mut on_step: F,
    ) -> Result<(usize, bool, SpecStats), String>
    where
        F: FnMut(&[u32], &[TokenLogprob]) -> bool,
        C: Fn() -> bool,
    {
        if prompt.is_empty() {
            return Err("empty prompt".into());
        }
        if !self.healthy.load(Ordering::Acquire) {
            return Err("engine unhealthy after prior fatal device/RDMA error".into());
        }
        if is_cancelled() {
            return Ok((0, true, SpecStats::default()));
        }
        let inner = match &self.mode {
            EngineMode::SingleStream(m) => m,
            EngineMode::Batched(_) => {
                return Err("use submit_batch when continuous batching is active".into());
            }
        };
        let mut eng = inner.lock().map_err(|_| "engine lock poisoned")?;
        if eng.handle.is_null() {
            self.healthy.store(false, Ordering::Release);
            return Err("engine handle is null".into());
        }
        eng.ensure_greedy_sampling(&self.healthy)?;
        let prefix_allowed = self.caps.supports_prefix_cache && top_logprobs.is_none() && forced_tokens.is_none();
        #[cfg(feature = "KIMI_VISION")]
        let prefix_allowed = prefix_allowed && images.is_empty();
        let prefix_vt = eng.lib.single_prefix.filter(|_| prefix_allowed);

        #[cfg(feature = "KIMI_VISION")]
        let _image_guard = {
            let _probe = images.first().map(|im| ImageCancelGuard::new(&eng, &is_cancelled, im));
            let guard = install_single_images(&eng, &self.healthy, prompt, images)?;
            on_image_setup();
            guard
        };
        let lp_vt = eng.single_logprobs(top_logprobs)?;
        let lp_guard = LogprobResetGuard {
            eng: &mut *eng,
            vt: lp_vt,
        };

        let mut next_tok: u32 = *prompt.last().unwrap_or(&0);
        let mut pos: u32 = 0;
        let prompt_len = u32::try_from(prompt.len()).map_err(|_| "prompt length exceeds u32")?;
        if let Some(vt) = prefix_vt {
            // Safety: prompt and the output variables outlive the call under the locked handle.
            let rc = unsafe {
                (vt.lookup)(lp_guard.eng.handle, prompt.as_ptr(), prompt_len, &mut pos, &mut next_tok)
            };
            if rc != 0 || pos > prompt_len {
                if rc <= -2 || pos > prompt_len {
                    self.healthy.store(false, Ordering::Release);
                }
                return Err(format!("native prefix lookup failed: rc={rc}, cached={pos}, prompt={prompt_len}"));
            }
            self.prefix_counters.record_acquire(u64::from(pos));
        }
        let cached_prompt_tokens = pos as usize;
        let chunks = prompt[cached_prompt_tokens..].chunks(self.max_batch_rows);
        let last_chunk_idx = chunks.len().saturating_sub(1);
        for (cidx, chunk) in chunks.enumerate() {
            if is_cancelled() {
                return Ok((0, true, SpecStats::default()));
            }
            if let (Some(vt), Some(req_k)) = (lp_vt, top_logprobs) {
                let k_val = if cidx == last_chunk_idx {
                    (req_k as u32).clamp(1, KIMI_MAX_TOP_LOGPROBS as u32)
                } else {
                    0
                };
                if lp_guard.eng.last_single_top_logprobs != k_val {
                    // Safety: handle owned by locked mutex.
                    let lprc = unsafe { (vt.set_top_logprobs)(lp_guard.eng.handle, k_val) };
                    if lprc != 0 {
                        return Err(format!("kimi_fast_set_top_logprobs failed: {lprc}"));
                    }
                    lp_guard.eng.last_single_top_logprobs = k_val;
                }
            }
            let mut out_tok: u32 = 0;
            let rc = lp_guard.eng.prefill(chunk, pos, prompt_len - pos, &mut out_tok);
            if rc != 0 {
                if rc <= -2 {
                    self.healthy.store(false, Ordering::Release);
                }
                return Err(format!("kimi_fast_prefill_chunk failed: {rc}"));
            }
            pos = pos.saturating_add(chunk.len() as u32);
            next_tok = out_tok;
        }
        if let Some(vt) = prefix_vt.filter(|_| cached_prompt_tokens < prompt.len()) {
            // Safety: the prompt belongs to this request and the handle is locked.
            let rc = unsafe { (vt.save)(lp_guard.eng.handle, prompt.as_ptr(), prompt_len, next_tok) };
            if rc != 0 {
                if rc <= -2 {
                    self.healthy.store(false, Ordering::Release);
                }
                return Err(format!("native prefix checkpoint failed: {rc}"));
            }
        }

        let forced = forced_tokens.filter(|ft| !ft.is_empty());
        let max_tokens = match forced {
            Some(ft) => ft.len().min(max_tokens.max(1)),
            None => max_tokens.max(1),
        };
        let mut generated: usize = 0;
        let mut stats = SpecStats { cached_prompt_tokens, ..SpecStats::default() };

        let mut prefill_lps: Vec<TokenLogprob> = Vec::new();
        if let (Some(vt), Some(req_k)) = (lp_vt, top_logprobs) {
            let mut raw = [KimiTokenLogprob::default(); 1];
            let mut cnt: u32 = 0;
            // Safety: handle owned by locked mutex.
            let lprc = unsafe { (vt.get_step_logprobs)(lp_guard.eng.handle, raw.as_mut_ptr(), 1, &mut cnt) };
            if lprc != 0 || cnt < 1 {
                return Err(format!(
                    "kimi_fast_get_step_logprobs failed after prefill: rc={lprc}, count={cnt}"
                ));
            }
            if forced.is_none() {
                check_logprob_token(&raw[0], next_tok)?;
            }
            prefill_lps.push(raw[0].into_token_logprob(req_k));
        }

        if let Some(ft) = forced {
            if is_cancelled() {
                return Ok((0, true, stats));
            }
            next_tok = ft[0];
            generated += 1;
            if !on_step(&[next_tok], &prefill_lps) {
                return Ok((generated, true, stats));
            }
        } else {
            if stop_ids.contains(&next_tok) || is_cancelled() {
                return Ok((0, true, stats));
            }
            generated += 1;
            if !on_step(&[next_tok], &prefill_lps) {
                return Ok((generated, true, stats));
            }
        }

        let dspark_branches = self.tree_budget.unwrap_or(1).clamp(1, 3);
        let mut raw_lps: Vec<KimiTokenLogprob> = Vec::new();

        while generated < max_tokens {
            if is_cancelled() {
                return Ok((generated, true, stats));
            }
            lp_guard.eng.step_seq = lp_guard.eng.step_seq.wrapping_add(1);
            let active_rows: usize = 1;
            let flags =
                1u32 | if active_rows > 1 && self.tree_budget.is_some() {
                    1 << 1
                } else {
                    0
                } | if active_rows > 1 && self.use_dspark {
                    1 << 2
                } else {
                    0
                };
            let mut state = KimiStepState {
                active_rows: active_rows as u32,
                seq_id: 0,
                kv_len: pos,
                step_seq: lp_guard.eng.step_seq,
                dspark_branches,
                flags,
                ..Default::default()
            };
            state.tokens[0] = next_tok;
            state.positions[0] = pos;
            state.tree_parent[0] = -1;
            state.ancestor_mask[0] = 1;

            let mut accepted = [0u32; KIMI_MAX_DECODE_M];
            let mut n_acc: u32 = 0;
            // Safety: valid handle and stack-allocated output buffers.
            let rc = unsafe {
                (lp_guard.eng.lib.step_verify)(
                    lp_guard.eng.handle,
                    &state,
                    accepted.as_mut_ptr(),
                    &mut n_acc,
                )
            };
            if rc != 0 {
                if rc <= -2 {
                    self.healthy.store(false, Ordering::Release);
                }
                return Err(format!("kimi_fast_step_verify failed: {rc}"));
            }
            let count = n_acc as usize;
            if !(1..=KIMI_MAX_DECODE_M).contains(&count) {
                let e = format!("kimi_fast_step_verify reported {count} accepted tokens");
                eprintln!("kimi-serve: {e}");
                return Err(e);
            }
            if let Some(vt) = lp_vt {
                if raw_lps.len() < KIMI_MAX_DECODE_M {
                    raw_lps.resize(KIMI_MAX_DECODE_M, KimiTokenLogprob::default());
                }
                let mut lp_cnt: u32 = 0;
                // Safety: handle owned by locked mutex.
                let lprc = unsafe {
                    (vt.get_step_logprobs)(
                        lp_guard.eng.handle,
                        raw_lps.as_mut_ptr(),
                        KIMI_MAX_DECODE_M as u32,
                        &mut lp_cnt,
                    )
                };
                if lprc != 0 || (lp_cnt as usize) < count {
                    return Err(format!(
                        "kimi_fast_get_step_logprobs failed: rc={lprc}, count={lp_cnt}/{count}"
                    ));
                }
            }

            let mut path = [0u32; KIMI_MAX_DECODE_M];
            for (i, slot) in path.iter_mut().take(count).enumerate() {
                *slot = i as u32;
            }
            let rc = lp_guard.eng.commit(&path[..count], &self.graph_counters);
            if rc != 0 {
                if rc <= -2 {
                    self.healthy.store(false, Ordering::Release);
                }
                return Err(format!("kimi_fast_commit failed: {rc}"));
            }

            // Every verify is a decode step. This ABI does not report how many tokens the engine
            // drafted, so with drafting on the draft size is estimated from the configured budget.
            let (drafted_this, accepted_draft) = if active_rows > 1 || self.use_dspark {
                let eff_rows = if active_rows > 1 {
                    active_rows
                } else {
                    self.tree_budget
                        .map(|b| b as usize)
                        .unwrap_or(self.spec_len)
                        .max(count)
                        .clamp(2, KIMI_MAX_DECODE_M)
                };
                let accepted = count.saturating_sub(1).min(eff_rows - 1);
                ((eff_rows - 1) as u64, accepted as u64)
            } else {
                (0, 0)
            };
            stats.record(drafted_this, accepted_draft);
            on_spec_step(drafted_this, accepted_draft);

            let mut batch = [0u32; KIMI_MAX_DECODE_M];
            let mut lp_batch: Vec<TokenLogprob> = if top_logprobs.is_some() {
                Vec::with_capacity(count)
            } else {
                Vec::new()
            };
            let mut batch_len = 0usize;
            let mut hit_stop = false;
            let mut hit_len = false;
            if let Some(ft) = forced {
                pos = pos.saturating_add(1);
                let forced_tok = ft[generated];
                next_tok = forced_tok;
                batch[0] = forced_tok;
                if let Some(req_k) = top_logprobs {
                    lp_batch.push(raw_lps[0].into_token_logprob(req_k));
                }
                batch_len = 1;
                generated += 1;
                if generated >= max_tokens {
                    hit_len = true;
                }
            } else {
                for (tok_idx, &tok) in accepted.iter().take(count).enumerate() {
                    pos = pos.saturating_add(1);
                    next_tok = tok;
                    if stop_ids.contains(&tok) {
                        hit_stop = true;
                        break;
                    }
                    batch[batch_len] = tok;
                    if let Some(req_k) = top_logprobs {
                        check_logprob_token(&raw_lps[tok_idx], tok)?;
                        lp_batch.push(raw_lps[tok_idx].into_token_logprob(req_k));
                    }
                    batch_len += 1;
                    generated += 1;
                    if generated >= max_tokens {
                        hit_len = true;
                        break;
                    }
                }
            }
            if batch_len > 0 && !on_step(&batch[..batch_len], &lp_batch) {
                return Ok((generated, true, stats));
            }
            if hit_stop {
                return Ok((generated, true, stats));
            }
            if hit_len {
                return Ok((generated, false, stats));
            }
        }

        Ok((generated, false, stats))
    }

    /// Convenience wrapper invoking `on_token` once per generated token.
    pub fn generate_tokens<F>(
        &self,
        prompt: &[u32],
        max_tokens: usize,
        stop_ids: &[u32],
        on_spec_step: impl Fn(u64, u64),
        mut on_token: F,
    ) -> Result<(usize, bool, SpecStats), String>
    where
        F: FnMut(u32) -> bool,
    {
        self.generate_steps(
            prompt,
            max_tokens,
            stop_ids,
            || false,
            on_spec_step,
            |step_tokens| {
                for &tok in step_tokens {
                    if !on_token(tok) {
                        return false;
                    }
                }
                true
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};

    #[test]
    fn wide_step_tokens_preserve_order_and_length() {
        let mut result = KimiBatchSeqResult::default();
        for (i, token) in result.tokens.iter_mut().enumerate() {
            *token = i as u32;
        }
        let tail: BatchTail = std::array::from_fn(|i| (i + KIMI_BATCH_MAX_STEP_TOKENS) as u32);
        for count in [0, 1, 16, 17, 24, 32, 48, 64] {
            result.num_tokens = count;
            assert!(result.step_tokens(&tail).eq(0..count));
        }
        assert!(result.step_tokens(&[]).eq(0..16));
    }

    #[test]
    fn abi_layout_matches_c_header() {
        assert_eq!(align_of::<KimiFastConfig>(), 8);
        assert_eq!(size_of::<KimiFastConfig>(), 56);
        assert_eq!(offset_of!(KimiFastConfig, rank), 0);
        assert_eq!(offset_of!(KimiFastConfig, world_size), 4);
        assert_eq!(offset_of!(KimiFastConfig, max_context), 8);
        assert_eq!(offset_of!(KimiFastConfig, max_batch_rows), 12);
        assert_eq!(offset_of!(KimiFastConfig, enable_ec_mxfp8), 16);
        assert_eq!(offset_of!(KimiFastConfig, enable_dspark), 20);
        assert_eq!(offset_of!(KimiFastConfig, enable_l2_prefetch), 24);
        assert_eq!(offset_of!(KimiFastConfig, pack_path), 32);
        assert_eq!(offset_of!(KimiFastConfig, rdma_devs), 40);
        assert_eq!(offset_of!(KimiFastConfig, peers), 48);

        assert_eq!(align_of::<KimiFastInitOptions>(), 4);
        assert_eq!(size_of::<KimiFastInitOptions>(), 12);
        assert_eq!(size_of::<GlpOptions>(), 32);
        assert_eq!(offset_of!(GlpOptions, alpha), 8);
        assert_eq!(offset_of!(GlpOptions, path), 16);
        assert_eq!(offset_of!(GlpOptions, base_ack), 24);
        assert_eq!(offset_of!(KimiFastInitOptions, struct_size), 0);
        assert_eq!(offset_of!(KimiFastInitOptions, enable_turbo), 4);

        assert_eq!(align_of::<KimiStepState>(), 64);
        assert_eq!(size_of::<KimiStepState>(), 384);
        assert_eq!(offset_of!(KimiStepState, active_rows), 0);
        assert_eq!(offset_of!(KimiStepState, seq_id), 4);
        assert_eq!(offset_of!(KimiStepState, kv_len), 8);
        assert_eq!(offset_of!(KimiStepState, step_seq), 12);
        assert_eq!(offset_of!(KimiStepState, tokens), 16);
        assert_eq!(offset_of!(KimiStepState, positions), 80);
        assert_eq!(offset_of!(KimiStepState, tree_parent), 144);
        assert_eq!(offset_of!(KimiStepState, ancestor_mask), 208);
        assert_eq!(offset_of!(KimiStepState, accepted_path), 272);
        assert_eq!(offset_of!(KimiStepState, accepted_count), 336);
        assert_eq!(offset_of!(KimiStepState, bonus_token), 340);
        assert_eq!(offset_of!(KimiStepState, dspark_branches), 344);
        assert_eq!(offset_of!(KimiStepState, flags), 348);
        assert_eq!(offset_of!(KimiStepState, kv_block_table_ptr), 352);
        assert_eq!(offset_of!(KimiStepState, rdma_ctl_ptr), 360);

        assert_eq!(align_of::<KimiFastCaps>(), 64);
        assert_eq!(size_of::<KimiFastCaps>(), 64);
        assert_eq!(offset_of!(KimiFastCaps, abi_version), 0);
        assert_eq!(offset_of!(KimiFastCaps, max_context_tokens), 4);
        assert_eq!(offset_of!(KimiFastCaps, max_concurrency), 8);
        assert_eq!(offset_of!(KimiFastCaps, supports_t_gt_0), 12);
        assert_eq!(offset_of!(KimiFastCaps, supports_batching), 16);
        assert_eq!(offset_of!(KimiFastCaps, supports_prefix_cache), 20);
        assert_eq!(offset_of!(KimiFastCaps, kv_precision), 24);
        assert_eq!(offset_of!(KimiFastCaps, supports_logprobs), 28);
        assert_eq!(offset_of!(KimiFastCaps, kv_pool_tokens), 32);
        assert_eq!(offset_of!(KimiFastCaps, reserved), 40);

        assert_eq!(align_of::<KimiBatchSeqResult>(), 64);
        assert_eq!(size_of::<KimiBatchSeqResult>(), 128);
        assert_eq!(offset_of!(KimiBatchSeqResult, seq_id), 0);
        assert_eq!(offset_of!(KimiBatchSeqResult, num_tokens), 4);
        assert_eq!(offset_of!(KimiBatchSeqResult, tokens), 8);
        assert_eq!(offset_of!(KimiBatchSeqResult, drafted_tokens), 72);
        assert_eq!(offset_of!(KimiBatchSeqResult, accepted_draft_tokens), 76);
        assert_eq!(offset_of!(KimiBatchSeqResult, kv_pos), 80);
        assert_eq!(offset_of!(KimiBatchSeqResult, flags), 84);
        assert_eq!(offset_of!(KimiBatchSeqResult, status), 88);
        assert_eq!(offset_of!(KimiBatchSeqResult, reserved0), 92);
        assert_eq!(offset_of!(KimiBatchSeqResult, graph_stats), 96);

        assert_eq!(align_of::<KimiTokenLogprob>(), 4);
        assert_eq!(size_of::<KimiTokenLogprob>(), 176);
        assert_eq!(offset_of!(KimiTokenLogprob, token_id), 0);
        assert_eq!(offset_of!(KimiTokenLogprob, logprob), 4);
        assert_eq!(offset_of!(KimiTokenLogprob, top_k), 8);
        assert_eq!(offset_of!(KimiTokenLogprob, reserved), 12);
        assert_eq!(offset_of!(KimiTokenLogprob, top_token_ids), 16);
        assert_eq!(offset_of!(KimiTokenLogprob, top_logprobs), 96);
    }

    #[test]
    fn explicit_lib_path_is_authoritative_and_does_not_fallback() {
        let missing = Path::new("/nonexistent/kimi_explicit_missing_lib.so");
        let err = match KimiFastLib::load(Some(missing)) {
            Ok(_) => panic!("explicit missing --lib must not fall back to another library"),
            Err(e) => e,
        };
        assert!(
            err.contains("kimi_explicit_missing_lib.so"),
            "error should reference explicit --lib path: {err}"
        );
    }

    #[test]
    fn priority_admission_is_bounded_while_regular_requests_wait() {
        let (p, r) = (true, false);
        // Below the cap the queue head (a priority probe) is admitted first.
        assert_eq!(pick_admission([p, p, r], 0), Some(0));
        assert_eq!(pick_admission([p, p, r], 1), Some(0));
        // After the cap, the oldest waiting regular request jumps ahead of further probes.
        assert_eq!(pick_admission([p, p, r, r], MAX_CONSECUTIVE_PRIORITY_ADMISSIONS), Some(2));
        // With no regular request waiting, probes keep going.
        assert_eq!(pick_admission([p, p], MAX_CONSECUTIVE_PRIORITY_ADMISSIONS + 5), Some(0));
        // A regular head is always admitted in order.
        assert_eq!(pick_admission([r, p], MAX_CONSECUTIVE_PRIORITY_ADMISSIONS), Some(0));
        assert_eq!(pick_admission(std::iter::empty(), 0), None);

        // Simulate a 1-slot engine with a probe backlog that is refilled after every probe
        // admission: the queued regular request is admitted within the bound.
        let mut queue: Vec<bool> = vec![p, p, p, p, r];
        let mut consecutive = 0usize;
        let mut admitted = Vec::new();
        while let Some(idx) = pick_admission(queue.iter().copied(), consecutive) {
            let prio = queue.remove(idx);
            consecutive = if prio { consecutive + 1 } else { 0 };
            admitted.push(prio);
            if prio && admitted.len() < 20 {
                let pos = queue.iter().take_while(|q| **q).count();
                queue.insert(pos, p);
            }
            if !prio {
                break;
            }
        }
        assert_eq!(admitted, [p, p, r]);
    }

    mod mock_init {
        use super::*;
        use std::cell::Cell;

        thread_local! {
            static LEGACY_CALLS: Cell<u32> = const { Cell::new(0) };
            static V2_CALLS: Cell<u32> = const { Cell::new(0) };
            static V2_LOOKUPS: Cell<u32> = const { Cell::new(0) };
            static V2_OPTS: Cell<(u32, u32, u32)> = const { Cell::new((0, 0, 0)) };
            static FREES: Cell<u32> = const { Cell::new(0) };
        }

        fn fake_handle() -> *mut KimiFastHandle {
            std::ptr::NonNull::<KimiFastHandle>::dangling().as_ptr()
        }

        unsafe extern "C" fn legacy_init(
            _cfg: *const KimiFastConfig,
            out: *mut *mut KimiFastHandle,
        ) -> c_int {
            LEGACY_CALLS.with(|c| c.set(c.get() + 1));
            // Safety: `out` points at the caller's handle slot.
            unsafe { *out = fake_handle() };
            0
        }

        unsafe extern "C" fn init_v2(
            _cfg: *const KimiFastConfig,
            opts: *const KimiFastInitOptions,
            out: *mut *mut KimiFastHandle,
        ) -> c_int {
            V2_CALLS.with(|c| c.set(c.get() + 1));
            // Safety: the frontend passes a valid options struct and handle slot.
            let o = unsafe { *opts };
            V2_OPTS.with(|c| c.set((o.struct_size, o.enable_turbo, o.kv_admission_cap)));
            unsafe { *out = fake_handle() };
            0
        }

        unsafe extern "C" fn verify(
            _: *mut KimiFastHandle,
            _: *const KimiStepState,
            _: *mut u32,
            _: *mut u32,
        ) -> c_int {
            -1
        }
        unsafe extern "C" fn prefill(
            _: *mut KimiFastHandle,
            _: u32,
            _: *const u32,
            _: u32,
            _: u32,
            _: *mut u32,
        ) -> c_int {
            -1
        }
        unsafe extern "C" fn commit(
            _: *mut KimiFastHandle,
            _: u32,
            _: *const u32,
            _: u32,
        ) -> c_int {
            -1
        }
        unsafe extern "C" fn follower(_: *mut KimiFastHandle) -> c_int {
            -1
        }
        unsafe extern "C" fn free(_: *mut KimiFastHandle) {
            FREES.with(|c| c.set(c.get() + 1));
        }

        fn resolve_present(_: *mut c_void) -> Option<FnInitV2> {
            V2_LOOKUPS.with(|c| c.set(c.get() + 1));
            Some(init_v2)
        }
        fn resolve_absent(_: *mut c_void) -> Option<FnInitV2> {
            V2_LOOKUPS.with(|c| c.set(c.get() + 1));
            None
        }

        fn mock_lib(resolve_init_v2: InitV2Resolver) -> KimiFastLib {
            KimiFastLib {
                #[cfg(feature = "KIMI_VISION")]
                upload_images: None,
                #[cfg(feature = "KIMI_VISION")]
                set_image_upload: None,
                #[cfg(feature = "KIMI_VISION")]
                set_image_cancel: None,
                #[cfg(feature = "KIMI_VISION")]
                single_images: None,
                _dl: DlHandle(std::ptr::null_mut()),
                init: legacy_init,
                resolve_init_v2,
                step_verify: verify,
                prefill_chunk: prefill,
                prefill_remaining: None,
                commit,
                run_follower: follower,
                free,
                single_logprobs: None,
                single_prefix: None,
                set_sampling: None,
                query_caps: None,
                dynk_histogram: None,
                wide_copy_histogram: None,
                batch: None,
            }
        }

        fn counters() -> (u32, u32, u32, u32) {
            (
                LEGACY_CALLS.with(Cell::get),
                V2_CALLS.with(Cell::get),
                V2_LOOKUPS.with(Cell::get),
                FREES.with(Cell::get),
            )
        }

        fn reset() {
            for c in [&LEGACY_CALLS, &V2_CALLS, &V2_LOOKUPS, &FREES] {
                c.with(|v| v.set(0));
            }
            V2_OPTS.with(|c| c.set((0, 0, 0)));
        }

        fn open(lib: KimiFastLib, turbo: bool, cap: bool) -> Result<FastEngine, String> {
            let pack = Path::new("/nonexistent/model");
            let params = InitParams {
                rank: 1,
                world_size: 6,
                max_context: 4096,
                max_batch_rows: 1536,
                enable_ec_mxfp8: false,
                enable_dspark: false,
                enable_l2_prefetch: true,
                pack_path: pack,
                rdma_devs: "",
                peers: "",
                spec_len: 4,
                tree_budget: None,
            };
            FastEngine::open_with_options(lib, &params, turbo, cap)
        }

        #[test]
        fn glp_never_falls_back_to_unsteered_init() {
            reset();
            let lib = mock_lib(resolve_present);
            let glp = crate::cli::Glp { file: "unused".into(), base: "x/y".into(), alpha: None };
            // Safety: the config contains only integers and raw pointers. No call may reach C.
            let cfg: KimiFastConfig = unsafe { std::mem::zeroed() };
            let err = lib.init_handle(&cfg, false, false, None, Some(&glp)).unwrap_err();
            assert!(err.contains("kimi_fast_init_v3"));
            let err = lib.init_handle(&cfg, true, true, None, Some(&glp)).unwrap_err();
            assert!(err.contains("kimi_fast_init_glp_turbo"));
            assert_eq!(counters(), (0, 0, 0, 0));
        }

        #[test]
        fn turbo_fails_cleanly_without_init_v2_symbol() {
            reset();
            let err = open(mock_lib(resolve_absent), true, false)
                .err()
                .expect("--turbo against a library without kimi_fast_init_v2 must fail");
            assert!(err.contains("kimi_fast_init_v2"), "{err}");
            assert!(err.contains("--turbo"), "{err}");
            // Neither init entry point ran, so no engine handle exists and none is freed.
            assert_eq!(counters(), (0, 0, 1, 0));
        }

        #[test]
        fn turbo_uses_init_v2_when_present() {
            reset();
            let engine = open(mock_lib(resolve_present), true, false).expect("--turbo with init_v2");
            assert_eq!(counters(), (0, 1, 1, 0));
            assert_eq!(V2_OPTS.with(Cell::get), (8, 1, 0));
            assert!(!engine.supports_batching());
            drop(engine);
            assert_eq!(FREES.with(Cell::get), 1);
        }

        #[test]
        fn admission_cap_uses_extended_init_options() {
            reset();
            let _engine = open(mock_lib(resolve_present), false, true).unwrap();
            assert_eq!(V2_OPTS.with(Cell::get), (12, 0, 1));
        }

        unsafe extern "C" fn batch_caps(_: *mut KimiFastHandle, out: *mut KimiFastCaps) -> i32 {
            let caps = KimiFastCaps {
                abi_version: KIMI_BATCH_ABI_VERSION,
                max_concurrency: 8,
                supports_t_gt_0: 1,
                supports_batching: 1,
                supports_prefix_cache: 1,
                supports_logprobs: 1,
                ..KimiFastCaps::default()
            };
            // Safety: the frontend passes a valid caps slot.
            unsafe { *out = caps };
            0
        }
        unsafe extern "C" fn seq_acquire(
            _: *mut KimiFastHandle,
            _: *const u32,
            _: u32,
            _: u64,
            _: f32,
            _: f32,
            _: u32,
            _: *mut u32,
            _: *mut u32,
        ) -> i32 {
            -1
        }
        unsafe extern "C" fn batch_step(
            _: *mut KimiFastHandle,
            _: *const u32,
            _: u32,
            _: *mut KimiBatchSeqResult,
        ) -> i32 {
            -1
        }
        unsafe extern "C" fn seq_release(_: *mut KimiFastHandle, _: u32) -> i32 {
            0
        }

        fn batch_capable_lib() -> KimiFastLib {
            KimiFastLib {
                query_caps: Some(batch_caps),
                batch: Some(BatchVtable {
                    #[cfg(feature = "KIMI_VISION")]
                    acquire_images: None,
                    #[cfg(feature = "KIMI_VISION")]
                    acquire_images_hashed: None,
                    seq_acquire,
                    batch_step,
                    batch_step_wide_stops: None,
                    batch_step_wide: None,
                    seq_release,
                    seq_set_logprobs: None,
                    seq_step_logprobs: None,
                }),
                ..mock_lib(resolve_absent)
            }
        }

        #[test]
        fn kv_cap_refusal_admits_the_next_request_with_a_live_peer() {
            unsafe extern "C" fn acquire(
                _: *mut KimiFastHandle, _: *const u32, _: u32, _: u64, _: f32, _: f32,
                max_tokens: u32, id: *mut u32, _: *mut u32,
            ) -> i32 {
                if max_tokens > 1 {
                    return KIMI_BATCH_ERR_KV_CAP;
                }
                // Safety: the worker supplies the output slot.
                unsafe { *id = 4 };
                0
            }
            let lib = batch_capable_lib();
            let mut vt = lib.batch.unwrap();
            vt.seq_acquire = acquire;
            let guard = HandleGuard {
                native: Arc::new(NativeHandle { lib, handle: fake_handle() }), step_seq: 0, last_single_top_logprobs: 0,
                greedy_sampling_set: false,
            };
            let (peer, _peer_rx) = tokio_mpsc::channel(2);
            let mut active = vec![active_seq(peer, None)];
            let request = |max_tokens| {
                let (tx, rx) = tokio_mpsc::channel(2);
                (PendingBatchReq {
                    #[cfg(feature = "KIMI_VISION")]
                    images: Vec::new(),
                    params: BatchGenParams {
                        prompt: vec![1], max_tokens, stop_ids: vec![], seed: 0, temperature: 0.0,
                        top_p: 1.0, top_logprobs: None,
                    },
                    cancel: Arc::new(AtomicBool::new(false)), tx, priority: false, hold: None,
                    gate: None, prefix_wait: None, bypassed: 0,
                }, rx)
            };
            let (large, mut refused) = request(512);
            let (small, mut accepted) = request(1);
            let mut pending = VecDeque::from([large, small]);
            let healthy = AtomicBool::new(true);
            admit_pending(&guard, vt, 2, &mut active, &mut pending, &mut Vec::new(), &healthy,
                          &PrefixCacheCounters::default(), &|_, _| panic!("unexpected release"), &mut 0, 0);
            assert!(matches!(refused.try_recv(), Ok(BatchEvent::Error(e)) if e == KV_CAP_REJECTED));
            assert!(matches!(accepted.try_recv(), Ok(BatchEvent::Admitted { .. })));
            assert_eq!((active[0].seq_id, active[1].seq_id), (3, 4));
            assert!(pending.is_empty() && healthy.load(Ordering::Acquire));
        }

        // KIMI_PARTIAL_TIP_CACHE: the third turn of a long agentic session hit 286 full pages plus a 138-token tip.
        #[test]
        fn unaligned_partial_tip_hit_is_admitted_and_a_hit_past_the_prompt_is_not() {
            unsafe extern "C" fn acquire(
                _: *mut KimiFastHandle, _: *const u32, n_prompt: u32, _: u64, _: f32, _: f32,
                _: u32, id: *mut u32, hit: *mut u32,
            ) -> i32 {
                // Safety: the worker supplies both output slots.
                unsafe {
                    *id = n_prompt % 7;
                    *hit = if n_prompt == 73955 { 73354 } else { n_prompt + 1 };
                }
                0
            }
            let lib = batch_capable_lib();
            let vt = BatchVtable { seq_acquire: acquire, ..lib.batch.unwrap() };
            let guard = HandleGuard {
                native: Arc::new(NativeHandle { lib, handle: fake_handle() }), step_seq: 0, last_single_top_logprobs: 0,
                greedy_sampling_set: false,
            };
            let request = |prompt_len: usize| {
                let (tx, rx) = tokio_mpsc::channel(2);
                (PendingBatchReq {
                    #[cfg(feature = "KIMI_VISION")]
                    images: Vec::new(),
                    params: BatchGenParams {
                        prompt: vec![1; prompt_len], max_tokens: 1, stop_ids: vec![], seed: 0,
                        temperature: 0.0, top_p: 1.0, top_logprobs: None,
                    },
                    cancel: Arc::new(AtomicBool::new(false)), tx, priority: false, hold: None,
                    gate: None, prefix_wait: None, bypassed: 0,
                }, rx)
            };
            let (turn, mut turn_rx) = request(73955);
            let (bad, mut bad_rx) = request(300);
            let mut pending = VecDeque::from([turn, bad]);
            let mut active = Vec::new();
            let healthy = AtomicBool::new(true);
            let counters = PrefixCacheCounters::default();
            let released = std::cell::RefCell::new(Vec::new());
            admit_pending(&guard, vt, 4, &mut active, &mut pending, &mut Vec::new(), &healthy, &counters,
                          &|sid, _| released.borrow_mut().push(sid), &mut 0, 0);
            assert!(matches!(turn_rx.try_recv(), Ok(BatchEvent::Admitted { prefix_hit_tokens: 73354, .. })));
            assert_eq!(active.len(), 1);
            assert_eq!((active[0].prefill_pos, active[0].prefix_hit_tokens), (73354, 73354));
            assert_eq!(counters.tokens_total.load(Ordering::Relaxed), 73354);
            assert!(matches!(bad_rx.try_recv(), Ok(BatchEvent::Error(e)) if e.contains("prefix_hit_tokens=301")));
            assert_eq!(*released.borrow(), vec![300 % 7]);
            assert!(pending.is_empty() && healthy.load(Ordering::Acquire));
        }

        fn finished_seq(tx: tokio_mpsc::Sender<BatchEvent>) -> (ActiveBatchSeq, bool) {
            let mut seq = ActiveBatchSeq {
                prefill_pos: 0,
                seq_id: 0,
                max_tokens: 8,
                stop_ids: Vec::new(),
                top_logprobs: None,
                generated: 0,
                prefix_hit_tokens: 0,
                stats: SpecStats::default(),
                cancel: Arc::new(AtomicBool::new(false)),
                tx,
                emitted_any: false,
                undelivered_done: None,
                _hold: None,
            };
            let mut res = KimiBatchSeqResult {
                num_tokens: 1,
                flags: KIMI_BATCH_RES_FINISHED,
                ..KimiBatchSeqResult::default()
            };
            res.tokens[0] = 5;
            let vt = batch_capable_lib().batch.unwrap();
            let finished =
                route_step_result(&mut seq, &res, &vt, fake_handle(), &mut Vec::new(), &[]);
            (seq, finished)
        }

        #[test]
        fn done_event_is_retried_when_the_channel_is_full() {
            let (tx, mut rx) = tokio_mpsc::channel(2);
            tx.try_send(BatchEvent::Admitted {
                prefix_hit_tokens: 0,
                active: 1,
            })
            .unwrap();
            // The final Tokens event takes the last free slot, so Done does not fit.
            let (seq, finished) = finished_seq(tx);
            assert!(finished);
            let mut pending: Vec<PendingDone> = PendingDone::from_finished(seq).into_iter().collect();
            assert_eq!(pending.len(), 1);
            retry_pending_done(&mut pending);
            assert_eq!(pending.len(), 1, "still no room: keep the event");
            assert!(matches!(rx.try_recv(), Ok(BatchEvent::Admitted { .. })));
            assert!(matches!(rx.try_recv(), Ok(BatchEvent::Tokens { .. })));
            retry_pending_done(&mut pending);
            assert!(pending.is_empty());
            assert!(matches!(
                rx.try_recv(),
                Ok(BatchEvent::Done { generated: 1, .. })
            ));

            // With room in the channel Done is sent at once and nothing is kept.
            let (tx, mut rx) = tokio_mpsc::channel(4);
            let (seq, _) = finished_seq(tx);
            assert!(PendingDone::from_finished(seq).is_none());
            assert!(matches!(rx.try_recv(), Ok(BatchEvent::Tokens { .. })));
            assert!(matches!(rx.try_recv(), Ok(BatchEvent::Done { .. })));

            // A handler that went away (or cancelled) drops the pending event.
            for cancel in [false, true] {
                let (tx, rx) = tokio_mpsc::channel(1);
                let (seq, _) = finished_seq(tx);
                let flag = seq.cancel.clone();
                let mut pending: Vec<PendingDone> =
                    PendingDone::from_finished(seq).into_iter().collect();
                assert_eq!(pending.len(), 1);
                if cancel {
                    flag.store(true, Ordering::Release);
                } else {
                    drop(rx);
                }
                retry_pending_done(&mut pending);
                assert!(pending.is_empty());
            }
        }

        #[test]
        fn inbox_drops_abandoned_requests_when_a_new_one_is_queued() {
            let mut inbox = SchedInbox {
                queue: VecDeque::new(),
                shutdown: false,
            };
            let mut waiting = Vec::new();
            for _ in 0..5 {
                let (tx, rx) = tokio_mpsc::channel(1);
                let cancel = Arc::new(AtomicBool::new(false));
                inbox.push(PendingBatchReq {
                    #[cfg(feature = "KIMI_VISION")]
                    images: Vec::new(),
                    params: BatchGenParams {
                        prompt: vec![1; 1024],
                        max_tokens: 1,
                        stop_ids: Vec::new(),
                        seed: 0,
                        temperature: 0.0,
                        top_p: 1.0,
                        top_logprobs: None,
                    },
                    cancel: cancel.clone(),
                    tx,
                    priority: false,
                    hold: None,
                    gate: None,
                    prefix_wait: None,
                    bypassed: 0,
                });
                waiting.push(Some((rx, cancel)));
                if inbox.queue.len() == 4 {
                    // Request 0 lost its handler and request 2 was cancelled before request 4.
                    waiting[0] = None;
                    waiting[2].as_ref().unwrap().1.store(true, Ordering::Release);
                }
            }
            assert_eq!(inbox.queue.len(), 3);
            assert!(inbox.queue.iter().all(|r| !r.tx.is_closed()));
            assert!(inbox.queue.iter().all(|r| !r.cancel.load(Ordering::Acquire)));
        }

        #[test]
        fn caps_describe_the_selected_serving_mode() {
            let params = |rank| InitParams {
                rank,
                world_size: 1,
                max_context: 4096,
                max_batch_rows: 1536,
                enable_ec_mxfp8: false,
                enable_dspark: false,
                enable_l2_prefetch: true,
                pack_path: Path::new("/nonexistent/model"),
                rdma_devs: "",
                peers: "",
                spec_len: 4,
                tree_budget: None,
            };
            let batched = FastEngine::open_mode(batch_capable_lib(), &params(0), false, false, false, None, None)
                .expect("batched open");
            assert!(batched.supports_batching());
            assert_eq!(batched.caps.max_concurrency, 8);
            assert!(batched.caps.supports_t_gt_0 && batched.caps.supports_prefix_cache);
            drop(batched);

            // A forced single-stream engine (and a follower rank) serve greedily, one at a time.
            for (rank, force_single) in [(0, true), (1, false)] {
                let engine =
                    FastEngine::open_mode(batch_capable_lib(), &params(rank), false, false, force_single, None, None)
                        .expect("single-stream open");
                assert!(!engine.supports_batching());
                assert_eq!(engine.caps.max_concurrency, 1);
                assert!(!engine.caps.supports_t_gt_0);
                assert!(!engine.caps.supports_batching);
                assert!(!engine.caps.supports_prefix_cache);
                assert!(!engine.caps.supports_logprobs);
                assert_eq!(engine.caps.max_context_tokens, 4096);
            }

            // The single-stream path has its own KV cache: at most 262,144 tokens, and 4,096 on
            // a multi-rank engine, whatever the batched path reports.
            for (world_size, want) in [(1, 262_144), (6, 4_096)] {
                let p = InitParams {
                    world_size,
                    max_context: 1_048_576,
                    ..params(0)
                };
                let engine = FastEngine::open_mode(batch_capable_lib(), &p, false, false, true, None, None).unwrap();
                assert_eq!(engine.caps.max_context_tokens, want, "world_size={world_size}");
                let batched = FastEngine::open_mode(batch_capable_lib(), &p, false, false, false, None, None).unwrap();
                assert_eq!(batched.caps.max_context_tokens, 1_048_576);
            }

            unsafe extern "C" fn native_single(
                _: *mut KimiFastHandle,
                caps: *mut KimiFastCaps,
            ) -> i32 {
                unsafe {
                    *caps = KimiFastCaps {
                        abi_version: KIMI_BATCH_ABI_VERSION,
                        max_context_tokens: 524_288,
                        max_concurrency: 1,
                        kv_pool_tokens: 524_288,
                        reserved: [CAP_SINGLE_NATIVE_CONTEXT, 0, 0],
                        ..KimiFastCaps::default()
                    };
                }
                0
            }
            let lib = KimiFastLib {
                query_caps: Some(native_single),
                ..mock_lib(resolve_absent)
            };
            let p = InitParams { world_size: 5, max_context: 524_288, ..params(0) };
            let engine = FastEngine::open_mode(lib, &p, false, false, false, None, None).unwrap();
            assert!(!engine.supports_batching());
            assert!(!engine.caps.supports_logprobs);
            assert_eq!(engine.caps.max_context_tokens, 524_288);
            assert_eq!(engine.caps.kv_pool_tokens, 524_288);
        }

        fn active_seq(tx: tokio_mpsc::Sender<BatchEvent>, top_logprobs: Option<usize>) -> ActiveBatchSeq {
            ActiveBatchSeq {
                prefill_pos: 0,
                seq_id: 3,
                max_tokens: 64,
                stop_ids: Vec::new(),
                top_logprobs,
                generated: 0,
                prefix_hit_tokens: 0,
                stats: SpecStats::default(),
                cancel: Arc::new(AtomicBool::new(false)),
                tx,
                emitted_any: false,
                undelivered_done: None,
                _hold: None,
            }
        }

        fn step(tokens: &[u32], drafted: u32, accepted: u32, flags: u32) -> KimiBatchSeqResult {
            let mut res = KimiBatchSeqResult {
                seq_id: 3,
                num_tokens: tokens.len() as u32,
                drafted_tokens: drafted,
                accepted_draft_tokens: accepted,
                flags,
                ..KimiBatchSeqResult::default()
            };
            res.tokens[..tokens.len()].copy_from_slice(tokens);
            res
        }

        #[test]
        fn decode_steps_count_root_only_steps_but_not_the_prefill_token() {
            let (tx, mut rx) = tokio_mpsc::channel(16);
            let mut seq = active_seq(tx, None);
            let vt = batch_capable_lib().batch.unwrap();
            let steps = [
                step(&[5], 0, 0, 0),                          // prefill completes: first token
                step(&[6, 7, 8], 4, 2, 0),                    // drafted step
                step(&[9], 0, 0, 0),                          // root-only step
                step(&[10, 11], 2, 1, KIMI_BATCH_RES_FINISHED), // drafted step, finished
            ];
            let mut flags = Vec::new();
            for res in &steps {
                route_step_result(&mut seq, res, &vt, fake_handle(), &mut Vec::new(), &[]);
                if let Ok(BatchEvent::Tokens { decode_step, .. }) = rx.try_recv() {
                    flags.push(decode_step);
                }
            }
            assert_eq!(flags, [false, true, true, true]);
            match rx.try_recv() {
                Ok(BatchEvent::Done { generated, stats, .. }) => {
                    assert_eq!(generated, 7);
                    assert_eq!((stats.steps, stats.drafted, stats.accepted), (3, 6, 3));
                    assert_eq!(stats.accepted_hist, [1, 1, 1]);
                }
                other => panic!("expected Done, got {other:?}"),
            }
        }

        unsafe extern "C" fn step_lp_wrong_token(
            _: *mut KimiFastHandle,
            _: u32,
            out: *mut KimiTokenLogprob,
            _: u32,
            count: *mut u32,
        ) -> i32 {
            // Safety: the frontend passes room for KIMI_BATCH_MAX_STEP_TOKENS records.
            unsafe {
                *out = KimiTokenLogprob {
                    token_id: 999,
                    ..KimiTokenLogprob::default()
                };
                *count = 1;
            }
            0
        }

        #[test]
        fn malformed_step_results_fail_the_sequence_before_touching_its_state() {
            let mut vt = batch_capable_lib().batch.unwrap();
            for (res, needle) in [
                (step(&[5, 6], 1, 2, 0), "accepted of 1 drafted"),
                (
                    KimiBatchSeqResult {
                        num_tokens: u32::MAX,
                        drafted_tokens: u32::MAX,
                        accepted_draft_tokens: u32::MAX,
                        ..step(&[], 0, 0, 0)
                    },
                    "tokens for seq 3",
                ),
            ] {
                let (tx, mut rx) = tokio_mpsc::channel(4);
                let mut seq = active_seq(tx, None);
                assert!(route_step_result(&mut seq, &res, &vt, fake_handle(), &mut Vec::new(), &[]));
                match rx.try_recv() {
                    Ok(BatchEvent::Error(e)) => assert!(e.contains(needle), "{e}"),
                    other => panic!("expected an error, got {other:?}"),
                }
                assert_eq!(seq.stats.steps, 0);
                assert!(seq.stats.accepted_hist.is_empty());
                assert_eq!(seq.generated, 0);
            }

            // A logprob record for another token than the one emitted.
            vt.seq_step_logprobs = Some(step_lp_wrong_token);
            let (tx, mut rx) = tokio_mpsc::channel(4);
            let mut seq = active_seq(tx, Some(1));
            assert!(route_step_result(&mut seq, &step(&[5], 0, 0, 0), &vt, fake_handle(), &mut Vec::new(), &[]));
            assert!(matches!(rx.try_recv(), Ok(BatchEvent::Error(e)) if e.contains("logprob record is for token 999")));
        }

        #[test]
        fn step_results_must_match_the_submitted_sequences_one_to_one() {
            let res = |ids: &[u32]| -> Vec<KimiBatchSeqResult> {
                ids.iter()
                    .map(|&seq_id| KimiBatchSeqResult {
                        seq_id,
                        ..KimiBatchSeqResult::default()
                    })
                    .collect()
            };
            let routes = match_step_results(&[4, 9, 2], &res(&[2, 4, 9])).unwrap();
            assert_eq!(&routes[..3], &[2, 0, 1]);
            let dup = match_step_results(&[4, 9], &res(&[4, 4])).unwrap_err();
            assert!(dup.contains("more than once"), "{dup}");
            let unknown = match_step_results(&[4, 9], &res(&[4, 7])).unwrap_err();
            assert!(unknown.contains("seq_id 7") && unknown.contains("not submitted"), "{unknown}");
        }

        #[test]
        fn follower_retries_acquire_and_reports_only_the_published_hit() {
            #[derive(Default)]
            struct Producer { calls: u32, published: bool }
            unsafe extern "C" fn acquire(
                h: *mut KimiFastHandle, _: *const u32, _: u32, seed: u64, _: f32, _: f32,
                _: u32, sid: *mut u32, hit: *mut u32,
            ) -> i32 {
                let state = unsafe { &mut *h.cast::<Producer>() };
                state.calls += 1;
                if seed == 12 && !state.published {
                    unsafe { *sid = 0 };
                    return KIMI_BATCH_ERR_PREFIX_WAIT;
                }
                unsafe {
                    *sid = (seed - 11) as u32;
                    *hit = if seed == 12 { 256 } else { 0 };
                }
                0
            }
            let mut producer = Producer::default();
            let lib = batch_capable_lib();
            let vt = BatchVtable { seq_acquire: acquire, ..lib.batch.unwrap() };
            let guard = HandleGuard {
                native: Arc::new(NativeHandle { lib, handle: (&raw mut producer).cast() }), step_seq: 0,
                last_single_top_logprobs: 0, greedy_sampling_set: false,
            };
            let mut pending = VecDeque::new();
            let mut clients = Vec::new();
            for seed in [11, 12, 13] {
                let (tx, rx) = tokio_mpsc::channel(2);
                pending.push_back(PendingBatchReq {
                    #[cfg(feature = "KIMI_VISION")]
                    images: Vec::new(),
                    params: BatchGenParams {
                        prompt: vec![if seed == 13 { 2 } else { 1 }; 257], max_tokens: 1, stop_ids: vec![], seed,
                        temperature: 0.0, top_p: 1.0, top_logprobs: None,
                    },
                    tx, cancel: Arc::new(AtomicBool::new(false)), priority: false,
                    hold: None, gate: None, prefix_wait: None, bypassed: 0,
                });
                clients.push(rx);
            }
            let mut active = Vec::new();
            let healthy = AtomicBool::new(true);
            let counters = PrefixCacheCounters::default();
            let mut consecutive = 0;
            let mut admit = |active: &mut Vec<_>, pending: &mut VecDeque<_>| {
                admit_pending(&guard, vt, 3, active, pending, &mut Vec::new(), &healthy, &counters,
                              &|_, _| panic!("unexpected release"), &mut consecutive, 0);
            };
            admit(&mut active, &mut pending);
            assert_eq!((producer.calls, active.len(), pending.len()), (3, 2, 1));
            assert!(matches!(clients[0].try_recv(), Ok(BatchEvent::Admitted { prefix_hit_tokens: 0, .. })));
            assert!(clients[1].try_recv().is_err());
            assert!(matches!(clients[2].try_recv(), Ok(BatchEvent::Admitted { prefix_hit_tokens: 0, .. })));
            admit(&mut active, &mut pending);
            assert_eq!(producer.calls, 3);
            active[1].prefill_pos = 256;
            admit(&mut active, &mut pending);
            assert_eq!(producer.calls, 3);
            active[0].prefill_pos = 128;
            admit(&mut active, &mut pending);
            assert_eq!(producer.calls, 4);
            // A deferred ordinary batch from an older engine reports zero. The following
            // follower slice reports the committed position. Neither advanced this producer.
            for pos in [0, 128] {
                let mut deferred = step(&[], 0, 0, 0);
                deferred.kv_pos = pos;
                assert!(!route_step_result(&mut active[0], &deferred, &vt, guard.handle, &mut Vec::new(), &[]));
                admit(&mut active, &mut pending);
                assert_eq!(producer.calls, 4);
            }
            producer.published = true;
            // The final prefill step can emit its first token at the last reported position.
            let mut first = step(&[7], 0, 0, 0);
            first.kv_pos = active[0].prefill_pos;
            active[0].max_tokens = 2;
            assert!(!route_step_result(&mut active[0], &first, &vt, guard.handle, &mut Vec::new(), &[]));
            admit(&mut active, &mut pending);
            assert_eq!((producer.calls, active.len(), pending.len()), (5, 3, 0));
            assert!(matches!(clients[1].try_recv(), Ok(BatchEvent::Admitted { prefix_hit_tokens: 256, .. })));
            assert_eq!(counters.tokens_total.load(Ordering::Relaxed), 256);
            assert!(healthy.load(Ordering::Relaxed));
        }

        #[test]
        fn blocked_admissions_wait_for_a_release_or_backoff_and_are_bypassed_boundedly() {
            let now = Instant::now();
            let g1 = AdmissionGate::after_failure(None, 7, now);
            assert!(!g1.is_open(7, now));
            assert!(g1.is_open(8, now), "a release opens the gate");
            assert!(g1.is_open(7, now + ADMISSION_RETRY_MIN));
            let mut g = g1;
            for _ in 0..10 {
                g = AdmissionGate::after_failure(Some(g), 7, now);
            }
            assert_eq!(g.retry_at - now, ADMISSION_RETRY_MAX, "backoff is bounded");

            let ready_set = |set: &'static [usize]| move |i: usize| set.contains(&i);
            assert_eq!(choose_ready(0..5, ready_set(&[0, 2]), 0), Some(0));
            assert_eq!(choose_ready(0..5, ready_set(&[2, 3]), 0), Some(2));
            assert_eq!(choose_ready(0..9, ready_set(&[ADMISSION_LOOKAHEAD + 1]), 0), None);
            assert_eq!(choose_ready(0..5, ready_set(&[2]), MAX_ADMISSION_BYPASSES), None);
            assert_eq!(choose_ready(1..5, ready_set(&[0, 3]), 0), Some(3), "only later entries");
        }

        #[test]
        fn rejected_steps_isolate_the_sequence_that_cannot_run_before_ending_it() {
            // One sequence: it is ended after STEP_REJECT_LIMIT rejections with nothing released.
            let mut r = StepRejection::default();
            for _ in 1..STEP_REJECT_LIMIT {
                assert_eq!(r.rejected(3, 1), None);
                assert!(r.rejecting() && r.retry_at().unwrap() > Instant::now());
            }
            // A release in between starts over.
            r.observe_releases(4);
            assert!(!r.rejecting());
            for _ in 1..STEP_REJECT_LIMIT {
                assert_eq!(r.rejected(4, 1), None);
            }
            assert_eq!(r.rejected(4, 1), Some(0));
            assert!(!r.rejecting());

            // Two sequences: the batch is rejected, then each is stepped alone. One that runs
            // alone is not ended; the other is ended after being rejected alone LIMIT times.
            let mut r = StepRejection::default();
            for _ in 1..STEP_REJECT_LIMIT {
                assert_eq!(r.rejected(5, 2), None);
                assert_eq!(r.members(2), 0..2);
            }
            assert_eq!(r.rejected(5, 2), None);
            assert_eq!(r.members(2), 0..1, "now stepping sequence 0 alone, at once");
            assert!(r.retry_at().unwrap() <= Instant::now());
            r.succeeded(5, 2);
            assert_eq!(r.members(2), 1..2);
            for _ in 1..STEP_REJECT_LIMIT {
                assert_eq!(r.rejected(5, 2), None);
                assert_eq!(r.members(2), 1..2);
            }
            assert_eq!(r.rejected(5, 2), Some(1));

            // Both run alone: the whole batch is tried again and one rejection isolates again.
            let mut r = StepRejection::default();
            for _ in 0..STEP_REJECT_LIMIT {
                r.rejected(6, 2);
            }
            r.succeeded(6, 2);
            r.succeeded(6, 2);
            assert_eq!(r.members(2), 0..2);
            assert!(r.rejecting(), "nothing is admitted before the whole batch runs");
            assert_eq!(r.rejected(6, 2), None);
            assert_eq!(r.members(2), 0..1);
            r.succeeded(6, 2);
            r.succeeded(6, 2);
            r.succeeded(6, 2);
            assert!(!r.rejecting(), "the whole batch ran");
        }

        #[test]
        fn a_sequence_ended_for_capacity_gets_one_terminal_event() {
            let (tx, mut rx) = tokio_mpsc::channel(4);
            let mut seq = active_seq(tx, None);
            finish_for_capacity(&mut seq);
            assert!(matches!(rx.try_recv(), Ok(BatchEvent::Error(e)) if e == CAPACITY_REJECTED));
            let (tx, mut rx) = tokio_mpsc::channel(4);
            let mut seq = active_seq(tx, None);
            seq.generated = 9;
            finish_for_capacity(&mut seq);
            assert!(matches!(
                rx.try_recv(),
                Ok(BatchEvent::Done { generated: 9, hit_stop: false, .. })
            ));
            assert!(rx.try_recv().is_err());
        }

        #[test]
        fn terminal_events_survive_a_full_channel() {
            let vt = batch_capable_lib().batch.unwrap();
            // Tokens do not fit: the sequence is ended and its error waits for room.
            let (tx, mut rx) = tokio_mpsc::channel(1);
            let mut seq = active_seq(tx, None);
            seq.emitted_any = true;
            seq.tx.try_send(BatchEvent::Admitted { prefix_hit_tokens: 0, active: 1 }).unwrap();
            assert!(route_step_result(&mut seq, &step(&[6], 1, 0, 0), &vt, fake_handle(), &mut Vec::new(), &[]));
            let mut pending: Vec<PendingDone> = PendingDone::from_finished(seq).into_iter().collect();
            assert_eq!(pending.len(), 1);
            assert!(matches!(rx.try_recv(), Ok(BatchEvent::Admitted { .. })));
            retry_pending_done(&mut pending);
            assert!(pending.is_empty());
            assert!(matches!(rx.try_recv(), Ok(BatchEvent::Error(e)) if e.contains("fell behind")));

            // A per-sequence error on a full channel is kept as well.
            let (tx, mut rx) = tokio_mpsc::channel(1);
            let mut seq = active_seq(tx, None);
            seq.tx.try_send(BatchEvent::Admitted { prefix_hit_tokens: 0, active: 1 }).unwrap();
            let failed = KimiBatchSeqResult {
                status: -3,
                ..step(&[], 0, 0, 0)
            };
            assert!(route_step_result(&mut seq, &failed, &vt, fake_handle(), &mut Vec::new(), &[]));
            let mut pending: Vec<PendingDone> = PendingDone::from_finished(seq).into_iter().collect();
            let _ = rx.try_recv();
            retry_pending_done(&mut pending);
            assert!(matches!(rx.try_recv(), Ok(BatchEvent::Error(e)) if e.contains("failed: -3")));
        }

        #[test]
        fn worker_exit_outside_shutdown_marks_the_engine_unhealthy() {
            for shutdown in [false, true] {
                let inbox = Arc::new((
                    Mutex::new(SchedInbox {
                        queue: VecDeque::new(),
                        shutdown,
                    }),
                    Condvar::new(),
                ));
                let healthy = Arc::new(AtomicBool::new(true));
                drop(WorkerExitGuard {
                    inbox,
                    healthy: healthy.clone(),
                });
                assert_eq!(healthy.load(Ordering::Acquire), shutdown);
            }
        }

        static RELEASE_CODES: Mutex<Vec<i32>> = Mutex::new(Vec::new());
        unsafe extern "C" fn scripted_release(_: *mut KimiFastHandle, _: u32) -> i32 {
            RELEASE_CODES.lock().unwrap().remove(0)
        }

        #[test]
        fn release_error_followed_by_not_found_is_an_engine_fault() {
            let vt = BatchVtable {
                seq_release: scripted_release,
                ..batch_capable_lib().batch.unwrap()
            };
            for (codes, healthy_after, zombie) in [
                (vec![0], true, false),
                (vec![KIMI_BATCH_ERR_NOT_FOUND], true, false),
                (vec![-12, 0], true, false),
                (vec![-12, KIMI_BATCH_ERR_NOT_FOUND], false, false),
                (vec![-12, -4], false, true),
            ] {
                *RELEASE_CODES.lock().unwrap() = codes.clone();
                let healthy = AtomicBool::new(true);
                let mut zombies = Vec::new();
                release_sequence(&vt, fake_handle(), 3, &healthy, &mut zombies);
                assert_eq!(healthy.load(Ordering::Acquire), healthy_after, "{codes:?}");
                assert_eq!(!zombies.is_empty(), zombie, "{codes:?}");
                assert!(RELEASE_CODES.lock().unwrap().is_empty(), "{codes:?}: no further calls");
            }
        }

        unsafe extern "C" fn prefill_ok(
            _: *mut KimiFastHandle,
            _: u32,
            _: *const u32,
            _: u32,
            _: u32,
            out: *mut u32,
        ) -> c_int {
            // Safety: the frontend passes a valid output slot.
            unsafe { *out = 5 };
            0
        }
        unsafe extern "C" fn verify_counted(
            _: *mut KimiFastHandle,
            _: *const KimiStepState,
            out: *mut u32,
            n: *mut u32,
        ) -> c_int {
            let count = VERIFY_COUNT.with(Cell::get);
            // Safety: the frontend passes room for KIMI_MAX_DECODE_M tokens.
            unsafe {
                for i in 0..count {
                    *out.add(i as usize) = 6 + i;
                }
                *n = count;
            }
            0
        }
        unsafe extern "C" fn commit_ok(_: *mut KimiFastHandle, _: u32, _: *const u32, _: u32) -> c_int {
            0
        }
        thread_local! {
            static VERIFY_COUNT: Cell<u32> = const { Cell::new(1) };
        }

        #[test]
        fn single_stream_prefill_passes_whole_prompt_remaining() {
            thread_local! {
                static CHUNKS: std::cell::RefCell<Vec<(u32, u32, u32)>> = Default::default();
            }
            unsafe extern "C" fn record(
                _: *mut KimiFastHandle, _: u32, _: *const u32, rows: u32, pos: u32,
                remaining: u32, out: *mut u32,
            ) -> c_int {
                CHUNKS.with(|v| v.borrow_mut().push((pos, rows, remaining)));
                unsafe { *out = 5 };
                0
            }
            let lib = KimiFastLib { prefill_remaining: Some(record), ..mock_lib(resolve_present) };
            let engine = open(lib, true, false).unwrap();
            engine.generate_tokens(&vec![1; 3072], 1, &[], |_, _| {}, |_| true).unwrap();
            CHUNKS.with(|v| assert_eq!(*v.borrow(), [(0, 1536, 3072), (1536, 1536, 1536)]));
        }

        #[test]
        fn legacy_verify_counts_every_step_and_rejects_impossible_token_counts() {
            let lib = || KimiFastLib {
                prefill_chunk: prefill_ok,
                step_verify: verify_counted,
                commit: commit_ok,
                ..mock_lib(resolve_absent)
            };
            let p = InitParams {
                rank: 0,
                world_size: 1,
                max_context: 4096,
                max_batch_rows: 1536,
                enable_ec_mxfp8: false,
                enable_dspark: false,
                enable_l2_prefetch: true,
                pack_path: Path::new("/nonexistent/model"),
                rdma_devs: "",
                peers: "",
                spec_len: 4,
                tree_budget: None,
            };
            let engine = FastEngine::open(lib(), &p).unwrap();
            VERIFY_COUNT.with(|c| c.set(1));
            let steps = std::cell::Cell::new(0u32);
            let mut toks = Vec::new();
            let (generated, _, stats) = engine
                .generate_tokens(&[1, 2], 4, &[], |_, _| steps.set(steps.get() + 1), |t| {
                    toks.push(t);
                    true
                })
                .unwrap();
            // The prefill token is not a step; each of the three verifies is one.
            assert_eq!((generated, stats.steps, steps.get()), (4, 3, 3));
            for bad in [0u32, KIMI_MAX_DECODE_M as u32 + 1] {
                VERIFY_COUNT.with(|c| c.set(bad));
                let err = engine
                    .generate_tokens(&[1, 2], 4, &[], |_, _| {}, |_| true)
                    .unwrap_err();
                assert!(err.contains("accepted tokens"), "{err}");
            }
        }

        #[test]
        fn default_off_uses_legacy_init_and_never_resolves_init_v2() {
            for resolver in [resolve_absent as InitV2Resolver, resolve_present] {
                reset();
                let engine = open(mock_lib(resolver), false, false).expect("legacy init");
                assert_eq!(counters(), (1, 0, 0, 0));
                drop(engine);
                assert_eq!(FREES.with(Cell::get), 1);
            }
        }
    }
}
