use http::{Method, StatusCode};
use http_body_util::BodyExt;
use kimi_serve::cli::Args;
use kimi_serve::ffi::{FastEngine, InitParams, KimiFastLib};
use kimi_serve::http::{AppState, dispatch};
use kimi_serve::tokenizer::KimiTokenizer;
use serde_json::{Value, json};
use std::future::poll_fn;
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::process::Command;
use std::sync::Arc;
use std::task::Poll;
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};

const MOCK_C_SRC: &str = r#"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint32_t rank;
    uint32_t world_size;
    uint32_t max_context;
    uint32_t max_batch_rows;
    uint32_t enable_ec_mxfp8;
    uint32_t enable_dspark;
    uint32_t enable_l2_prefetch;
    const char* pack_path;
    const char* rdma_devs;
    const char* peers;
} KimiFastConfig;

typedef struct __attribute__((aligned(64))) {
    uint32_t active_rows;
    uint32_t seq_id;
    uint32_t kv_len;
    uint32_t step_seq;
    uint32_t tokens[16];
    uint32_t positions[16];
    int32_t  tree_parent[16];
    uint32_t ancestor_mask[16];
    uint32_t accepted_path[16];
    uint32_t accepted_count;
    uint32_t bonus_token;
    uint32_t dspark_branches;
    uint32_t flags;
    uint64_t kv_block_table_ptr;
    uint64_t rdma_ctl_ptr;
} KimiStepState;

typedef struct {
    uint32_t rank;
    uint32_t cursor;
    uint32_t commits;
} MockHandle;

// Sequence: "plan" <|close|> "think" <|sep|> <|open|> "response" <|sep|> "Hello" "!" <|close|> "response" <|sep|> <|end_of_msg|>
static const uint32_t SCRIPT[] = { 10, 1, 11, 2, 0, 12, 2, 13, 14, 1, 12, 2, 3 };
static const uint32_t SCRIPT_LEN = sizeof(SCRIPT) / sizeof(SCRIPT[0]);

int kimi_fast_init(const KimiFastConfig* cfg, void** out_handle) {
    if (!cfg || !out_handle) return -1;
    MockHandle* h = (MockHandle*)calloc(1, sizeof(MockHandle));
    if (!h) return -2;
    h->rank = cfg->rank;
    h->cursor = 0;
    *out_handle = h;
    return 0;
}

int kimi_fast_init_edv_special(const KimiFastConfig* cfg, uint32_t cap,
                               const uint32_t* ids, uint32_t count, void** out) {
    const uint32_t expected[] = {0, 1, 2, 3, 14};
    if (count != 5 || memcmp(ids, expected, sizeof(expected)) || cap != 1) return -1;
    return kimi_fast_init(cfg, out);
}

int kimi_fast_prefill_chunk(void* handle, uint32_t seq_id, const uint32_t* tokens,
                            uint32_t num_tokens, uint32_t start_pos, uint32_t* out_next_token) {
    (void)seq_id;
    MockHandle* h = (MockHandle*)handle;
    if (!h || !out_next_token) return -1;
    if (num_tokens > 0 && tokens[0] == 99) return -3; // simulated fatal CUDA fault
    if (start_pos == 0) h->cursor = 0;
    *out_next_token = SCRIPT[0];
    h->cursor = 1;
    return 0;
}

int kimi_fast_step_verify(void* handle, const KimiStepState* host_state,
                          uint32_t* out_accepted_tokens, uint32_t* out_num_accepted) {
    MockHandle* h = (MockHandle*)handle;
    if (!h || !host_state || !out_accepted_tokens || !out_num_accepted) return -1;
    // Emit up to 2 tokens per step to exercise multi-token speculative acceptance.
    uint32_t n = 0;
    while (n < 2 && h->cursor < SCRIPT_LEN) {
        out_accepted_tokens[n++] = SCRIPT[h->cursor++];
    }
    if (n == 0) {
        out_accepted_tokens[0] = 3; // <|end_of_msg|>
        n = 1;
    }
    *out_num_accepted = n;
    return 0;
}

int kimi_fast_commit(void* handle, uint32_t seq_id, const uint32_t* path, uint32_t count) {
    (void)seq_id; (void)path;
    MockHandle* h = (MockHandle*)handle;
    if (!h || count == 0) return -1;
    h->commits += count;
    return 0;
}

int kimi_fast_run_follower(void* handle) {
    MockHandle* h = (MockHandle*)handle;
    return (h && h->rank > 0) ? 0 : -1;
}

void kimi_fast_free(void* handle) {
    free(handle);
}
"#;

fn build_mock_lib(dir: &Path) -> PathBuf {
    let c_path = dir.join("mock_kimi.c");
    std::fs::write(&c_path, MOCK_C_SRC).expect("write mock_kimi.c");

    #[cfg(target_os = "macos")]
    let (lib_name, shared_flag) = ("libmock_kimi.dylib", "-dynamiclib");
    #[cfg(not(target_os = "macos"))]
    let (lib_name, shared_flag) = ("libmock_kimi.so", "-shared");

    let lib_path = dir.join(lib_name);
    let status = Command::new("cc")
        .args([shared_flag, "-fPIC", "-O2", "-o"])
        .arg(&lib_path)
        .arg(&c_path)
        .status()
        .expect("invoke C compiler");
    assert!(
        status.success(),
        "failed to compile mock_kimi shared library"
    );
    lib_path
}

fn mock_tokenizer_json() -> Value {
    json!({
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
                "<|open|>": 0,
                "<|close|>": 1,
                "<|sep|>": 2,
                "<|end_of_msg|>": 3,
                "<unk>": 4,
                "plan": 10,
                "think": 11,
                "response": 12,
                "Hello": 13,
                "!": 14,
                "Hi": 15
            }
        }
    })
}

fn mock_tokenizer() -> KimiTokenizer {
    KimiTokenizer::from_bytes(&serde_json::to_vec(&mock_tokenizer_json()).unwrap()).unwrap()
}

#[test]
fn guarded_turbo_init_receives_tokenizer_ids_on_every_rank() {
    let dir = std::env::temp_dir().join(format!("kimi_edv_init_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let lib_path = build_mock_lib(&dir);
    let mut tok = mock_tokenizer_json();
    let added = tok["added_tokens"].as_array_mut().unwrap();
    let mut extra = added[3].clone();
    extra["id"] = json!(14);
    extra["content"] = json!("!");
    added.insert(0, extra);
    std::fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&tok).unwrap()).unwrap();
    for rank in 0..6 {
        let params = InitParams {
            rank, world_size: 6, max_context: 2048, max_batch_rows: 16,
            enable_ec_mxfp8: false, enable_dspark: false, enable_l2_prefetch: false,
            pack_path: &dir, rdma_devs: "", peers: "", spec_len: 1, tree_budget: None,
        };
        let lib = KimiFastLib::load(Some(&lib_path)).unwrap();
        FastEngine::open_with_options(lib, &params, true, true).unwrap();
    }
    std::fs::remove_dir_all(dir).unwrap();
}

async fn read_body(resp: http::Response<kimi_serve::http::RespBody>) -> (StatusCode, String) {
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

#[tokio::test]
async fn end_to_end_mock_ffi_http_sse_and_metrics() {
    let tmp = std::env::temp_dir().join(format!("kimi_serve_test_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let lib_path = build_mock_lib(&tmp);

    // 1. Verify CLI flag parsing matches cluster workflow.
    let parsed = Args::parse_from(&[
        "--model".into(),
        tmp.to_string_lossy().into_owned(),
        "--lib".into(),
        lib_path.to_string_lossy().into_owned(),
        "--host".into(),
        "0.0.0.0".into(),
        "--port".into(),
        "8199".into(),
        "--rank".into(),
        "0".into(),
        "--peers".into(),
        "192.0.2.11:29500,192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500"
            .into(),
        "--verbs".into(),
        "rocep1s0f0:3,roceP2p1s0f0:3".into(),
        "--max-model-len".into(),
        "262144".into(),
        "--kv-cache-tokens".into(),
        "262144".into(),
        "--max-batch-rows".into(),
        "1536".into(),
        "--spec-len".into(),
        "4".into(),
        "--tree-budget".into(),
        "2".into(),
    ])
    .unwrap();
    assert_eq!(parsed.world_size(), 6);
    assert_eq!(parsed.kv_cache_tokens, 262_144);
    assert_eq!(parsed.spec_len, 4);
    assert_eq!(parsed.tree_budget, Some(2));

    // 2. Verify follower rank enters and exits cleanly via FFI.
    let follower_lib = KimiFastLib::load(Some(&lib_path)).unwrap();
    let follower_eng = FastEngine::open(
        follower_lib,
        &InitParams {
            rank: 1,
            world_size: 6,
            max_context: 262_144,
            max_batch_rows: 1536,
            enable_ec_mxfp8: false,
            enable_dspark: true,
            enable_l2_prefetch: true,
            pack_path: &tmp,
            rdma_devs: "rocep1s0f0:3",
            peers: "",
            spec_len: 4,
            tree_budget: Some(2),
        },
    )
    .unwrap();
    follower_eng.run_follower().unwrap();

    // 3. Spin up rank 0 AppState against mock libkimi_fast.
    let lib = KimiFastLib::load(Some(&lib_path)).unwrap();
    let engine = FastEngine::open(
        lib,
        &InitParams {
            rank: 0,
            world_size: 1,
            max_context: 262_144,
            max_batch_rows: 1536,
            enable_ec_mxfp8: false,
            enable_dspark: true,
            enable_l2_prefetch: true,
            pack_path: &tmp,
            rdma_devs: "rocep1s0f0:3",
            peers: "",
            spec_len: 4,
            tree_budget: None,
        },
    )
    .unwrap();

    let state = Arc::new(AppState::new(
        "kimi-k3.1-pro".into(),
        262_144,
        262_144,
        engine,
        mock_tokenizer(),
    ));

    // GET /health
    let (status, body) =
        read_body(dispatch(Method::GET, "/health", b"", state.clone()).await).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["status"],
        "ok"
    );

    // GET /v1/models
    let (status, body) =
        read_body(dispatch(Method::GET, "/v1/models", b"", state.clone()).await).await;
    assert_eq!(status, StatusCode::OK);
    let models: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(models["data"][0]["id"], "kimi-k3.1-pro");
    assert_eq!(models["data"][0]["max_model_len"], 262_144);

    // POST /v1/chat/completions (non-streaming with greedy sampling + effort)
    let chat_req = serde_json::to_vec(&json!({
        "model": "kimi-k3.1-pro",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 32,
        "effort": "low",
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42
    }))
    .unwrap();
    let (status, body) = read_body(
        dispatch(
            Method::POST,
            "/v1/chat/completions",
            &chat_req,
            state.clone(),
        )
        .await,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let chat_json: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        chat_json["choices"][0]["message"]["reasoning_content"],
        "plan"
    );
    assert_eq!(chat_json["choices"][0]["message"]["content"], "Hello!");
    assert_eq!(chat_json["choices"][0]["finish_reason"], "stop");
    // DSpark enabled: speculative metrics are populated from verified steps.
    assert!(chat_json["usage"]["speculative"]["steps"].as_u64().unwrap() > 0);
    assert!(
        chat_json["usage"]["speculative"]["accepted"]
            .as_u64()
            .unwrap()
            > 0
    );

    // POST /v1/chat/completions (SSE streaming with include_usage + step coalescing)
    let sse_req = serde_json::to_vec(&json!({
        "model": "kimi-k3.1-pro",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 32,
        "stream": true,
        "stream_options": { "include_usage": true }
    }))
    .unwrap();
    let (status, sse_body) = read_body(
        dispatch(
            Method::POST,
            "/v1/chat/completions",
            &sse_req,
            state.clone(),
        )
        .await,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(sse_body.ends_with("data: [DONE]\n\n"));
    let mut got_reasoning = String::new();
    let mut got_content = String::new();
    let mut content_chunks = 0usize;
    let mut got_usage = false;
    for line in sse_body.lines() {
        if let Some(data) = line.strip_prefix("data: ")
            && data != "[DONE]"
        {
            let v: Value = serde_json::from_str(data).unwrap();
            if let Some(r) = v["choices"][0]["delta"]["reasoning_content"].as_str() {
                got_reasoning.push_str(r);
            }
            if let Some(c) = v["choices"][0]["delta"]["content"].as_str() {
                got_content.push_str(c);
                content_chunks += 1;
            }
            if v["usage"]["speculative"]["steps"].as_u64().is_some() {
                got_usage = true;
            }
        }
    }
    assert_eq!(got_reasoning, "plan");
    assert_eq!(got_content, "Hello!");
    assert_eq!(
        content_chunks, 1,
        "2-token verified step should coalesce into 1 SSE content chunk"
    );
    assert!(
        got_usage,
        "expected final SSE usage chunk with speculative stats"
    );

    // Sampling & prompt-length validation -> 400 Bad Request
    for bad in [
        json!({"messages": [{"role": "user", "content": "Hi"}], "temperature": 0.7}),
        json!({"messages": [{"role": "user", "content": "Hi"}], "presence_penalty": 0.5}),
        json!({"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 0}),
    ] {
        let raw = serde_json::to_vec(&bad).unwrap();
        let (st, _) =
            read_body(dispatch(Method::POST, "/v1/chat/completions", &raw, state.clone()).await)
                .await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "expected 400 for {bad}");
    }

    // P0 #18: SSE stop sequence spanning tokens must not leak trailing stop prefix.
    let sse_stop_req = serde_json::to_vec(&json!({
        "model": "kimi-k3.1-pro",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 32,
        "stream": true,
        "stop": ["lo!"]
    }))
    .unwrap();
    let (st_stop, sse_stop_body) = read_body(
        dispatch(
            Method::POST,
            "/v1/chat/completions",
            &sse_stop_req,
            state.clone(),
        )
        .await,
    )
    .await;
    assert_eq!(st_stop, StatusCode::OK);
    let mut stop_content = String::new();
    for line in sse_stop_body.lines() {
        if let Some(data) = line.strip_prefix("data: ")
            && data != "[DONE]"
        {
            let v: Value = serde_json::from_str(data).unwrap();
            if let Some(c) = v["choices"][0]["delta"]["content"].as_str() {
                stop_content.push_str(c);
            }
        }
    }
    assert_eq!(stop_content, "Hel");

    // P0 #20: Multi-element prompt arrays -> 400 Bad Request
    let batch_cmpl_req = serde_json::to_vec(&json!({
        "model": "kimi-k3.1-pro",
        "prompt": ["Hi", "Hi"],
        "max_tokens": 8
    }))
    .unwrap();
    let (st_batch, _) = read_body(
        dispatch(
            Method::POST,
            "/v1/completions",
            &batch_cmpl_req,
            state.clone(),
        )
        .await,
    )
    .await;
    assert_eq!(st_batch, StatusCode::BAD_REQUEST);

    // Oversized body (> 32 MiB) -> 413 Payload Too Large
    let huge = vec![b' '; kimi_serve::http::MAX_REQUEST_BODY_BYTES + 1];
    let (st, _) =
        read_body(dispatch(Method::POST, "/v1/chat/completions", &huge, state.clone()).await).await;
    assert_eq!(st, StatusCode::PAYLOAD_TOO_LARGE);

    // POST /v1/completions (non-streaming + stop sequence)
    let cmpl_req = serde_json::to_vec(&json!({
        "model": "kimi-k3.1-pro",
        "prompt": "Hi",
        "max_tokens": 32,
        "stop": ["!"]
    }))
    .unwrap();
    let (status, cmpl_body) =
        read_body(dispatch(Method::POST, "/v1/completions", &cmpl_req, state.clone()).await).await;
    assert_eq!(status, StatusCode::OK);
    let cmpl_json: Value = serde_json::from_str(&cmpl_body).unwrap();
    assert_eq!(cmpl_json["object"], "text_completion");
    assert_eq!(cmpl_json["choices"][0]["finish_reason"], "stop");
    assert!(
        !cmpl_json["choices"][0]["text"]
            .as_str()
            .unwrap()
            .contains('!')
    );

    // POST /v1/completions (SSE streaming with include_usage)
    let cmpl_sse_req = serde_json::to_vec(&json!({
        "model": "kimi-k3.1-pro",
        "prompt": "Hi",
        "max_tokens": 32,
        "stream": true,
        "stream_options": { "include_usage": true }
    }))
    .unwrap();
    let (status, cmpl_sse) = read_body(
        dispatch(
            Method::POST,
            "/v1/completions",
            &cmpl_sse_req,
            state.clone(),
        )
        .await,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(cmpl_sse.ends_with("data: [DONE]\n\n"));
    assert!(cmpl_sse.contains("\"usage\""));

    // GET /metrics (verify speedbench --metrics Prometheus counters)
    let (status, metrics) =
        read_body(dispatch(Method::GET, "/metrics", b"", state.clone()).await).await;
    assert_eq!(status, StatusCode::OK);
    for needle in [
        "# TYPE vllm:kv_cache_size_tokens gauge",
        "vllm:kv_cache_size_tokens 262144",
        "# TYPE tessera:spec_verify_steps_total counter",
        "# TYPE tessera:spec_draft_tokens_total counter",
        "# TYPE tessera:spec_accepted_tokens_total counter",
        "tessera:completion_requests_total 5",
    ] {
        assert!(metrics.contains(needle), "missing {needle} in:\n{metrics}");
    }

    // Undrafted engine (use_dspark=false) + small max_model_len guard + mid-prefill cancel
    let lib_plain = KimiFastLib::load(Some(&lib_path)).unwrap();
    let eng_plain = FastEngine::open(
        lib_plain,
        &InitParams {
            rank: 0,
            world_size: 1,
            max_context: 4,
            max_batch_rows: 1536,
            enable_ec_mxfp8: false,
            enable_dspark: false,
            enable_l2_prefetch: true,
            pack_path: &tmp,
            rdma_devs: "rocep1s0f0:3",
            peers: "",
            spec_len: 1,
            tree_budget: None,
        },
    )
    .unwrap();
    let (gen_cancelled, hit_cancel, _) = eng_plain
        .generate_steps(&[15, 15], 8, &[3], || true, |_, _| {}, |_| true)
        .unwrap();
    assert_eq!((gen_cancelled, hit_cancel), (0, true));

    let state_small = Arc::new(AppState::new(
        "kimi-k3.1-pro".into(),
        4,
        4,
        eng_plain,
        mock_tokenizer(),
    ));
    let (st_too_long, _) = read_body(
        dispatch(
            Method::POST,
            "/v1/chat/completions",
            &chat_req,
            state_small.clone(),
        )
        .await,
    )
    .await;
    assert_eq!(st_too_long, StatusCode::BAD_REQUEST);

    let (st_ok, plain_cmpl) = read_body(
        dispatch(
            Method::POST,
            "/v1/completions",
            &serde_json::to_vec(&json!({"prompt": "Hi", "max_tokens": 2})).unwrap(),
            state_small.clone(),
        )
        .await,
    )
    .await;
    assert_eq!(st_ok, StatusCode::OK);
    let plain_json: Value = serde_json::from_str(&plain_cmpl).unwrap();
    assert!(plain_json["usage"]["speculative"].is_null());

    // Legacy mock without logprobs symbols must reject logprobs=true cleanly with 400.
    let (st_nolv, _) = read_body(
        dispatch(
            Method::POST,
            "/v1/chat/completions",
            &serde_json::to_vec(&json!({
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 4,
                "logprobs": true,
                "top_logprobs": 5
            }))
            .unwrap(),
            state_small.clone(),
        )
        .await,
    )
    .await;
    assert_eq!(st_nolv, StatusCode::BAD_REQUEST);

    // P1 #4: Sticky fatal CUDA error (-3) latches /health -> 503 Service Unavailable.
    let fault_res =
        state_small
            .engine
            .generate_steps(&[99], 4, &[3], || false, |_, _| {}, |_| true);
    assert!(fault_res.is_err());
    assert!(!state_small.engine.is_healthy());
    let (st_health, health_body) =
        read_body(dispatch(Method::GET, "/health", b"", state_small.clone()).await).await;
    assert_eq!(st_health, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        serde_json::from_str::<Value>(&health_body).unwrap()["status"],
        "unhealthy"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

const MOCK_BATCH_C_SRC: &str = r#"
#define _POSIX_C_SOURCE 200809L
#include "kimi_fast_batch.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    uint32_t rank;
    uint32_t world_size;
    uint32_t max_context;
    uint32_t max_batch_rows;
    uint32_t enable_ec_mxfp8;
    uint32_t enable_dspark;
    uint32_t enable_l2_prefetch;
    const char* pack_path;
    const char* rdma_devs;
    const char* peers;
} KimiFastConfig;

typedef struct {
    int      active;
    uint32_t seq_id;
    uint32_t cursor;
    uint32_t prefill_rem;
    uint32_t max_tokens;
    uint32_t prefix_hit;
    uint64_t seed;
    float    temp;
    float    top_p;
    uint32_t top_logprobs;
    uint32_t last_lp_count;
    KimiTokenLogprob last_lps[KIMI_BATCH_MAX_STEP_TOKENS];
} BatchSlot;

typedef struct {
    uint32_t  rank;
    char      stats_path[512];
    BatchSlot slots[KIMI_BATCH_MAX_CONCURRENCY];
    uint32_t  cached_prefix_len;
    uint32_t  cached_prefix[512];
    uint32_t  max_observed_c;
    uint32_t  total_acquires;
    uint32_t  total_releases;
    uint32_t  total_prefix_hits;
    uint32_t  stochastic_acquires;
    uint32_t  first_stop;
#ifdef MOCK_BATCH_CONTROL_FD
    int       control_fd;
    int       batch_started;
    int       cancel_started;
#endif
} MockBatchHandle;

static const uint32_t SCRIPT[] = { REPLY_TOKENS };
static const uint32_t SCRIPT_LEN = (uint32_t)(sizeof(SCRIPT) / sizeof(SCRIPT[0]));
_Static_assert(STEP_WIDTH > 0 && STEP_WIDTH <= KIMI_BATCH_MAX_STEP_TOKENS, "invalid step width");

static void write_stats(const MockBatchHandle* h) {
    if (!h->stats_path[0]) return;
    uint32_t live = 0;
    for (uint32_t i = 0; i < KIMI_BATCH_MAX_CONCURRENCY; i++) {
        if (h->slots[i].active) live++;
    }
    // Publish a complete snapshot even if an HTTP response ends before the worker releases its slot.
    char tmp_path[sizeof(h->stats_path) + sizeof(".tmp")];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", h->stats_path);
    FILE* f = fopen(tmp_path, "w");
    if (!f) return;
    fprintf(f, "max_c=%u\nlive=%u\nacquires=%u\nreleases=%u\nprefix_hits=%u\nstochastic=%u\n",
            h->max_observed_c, live, h->total_acquires, h->total_releases,
            h->total_prefix_hits, h->stochastic_acquires);
    fprintf(f, "first_stop=%u\n", h->first_stop);
    if (fclose(f) == 0) rename(tmp_path, h->stats_path);
}

int kimi_fast_init(const KimiFastConfig* cfg, void** out_handle) {
    if (!cfg || !out_handle) return -1;
    MockBatchHandle* h = (MockBatchHandle*)calloc(1, sizeof(MockBatchHandle));
    if (!h) return -2;
#ifdef MOCK_BATCH_CONTROL_FD
    h->control_fd = dup(MOCK_BATCH_CONTROL_FD);
    if (h->control_fd < 0) {
        free(h);
        return -2;
    }
#endif
    h->rank = cfg->rank;
    if (cfg->pack_path && cfg->pack_path[0]) {
        snprintf(h->stats_path, sizeof(h->stats_path), "%s/batch_stats.txt", cfg->pack_path);
    }
    write_stats(h);
    *out_handle = h;
    return 0;
}

int kimi_fast_prefill_chunk(void* handle, uint32_t seq_id, const uint32_t* tokens,
                            uint32_t num_tokens, uint32_t start_pos, uint32_t* out_next_token) {
#if MOCK_SINGLE_IMAGE
    if (!((MockBatchHandle*)handle)->slots[0].active) return -1;
    *out_next_token = SCRIPT[0];
    return 0;
#endif
    (void)handle; (void)seq_id; (void)tokens; (void)num_tokens; (void)start_pos; (void)out_next_token;
    return -1;
}

int kimi_fast_step_verify(void* handle, const void* host_state,
                          uint32_t* out_accepted_tokens, uint32_t* out_num_accepted) {
    (void)handle; (void)host_state; (void)out_accepted_tokens; (void)out_num_accepted;
    return -1;
}

int kimi_fast_commit(void* handle, uint32_t seq_id, const uint32_t* path, uint32_t count) {
    (void)handle; (void)seq_id; (void)path; (void)count;
    return -1;
}

int kimi_fast_run_follower(void* handle) {
    MockBatchHandle* h = (MockBatchHandle*)handle;
    return (h && h->rank > 0) ? 0 : -1;
}

void kimi_fast_free(void* handle) {
    MockBatchHandle* h = (MockBatchHandle*)handle;
    if (!h) return;
    write_stats(h);
#ifdef MOCK_BATCH_CONTROL_FD
    close(h->control_fd);
#endif
    free(h);
}

int32_t kimi_fast_query_caps(KimiFastHandle* handle, KimiFastCaps* out_caps) {
    if (!handle || !out_caps) return KIMI_BATCH_ERR_INVALID_ARG;
    memset(out_caps, 0, sizeof(*out_caps));
    out_caps->abi_version           = KIMI_BATCH_ABI_VERSION;
    out_caps->max_context_tokens    = 1048576u;
    out_caps->max_concurrency       = 16u;
    out_caps->supports_t_gt_0       = 1u;
    out_caps->supports_batching     = 1u;
    out_caps->supports_prefix_cache = 1u;
    out_caps->kv_precision          = 0u;
#if KIMI_VISION
    out_caps->reserved[0] = 1;
    out_caps->reserved[1] = 4;
    out_caps->reserved[2] = 1;
    if (MOCK_SINGLE_IMAGE) out_caps->supports_batching = 0;
#endif
    out_caps->supports_logprobs     = 1u;
    out_caps->kv_pool_tokens        = 4194304ull;
    return KIMI_BATCH_OK;
}

int32_t kimi_fast_seq_acquire(
    KimiFastHandle* handle,
    const uint32_t* prompt_tokens,
    uint32_t n_prompt,
    uint64_t seed,
    float temp,
    float top_p,
    uint32_t max_tokens,
    uint32_t* out_seq_id,
    uint32_t* out_prefix_hit_tokens)
{
    MockBatchHandle* h = (MockBatchHandle*)handle;
    if (!h || !prompt_tokens || n_prompt == 0u || !out_seq_id || !out_prefix_hit_tokens) {
        return KIMI_BATCH_ERR_INVALID_ARG;
    }
    uint32_t slot = KIMI_BATCH_MAX_CONCURRENCY;
    for (uint32_t i = 0; i < KIMI_BATCH_MAX_CONCURRENCY; i++) {
        if (!h->slots[i].active) { slot = i; break; }
    }
    if (slot == KIMI_BATCH_MAX_CONCURRENCY) return KIMI_BATCH_ERR_ADMISSION;

    // Simulate exact 256-token block-aligned Radix Prefix-Tree Cache lookup (sched_v7 semantics)
    uint32_t hit = 0u;
    if (h->cached_prefix_len >= 256u) {
        uint32_t limit = (n_prompt > 1u) ? (n_prompt - 1u) : 0u;
        if (limit > h->cached_prefix_len) limit = h->cached_prefix_len;
        uint32_t raw_match = 0u;
        while (raw_match < limit && prompt_tokens[raw_match] == h->cached_prefix[raw_match]) {
            raw_match++;
        }
        hit = (raw_match / 256u) * 256u;
    } else if (n_prompt >= 256u) {
        uint32_t save = (n_prompt > 512u) ? 512u : n_prompt;
        memcpy(h->cached_prefix, prompt_tokens, save * sizeof(uint32_t));
        h->cached_prefix_len = save;
    }

    BatchSlot* s = &h->slots[slot];
    memset(s, 0, sizeof(*s));
    s->active      = 1;
    s->seq_id      = slot;
    s->cursor      = 0u;
    s->prefill_rem = (hit > 0u) ? 0u : 1u;  // Cache hit skips prefill chunk (instant TTFT!)
    s->max_tokens  = max_tokens;
    s->prefix_hit  = hit;
    s->seed        = seed;
    s->temp        = temp;
    s->top_p       = top_p;

    h->total_acquires++;
    if (hit > 0u) h->total_prefix_hits++;
    if (temp > 0.0f) h->stochastic_acquires++;
    write_stats(h);

    *out_seq_id = slot;
    *out_prefix_hit_tokens = hit;
    return KIMI_BATCH_OK;
}

#if KIMI_VISION
static int valid_images(const uint32_t* ids, uint32_t n, const KimiVisionImage* images, uint32_t count) {
    if (count != 2 || !images) return -1;
    unsigned pos = 0;
    for (unsigned j = 0; j < count; ++j) {
        const KimiVisionImage* im = &images[j];
        unsigned gw = j == 0 ? 66 : 58;
        if (!im->patches || im->gh != 22 || im->gw != gw || im->num_floats != 22*gw*588) return -1;
        if (!j && im->patches[0] != (220.f/255.f - .5f)*2.f) return -1;
        while (pos < n && ids[pos] != 163602) ++pos;
        if (pos++ == n) return -1;
        while (pos < n && ids[pos] != 163603) ++pos;
        if (pos++ == n) return -1;
        for (unsigned row = 0; row < 22*gw/4; ++row)
            if (pos >= n || ids[pos++] != 163605) return -1;
        if (pos >= n || ids[pos++] != 163604) return -1;
    }
    return 0;
}

int32_t kimi_fast_seq_acquire_images(KimiFastHandle* h, const uint32_t* ids, uint32_t n, uint64_t seed,
                                     float temp, float top_p, uint32_t max, uint32_t* sid, uint32_t* hit,
                                     const KimiVisionImage* images, uint32_t count) {
    if (valid_images(ids, n, images, count)) return -1;
    int32_t rc = kimi_fast_seq_acquire(h, ids, n, seed, temp, top_p, max, sid, hit);
    ((MockBatchHandle*)h)->cached_prefix_len = 0;
    return rc;
}

int32_t kimi_fast_seq_acquire_images_hashed(KimiFastHandle* h, const uint32_t* ids, uint32_t n, uint64_t seed,
                                            float temp, float top_p, uint32_t max, uint32_t* sid, uint32_t* hit,
                                            const KimiVisionImage* images, uint32_t count, const uint64_t (*hashes)[2]) {
    if (!hashes || count != 2 || !hashes[0][0] || hashes[0][0] == hashes[1][0]) return -1;
    return kimi_fast_seq_acquire_images(h, ids, n, seed, temp, top_p, max, sid, hit, images, count);
}

int32_t kimi_fast_single_images(KimiFastHandle* h, const uint32_t* ids, uint32_t n,
                                const KimiVisionImage* images, uint32_t count) {
    BatchSlot* slot = &((MockBatchHandle*)h)->slots[0];
    if (count && (slot->active || valid_images(ids, n, images, count))) return -1;
    slot->active = count != 0;
    return 0;
}
#endif

int32_t kimi_fast_wide_copy_histogram(KimiFastHandle* handle, uint64_t out[10]) {
    (void)handle;
    for (unsigned i = 0; i < 10; ++i) out[i] = 100 + i;
    return 0;
}

int32_t kimi_fast_decode_dynk_histogram(KimiFastHandle* handle, uint64_t out[6]) {
    (void)handle;
    for (unsigned i = 0; i < 6; ++i) out[i] = 10 + i;
    return 0;
}

int32_t kimi_fast_batch_step(
    KimiFastHandle* handle,
    const uint32_t* active_seqs,
    uint32_t n_active,
    KimiBatchSeqResult* out_results)
{
    MockBatchHandle* h = (MockBatchHandle*)handle;
    if (!h || !active_seqs || !out_results || n_active == 0u || n_active > KIMI_BATCH_MAX_CONCURRENCY) {
        return KIMI_BATCH_ERR_INVALID_ARG;
    }
    if (n_active > h->max_observed_c) h->max_observed_c = n_active;

    // Simulate GPU step latency.
    struct timespec ts = { 0, 4000000L };
    nanosleep(&ts, NULL);

    for (uint32_t i = 0; i < n_active; i++) {
        uint32_t sid = active_seqs[i];
        KimiBatchSeqResult* res = &out_results[i];
        memset(res, 0, sizeof(*res));
        res->seq_id = sid;
        res->graph_stats[KIMI_BATCH_GSTAT_C1_CAPTURES]    = 3u;
        res->graph_stats[KIMI_BATCH_GSTAT_C1_REPLAYS]     = 97u;
        res->graph_stats[KIMI_BATCH_GSTAT_BATCH_CAPTURES] = 2u;
        res->graph_stats[KIMI_BATCH_GSTAT_BATCH_REPLAYS]  = 41u;
        if (sid >= KIMI_BATCH_MAX_CONCURRENCY || !h->slots[sid].active) {
            res->status = KIMI_BATCH_ERR_NOT_FOUND;
            continue;
        }
        BatchSlot* s = &h->slots[sid];
        if (s->prefix_hit > 0u) res->flags |= KIMI_BATCH_RES_PREFIX_HIT;

#ifdef MOCK_BATCH_CONTROL_FD
        // Keep the first concurrent request live until all eight have been submitted.
        if (s->seed >= 1000 && s->seed < 1008 && !h->batch_started) {
            char start;
            if (read(h->control_fd, &start, 1) != 1 || start != 'S') return KIMI_BATCH_ERR_INVALID_ARG;
            h->batch_started = 1;
        }

        // Stall the cancellation request after its first two tokens so it stays live until
        // the client disconnects.
        if (s->seed == 2000 && s->cursor > 0u) {
            if (!h->cancel_started) {
                if (write(h->control_fd, "A", 1) != 1) return KIMI_BATCH_ERR_INVALID_ARG;
                h->cancel_started = 1;
            }
            res->status = KIMI_BATCH_OK;
            continue;
        }
#endif
        if (s->prefill_rem > 0u) {
            s->prefill_rem--;
            res->flags |= KIMI_BATCH_RES_PREFILLING;
            res->num_tokens = 0u;
            res->status = KIMI_BATCH_OK;
            s->last_lp_count = 0u;
            continue;
        }

        // Vary the content token deterministically with (seed, temp).
        uint32_t n = 0u;
        s->last_lp_count = 0u;
        while (n < STEP_WIDTH && s->cursor < SCRIPT_LEN) {
            uint32_t tok = SCRIPT[s->cursor];
            if (s->cursor == 7u && s->temp > 0.0f && (s->seed & 1ull) == 1ull) {
                tok = 15u; // "Hi" instead of "Hello" for odd seed under stochastic sampling
            }
            if (s->top_logprobs > 0u) {
                KimiTokenLogprob* rec = &s->last_lps[n];
                memset(rec, 0, sizeof(*rec));
                uint32_t k = (s->top_logprobs > KIMI_MAX_TOP_LOGPROBS) ? KIMI_MAX_TOP_LOGPROBS : s->top_logprobs;
                rec->token_id = tok;
                rec->logprob  = -0.05f - 0.01f * (float)s->cursor;
                rec->top_k    = k;
                rec->top_token_ids[0] = tok;
                rec->top_logprobs[0]  = rec->logprob;
                uint32_t cand = 20u;
                for (uint32_t j = 1u; j < k; j++) {
                    if (cand == tok) cand++;
                    rec->top_token_ids[j] = cand++;
                    rec->top_logprobs[j]  = rec->logprob - 0.25f * (float)j;
                }
                s->last_lp_count++;
            }
            s->cursor++;
            res->tokens[n++] = tok;
        }
        res->num_tokens            = n;
        res->drafted_tokens        = 2u;
        res->accepted_draft_tokens = (n > 1u) ? (n - 1u) : 0u;
        res->kv_pos                = s->cursor;
        if (s->cursor >= SCRIPT_LEN) {
            res->flags |= KIMI_BATCH_RES_FINISHED;
        }
        res->status = KIMI_BATCH_OK;
    }
    write_stats(h);
    return KIMI_BATCH_OK;
}

int32_t kimi_fast_batch_step_wide_stops(KimiFastHandle* handle, const uint32_t* ids, uint32_t n,
                                       KimiBatchSeqResult* out, uint32_t (*tail)[KIMI_BATCH_TAIL_TOKENS],
                                       const uint32_t* stops, uint32_t n_stops) {
    (void)tail;
    if (n == 1 && n_stops) ((MockBatchHandle*)handle)->first_stop = stops[0];
    return kimi_fast_batch_step(handle, ids, n, out);
}

int32_t kimi_fast_seq_release(KimiFastHandle* handle, uint32_t seq_id) {
    MockBatchHandle* h = (MockBatchHandle*)handle;
    if (!h || seq_id >= KIMI_BATCH_MAX_CONCURRENCY) return KIMI_BATCH_ERR_INVALID_ARG;
    if (!h->slots[seq_id].active) return KIMI_BATCH_ERR_NOT_FOUND;
    h->slots[seq_id].active = 0;
    h->total_releases++;
    write_stats(h);
#ifdef MOCK_BATCH_CONTROL_FD
    if (h->slots[seq_id].seed == 2000 && write(h->control_fd, "R", 1) != 1) {
        return KIMI_BATCH_ERR_INVALID_ARG;
    }
#endif
    return KIMI_BATCH_OK;
}

int32_t kimi_fast_seq_set_logprobs(KimiFastHandle* handle, uint32_t seq_id, uint32_t top_logprobs) {
    MockBatchHandle* h = (MockBatchHandle*)handle;
    if (!h || top_logprobs > KIMI_MAX_TOP_LOGPROBS) return KIMI_BATCH_ERR_INVALID_ARG;
    if (seq_id >= KIMI_BATCH_MAX_CONCURRENCY || !h->slots[seq_id].active) return KIMI_BATCH_ERR_NOT_FOUND;
    h->slots[seq_id].top_logprobs = top_logprobs;
    h->slots[seq_id].last_lp_count = 0u;
    return KIMI_BATCH_OK;
}

int32_t kimi_fast_seq_step_logprobs(
    KimiFastHandle* handle, uint32_t seq_id, KimiTokenLogprob* out_logprobs,
    uint32_t max_tokens, uint32_t* out_count)
{
    MockBatchHandle* h = (MockBatchHandle*)handle;
    if (!h || !out_count || (max_tokens > 0u && !out_logprobs)) return KIMI_BATCH_ERR_INVALID_ARG;
    if (seq_id >= KIMI_BATCH_MAX_CONCURRENCY || !h->slots[seq_id].active) return KIMI_BATCH_ERR_NOT_FOUND;
    uint32_t n = h->slots[seq_id].last_lp_count;
    if (n > max_tokens) n = max_tokens;
    if (n > 0u) memcpy(out_logprobs, h->slots[seq_id].last_lps, (size_t)n * sizeof(KimiTokenLogprob));
    *out_count = n;
    return KIMI_BATCH_OK;
}
"#;

const DEFAULT_BATCH_REPLY: &[u32] = &[10, 1, 11, 2, 0, 12, 2, 13, 14, 1, 12, 2, 3];

fn build_mock_batch_lib(dir: &Path) -> PathBuf {
    compile_mock_batch_lib(dir, DEFAULT_BATCH_REPLY, 2)
}

fn compile_mock_batch_lib(dir: &Path, reply: &[u32], step_width: u32) -> PathBuf {
    compile_batch_mode(dir, reply, step_width, false, false, None)
}

fn compile_batch_mode(
    dir: &Path,
    reply: &[u32],
    step_width: u32,
    vision: bool,
    single: bool,
    control_fd: Option<RawFd>,
) -> PathBuf {
    let c_path = dir.join("mock_kimi_batch.c");
    std::fs::write(&c_path, MOCK_BATCH_C_SRC).expect("write mock_kimi_batch.c");

    #[cfg(target_os = "macos")]
    let (lib_name, shared_flag) = ("libmock_kimi_batch.dylib", "-dynamiclib");
    #[cfg(not(target_os = "macos"))]
    let (lib_name, shared_flag) = ("libmock_kimi_batch.so", "-shared");

    let include_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("repo root")
        .join("include");
    let lib_path = dir.join(lib_name);
    let tokens = reply.iter().map(u32::to_string).collect::<Vec<_>>().join(",");
    let mut cc = Command::new("cc");
    if let Some(fd) = control_fd {
        cc.arg(format!("-DMOCK_BATCH_CONTROL_FD={fd}"));
    }
    let status = cc
        .arg(format!("-DKIMI_VISION={}", u8::from(vision)))
        .arg(format!("-DMOCK_SINGLE_IMAGE={}", u8::from(single)))
        .arg(format!("-DREPLY_TOKENS={tokens}"))
        .arg(format!("-DSTEP_WIDTH={step_width}"))
        .args([
            "-std=c17",
            "-Wall",
            "-Wextra",
            "-Werror",
            shared_flag,
            "-fPIC",
            "-O2",
            "-I",
        ])
        .arg(&include_dir)
        .arg("-o")
        .arg(&lib_path)
        .arg(&c_path)
        .status()
        .expect("invoke C17 compiler");
    assert!(
        status.success(),
        "failed to compile C17 mock_kimi_batch against include/kimi_fast_batch.h"
    );
    lib_path
}

fn parse_stat(text: &str, key: &str) -> u32 {
    text.lines()
        .find_map(|l| l.strip_prefix(&format!("{key}=")))
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or_else(|| panic!("missing or invalid {key} in mock stats:\n{text}"))
}

async fn expect_mock_event(control: &mut tokio::net::UnixStream, expected: u8) {
    let mut event = [0];
    let mut buf = ReadBuf::new(&mut event);
    let read = poll_fn(|cx| Pin::new(&mut *control).poll_read(cx, &mut buf));
    tokio::time::timeout(Duration::from_secs(30), read)
        .await
        .unwrap_or_else(|_| panic!("mock did not send event {}", char::from(expected)))
        .unwrap();
    assert_eq!(buf.filled(), &[expected]);
}

fn mock_batch_tokenizer() -> KimiTokenizer {
    let mut tok_json = json!({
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
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
        "model": {
            "type": "WordLevel",
            "unk_token": "<unk>",
            "vocab": {
                "<|open|>": 0,
                "<|close|>": 1,
                "<|sep|>": 2,
                "<|end_of_msg|>": 3,
                "<unk>": 4,
                "plan": 10,
                "think": 11,
                "response": 12,
                "Hello": 13,
                "!": 14,
                "Hi": 15,
                "message": 16,
                "<": 17,
                "x": 18
            }
        }
    });
    for (id, name) in [(163602, "<|media_begin|>"), (163603, "<|media_content|>"),
                       (163604, "<|media_end|>"), (163605, "<|media_pad|>")] {
        tok_json["model"]["vocab"][name] = json!(id);
        tok_json["added_tokens"].as_array_mut().unwrap().push(json!({
            "id": id, "content": name, "single_word": false, "lstrip": false,
            "rstrip": false, "normalized": false, "special": true
        }));
    }
    let vocab = tok_json["model"]["vocab"].as_object_mut().unwrap();
    for i in 0..20u32 {
        vocab.insert(format!("t{i}"), json!(20 + i));
    }
    KimiTokenizer::from_bytes(&serde_json::to_vec(&tok_json).unwrap()).unwrap()
}

fn usage_test_state(lib: KimiFastLib, model: &Path, tokenizer: KimiTokenizer) -> Arc<AppState> {
    let engine = FastEngine::open(
        lib,
        &InitParams {
            rank: 0,
            world_size: 1,
            max_context: 2048,
            max_batch_rows: 16,
            enable_ec_mxfp8: false,
            enable_dspark: false,
            enable_l2_prefetch: false,
            pack_path: model,
            rdma_devs: "",
            peers: "",
            spec_len: 1,
            tree_budget: None,
        },
    )
    .unwrap();
    Arc::new(AppState::new("kimi".into(), 2048, 2048, engine, tokenizer))
}

#[derive(Debug, Default, PartialEq)]
struct UsageReply {
    completion: usize,
    finish: String,
    content: String,
    reasoning: String,
    entries: Vec<Value>,
}

const USAGE_QUESTION: &str = "Reply with just the word hello.";

async fn usage_reply(
    state: &Arc<AppState>,
    cap: usize,
    stream: bool,
    stop: Option<&str>,
) -> UsageReply {
    let req = json!({
        "messages": [{"role": "user", "content": USAGE_QUESTION}], "enable_thinking": false,
        "temperature": 0, "max_tokens": cap, "logprobs": true, "top_logprobs": 1,
        "stream": stream, "stream_options": {"include_usage": true}, "stop": stop
    });
    let (status, body) = read_body(
        dispatch(
            Method::POST,
            "/v1/chat/completions",
            &serde_json::to_vec(&req).unwrap(),
            state.clone(),
        )
        .await,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    parse_usage_reply(&body, stream)
}

fn parse_usage_reply(body: &str, stream: bool) -> UsageReply {
    let frames: Vec<Value> = if stream {
        let mut frames: Vec<_> = body
            .lines()
            .filter_map(|s| s.strip_prefix("data: "))
            .collect();
        assert_eq!(frames.pop(), Some("[DONE]"));
        frames
            .into_iter()
            .map(|s| serde_json::from_str(s).unwrap())
            .collect()
    } else {
        vec![serde_json::from_str(body).unwrap()]
    };
    let mut reply = UsageReply::default();
    let usage = &frames.last().unwrap()["usage"];
    reply.completion = usage["completion_tokens"].as_u64().unwrap() as usize;
    assert_eq!(
        usage["total_tokens"].as_u64().unwrap(),
        usage["prompt_tokens"].as_u64().unwrap() + reply.completion as u64
    );
    for frame in frames {
        let choice = &frame["choices"][0];
        if let Some(reason) = choice["finish_reason"].as_str() {
            reply.finish = reason.to_owned();
        }
        let message = &choice[if stream { "delta" } else { "message" }];
        reply.reasoning.push_str(message["reasoning_content"].as_str().unwrap_or_default());
        reply
            .content
            .push_str(message["content"].as_str().unwrap_or_default());
        if let Some(entries) = choice["logprobs"]["content"].as_array() {
            reply.entries.extend_from_slice(entries);
        }
    }
    reply
}

#[tokio::test]
async fn thinking_disabled_replays_captured_preamble_in_json_and_sse() {
    // One Unicode scalar per mock token splits both transition markers across SSE updates.
    let raw = include_str!("fixtures/vision/corners_700x1400_reply.txt");
    let (reasoning, answer) = raw.split_once("<|close|>think<|sep|><|open|>response<|sep|>").unwrap();
    let mut vocab = serde_json::Map::from_iter([("<unk>".to_owned(), json!(0))]);
    let ids: Vec<_> = raw.chars().map(|ch| {
        let next = vocab.len() as u32;
        vocab.entry(ch.to_string()).or_insert(json!(next)).as_u64().unwrap() as u32
    }).collect();
    let tokenizer = KimiTokenizer::from_bytes(&serde_json::to_vec(&json!({
        "version": "1.0", "model": {"type":"WordLevel", "unk_token":"<unk>", "vocab":vocab},
        "decoder": {"type":"Fuse"}
    })).unwrap()).unwrap();
    let tmp = std::env::temp_dir().join(format!("kimi_implicit_think_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let path = compile_mock_batch_lib(&tmp, &ids, 3);
    let state = usage_test_state(KimiFastLib::load(Some(&path)).unwrap(), &tmp, tokenizer);
    let json = usage_reply(&state, ids.len(), false, None).await;
    assert_eq!(json.reasoning, reasoning);
    assert_eq!(json.content, answer);
    assert_eq!(json.entries.len(), answer.chars().count());

    let sse = usage_reply(&state, ids.len(), true, None).await;
    assert!(sse.reasoning.is_empty());
    assert_eq!(sse.content, format!("{reasoning}{answer}"));
    assert_eq!(sse.entries.len(), sse.content.chars().count());
    drop(state);
    std::fs::remove_dir_all(tmp).unwrap();
}

#[tokio::test]
async fn chat_usage_xtml_boundaries() {
    let tmp = std::env::temp_dir().join(format!("kimi_usage_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let tokenizer = mock_batch_tokenizer();
    let visible = [13, 14, 13, 14, 13, 14, 13, 14, 13];
    let mut tokens = visible.to_vec();
    tokens.extend(
        tokenizer
            .encode("<|close|>response<|sep|><|close|>message<|sep|>")
            .unwrap(),
    );
    assert_eq!(tokens.len(), 15);
    tokens.extend_from_slice(&[tokenizer.stop_ids()[0], 15]); // EOS and another accepted row in one step
    let path = compile_mock_batch_lib(&tmp, &tokens, 3);
    let state = usage_test_state(KimiFastLib::load(Some(&path)).unwrap(), &tmp, tokenizer);
    for (cap, used, finish) in [
        (8, 8, "length"),
        (9, 9, "length"),
        (12, 12, "length"),
        (32, 15, "stop"),
    ] {
        let content_ids = &visible[..cap.min(visible.len())];
        for stream in [false, true] {
            let reply = usage_reply(&state, cap, stream, None).await;
            assert_eq!((reply.completion, reply.finish.as_str()), (used, finish));
            assert_eq!(reply.content, state.tokenizer.decode_raw(content_ids));
            assert_eq!(reply.entries.len(), content_ids.len());
            for (i, (entry, &id)) in reply.entries.iter().zip(content_ids).enumerate() {
                let (piece, bytes) = state.tokenizer.token_piece_and_bytes(id);
                assert_eq!(entry["token"], piece);
                assert_eq!(entry["bytes"], json!(bytes));
                let score = -0.05_f32 - 0.01 * i as f32;
                assert!((entry["logprob"].as_f64().unwrap() as f32 - score).abs() < 1e-6);
            }
        }
    }
    let stats = std::fs::read_to_string(tmp.join("batch_stats.txt")).unwrap();
    assert_eq!(parse_stat(&stats, "first_stop"), state.tokenizer.stop_ids()[0]);
    drop(state);
    std::fs::remove_dir_all(tmp).unwrap();
}

#[tokio::test]
async fn chat_usage_stop_in_buffered_content() {
    let tmp = std::env::temp_dir().join(format!("kimi_usage_stop_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let path = compile_mock_batch_lib(&tmp, &[17, 18, 15], 3);
    let state = usage_test_state(
        KimiFastLib::load(Some(&path)).unwrap(),
        &tmp,
        mock_batch_tokenizer(),
    );
    for (stop, visible) in [("x", "<"), ("<", "")] {
        for stream in [false, true] {
            let reply = usage_reply(&state, 8, stream, Some(stop)).await;
            assert_eq!(reply.completion, 2);
            assert_eq!(reply.finish, "stop");
            assert_eq!(reply.content, visible);
            let tokens: Vec<_> = reply.entries.iter()
                .map(|lp| lp["token"].as_str().unwrap())
                .collect();
            if visible.is_empty() {
                assert!(tokens.is_empty());
            } else {
                assert_eq!(tokens, ["<"]);
                assert_eq!(reply.entries[0]["bytes"], json!([60]));
            }
        }
    }
    drop(state);
    std::fs::remove_dir_all(tmp).unwrap();
}

// Read the target's IDs without a tokenizer stop list so the first EOS position is an
// independent reference for HTTP usage, including when a step also returns later rows.
async fn raw_usage_steps(state: &AppState, cap: usize) -> Vec<(Vec<u32>, u64)> {
    use kimi_serve::chat::{ChatMessage, RenderOptions, render_kimi_k3};
    use kimi_serve::ffi::{BatchEvent, BatchGenParams};
    let prompt = render_kimi_k3(
        &[ChatMessage::text("user", USAGE_QUESTION)],
        &RenderOptions {
            think: Some(false),
            ..Default::default()
        },
    )
    .unwrap();
    let mut rx = state
        .engine
        .submit_batch(
            BatchGenParams {
                prompt: state.tokenizer.encode(&prompt.text).unwrap(),
                max_tokens: cap,
                stop_ids: vec![],
                seed: 0,
                temperature: 0.0,
                top_p: 1.0,
                top_logprobs: Some(1),
            },
            Default::default(),
        )
        .unwrap();
    let mut steps = Vec::new();
    while let Some(event) = rx.recv().await {
        match event {
            BatchEvent::Tokens { tokens, accepted, .. } => steps.push((tokens, accepted)),
            BatchEvent::Done { generated, .. } => {
                assert_eq!(generated, cap);
                return steps;
            }
            BatchEvent::Error(e) => panic!("{e}"),
            BatchEvent::Admitted { .. } => {}
        }
    }
    panic!("raw reference stream closed before Done");
}

// Rank zero owns only the first vocabulary shard. Replay the terminal verify with the
// tokenizer under test so the EOS and the accepted rows on either side are reproducible.
async fn replay_terminal_step(tokenizer: KimiTokenizer) {
    let [visible, eos, trailing] = ["!", "<|end_of_msg|>", "Hello"].map(|s| {
        let ids = tokenizer.encode(s).unwrap();
        assert_eq!(ids.len(), 1, "{s}");
        ids[0]
    });
    let rows = [visible, eos, trailing];
    assert_eq!(rows.iter().position(|id| tokenizer.stop_ids().contains(id)), Some(1));
    let tmp = std::env::temp_dir().join(format!("kimi_usage_terminal_{}_{eos}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let path = compile_mock_batch_lib(&tmp, &rows, 3);
    let state = usage_test_state(KimiFastLib::load(Some(&path)).unwrap(), &tmp, tokenizer);
    assert_eq!(raw_usage_steps(&state, 3).await, [(rows.to_vec(), 2)]);
    for stream in [false, true] {
        let reply = usage_reply(&state, 8, stream, None).await;
        assert_eq!((reply.completion, reply.finish.as_str()), (1, "stop"));
        assert_eq!(reply.content, "!");
        assert_eq!(reply.entries.len(), 1);
        assert_eq!(reply.entries[0]["token"], "!");
    }
    drop(state);
    std::fs::remove_dir_all(tmp).unwrap();
}

#[tokio::test]
async fn chat_usage_speculative_eos() {
    replay_terminal_step(mock_batch_tokenizer()).await;
}

#[tokio::test]
#[ignore = "requires a single GPU, libkimi_fast.so and model weights"]
async fn chat_usage_single_gpu() {
    let model = PathBuf::from(std::env::var_os("KIMI_FAST_MODEL").unwrap());
    let tokenizer = KimiTokenizer::open_dir(&model).unwrap();
    let close_tags = ["message", "response"].map(|tag| {
        let ids = tokenizer.encode(&format!("<|close|>{tag}<|sep|>")).unwrap();
        assert_eq!(ids.len(), 3);
        ids
    });
    let library = PathBuf::from(std::env::var_os("KIMI_FAST_LIB").expect("set KIMI_FAST_LIB"));
    let lib = KimiFastLib::load(Some(&library)).unwrap();
    replay_terminal_step(KimiTokenizer::open_dir(&model).unwrap()).await;
    let state = usage_test_state(lib, &model, tokenizer);
    for cap in [9, 12, 32] {
        let steps = raw_usage_steps(&state, cap).await;
        let ids: Vec<_> = steps.into_iter().flat_map(|(tokens, _)| tokens).collect();
        assert_eq!(ids.len(), cap);
        let end = ids
            .iter()
            .position(|t| state.tokenizer.stop_ids().contains(t));
        let used = end.unwrap_or(cap);
        let raw = state.tokenizer.decode_raw(&ids[..used]);
        let (reasoning, content, calls) = kimi_serve::parser::parse_full(&raw, false);
        let mut plain_ids = &ids[..used];
        for tag in &close_tags {
            plain_ids = plain_ids.strip_suffix(tag.as_slice()).unwrap_or(plain_ids);
        }
        let reference = usage_reply(&state, cap, false, None).await;
        assert_eq!(reference.completion, used);
        assert_eq!(reference.content, content);
        assert!(
            reasoning.is_empty() && calls.is_empty() && !content.is_empty(),
            "expected a plain reply: {raw:?}"
        );
        assert_eq!(state.tokenizer.decode_raw(plain_ids), content, "unexpected markup: {raw:?}");
        assert_eq!(reference.finish, if end.is_some() { "stop" } else { "length" });
        assert_eq!(reference.entries.len(), plain_ids.len());
        for (entry, &id) in reference.entries.iter().zip(plain_ids) {
            let (piece, bytes) = state.tokenizer.token_piece_and_bytes(id);
            assert_eq!(entry["token"], piece);
            assert_eq!(entry["bytes"], json!(bytes));
        }
        let mut medians = [0; 2];
        for stream in [false, true] {
            let mut timings = Vec::new();
            for run in 0..18 {
                let start = std::time::Instant::now();
                let reply = usage_reply(&state, cap, stream, None).await;
                let elapsed = start.elapsed().as_micros();
                assert_eq!(reply, reference);
                if run >= 3 {
                    timings.push(elapsed);
                }
            }
            timings.sort_unstable();
            medians[usize::from(stream)] = timings[7];
        }
        println!(
            "cap={cap} completion={used} content_logprobs={} json_us={} sse_us={}",
            reference.entries.len(),
            medians[0],
            medians[1]
        );
    }
}

// /v1/models with configured=2_097_152 and engine=1_048_576 reports 1_048_576.
async fn assert_models_len_capped_by_engine(tmp: &Path, lib_path: &Path) {
    let model_hi = tmp.join("larger_model");
    std::fs::create_dir_all(&model_hi).unwrap();
    let lib_hi = KimiFastLib::load(Some(lib_path)).unwrap();
    let engine_hi = FastEngine::open(
        lib_hi,
        &InitParams {
            rank: 0,
            world_size: 1,
            max_context: 4_194_304,
            max_batch_rows: 1536,
            enable_ec_mxfp8: false,
            enable_dspark: true,
            enable_l2_prefetch: true,
            pack_path: &model_hi,
            rdma_devs: "",
            peers: "",
            spec_len: 4,
            tree_budget: Some(4),
        },
    )
    .unwrap();
    let state_hi = Arc::new(AppState::new(
        "kimi-k3.1-pro".into(),
        2_097_152,
        4_194_304,
        engine_hi,
        mock_batch_tokenizer(),
    ));
    let (st_hi, models_hi_body) =
        read_body(dispatch(Method::GET, "/v1/models", b"", state_hi).await).await;
    assert_eq!(st_hi, StatusCode::OK);
    let models_hi_json: Value = serde_json::from_str(&models_hi_body).unwrap();
    assert_eq!(models_hi_json["data"][0]["max_model_len"], 1_048_576);
}

// Signals `submitted` once the request waits at the paused mock engine, then reads the response.
async fn submit_and_read(
    payload: Vec<u8>,
    st: Arc<AppState>,
    streaming: bool,
    submitted: tokio::sync::oneshot::Sender<()>,
) -> (StatusCode, String) {
    let request = dispatch(Method::POST, "/v1/chat/completions", &payload, st);
    tokio::pin!(request);
    if streaming {
        let resp = request.await;
        let status = resp.status();
        let mut body = resp.into_body();
        // On this current-thread runtime the producer submits the request before the
        // consumer can read the initial role frame.
        let role = body.frame().await.unwrap().unwrap().into_data().unwrap();
        submitted.send(()).unwrap();
        let rest = body.collect().await.unwrap().to_bytes();
        (status, String::from_utf8([role, rest].concat()).unwrap())
    } else {
        // The first poll queues the request and waits for the paused engine.
        poll_fn(|cx| {
            assert!(request.as_mut().poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;
        submitted.send(()).unwrap();
        read_body(request.await).await
    }
}

#[tokio::test(flavor = "current_thread")]
async fn continuous_batching_c8_prefix_cache_stochastic_and_cancellation() {
    let tmp = std::env::temp_dir().join(format!("kimi_serve_batch_test_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let (control, worker_control) = UnixStream::pair().unwrap();
    control.set_nonblocking(true).unwrap();
    let lib_path = compile_batch_mode(
        &tmp,
        DEFAULT_BATCH_REPLY,
        2,
        false,
        false,
        Some(worker_control.as_raw_fd()),
    );

    let lib = KimiFastLib::load(Some(&lib_path)).unwrap();
    let engine = FastEngine::open(
        lib,
        &InitParams {
            rank: 0,
            world_size: 1,
            max_context: 262_144, // Intentionally smaller than native caps (1,048,576) to verify caps sync!
            max_batch_rows: 1536,
            enable_ec_mxfp8: false,
            enable_dspark: true,
            enable_l2_prefetch: true,
            pack_path: &tmp,
            rdma_devs: "",
            peers: "",
            spec_len: 4,
            tree_budget: Some(4),
        },
    )
    .unwrap();

    assert!(
        engine.supports_batching(),
        "expected dynamic dlsym batched mode"
    );
    assert_eq!(engine.caps.max_concurrency, 16);
    assert_eq!(engine.caps.max_context_tokens, 1_048_576);
    assert_eq!(engine.caps.kv_pool_tokens, 4_194_304);
    assert!(engine.caps.supports_t_gt_0);
    assert!(engine.caps.supports_prefix_cache);
    assert!(engine.caps.supports_logprobs);

    let state = Arc::new(AppState::new(
        "kimi-k3.1-pro".into(),
        262_144,
        4_194_304,
        engine,
        mock_batch_tokenizer(),
    ));
    // Close the control socket before joining the engine worker if the test unwinds.
    let mut control = tokio::net::UnixStream::from_std(control).unwrap();

    // 1. Verify /v1/models enforces min(configured_max_model_len, engine_reported_max_context):
    //    configured=262_144, engine=1_048_576 -> 262_144
    let (st, models_body) =
        read_body(dispatch(Method::GET, "/v1/models", b"", state.clone()).await).await;
    assert_eq!(st, StatusCode::OK);
    let models_json: Value = serde_json::from_str(&models_body).unwrap();
    assert_eq!(models_json["data"][0]["max_model_len"], 262_144);

    //    configured=2_097_152, engine=1_048_576 -> 1_048_576
    assert_models_len_capped_by_engine(&tmp, &lib_path).await;

    // 2. Priming request populates the Radix Prefix Cache with a >=256-token shared system prefix!
    let shared_sys = vec!["Hi"; 270].join(" ");
    let prime_req = serde_json::to_vec(&json!({
        "model": "kimi-k3.1-pro",
        "messages": [
            {"role": "system", "content": shared_sys},
            {"role": "user", "content": "Hello"}
        ],
        "max_tokens": 32,
        "temperature": 0.7,
        "top_p": 1.0,
        "seed": 100
    }))
    .unwrap();
    let (st_prime, prime_body) = read_body(
        dispatch(
            Method::POST,
            "/v1/chat/completions",
            &prime_req,
            state.clone(),
        )
        .await,
    )
    .await;
    assert_eq!(
        st_prime,
        StatusCode::OK,
        "T>0 must succeed when supports_t_gt_0=1"
    );
    let prime_json: Value = serde_json::from_str(&prime_body).unwrap();
    assert_eq!(prime_json["choices"][0]["message"]["content"], "Hello!");
    assert!(prime_json["choices"][0].get("logprobs").is_none());
    assert_eq!(
        prime_json["choices"][0]["message"]["reasoning_content"],
        "plan"
    );
    assert!(
        prime_json["usage"]["step_stats"]["steps"]
            .as_u64()
            .unwrap_or(0)
            > 0,
        "expected per-request usage.step_stats for speedbench load/longctx: {prime_json}"
    );

    // Verify (seed, temp) genuinely affects stochastic output & top_k=1 forces greedy parity!
    let odd_seed_req = serde_json::to_vec(&json!({
        "model": "kimi-k3.1-pro",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 32,
        "temperature": 0.7,
        "top_p": 1.0,
        "seed": 101
    }))
    .unwrap();
    let (st_odd, odd_body) = read_body(
        dispatch(
            Method::POST,
            "/v1/chat/completions",
            &odd_seed_req,
            state.clone(),
        )
        .await,
    )
    .await;
    assert_eq!(st_odd, StatusCode::OK);
    let odd_json: Value = serde_json::from_str(&odd_body).unwrap();
    assert_eq!(odd_json["choices"][0]["message"]["content"], "Hi!");

    let top_k1_req = serde_json::to_vec(&json!({
        "model": "kimi-k3.1-pro",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 32,
        "temperature": 0.7,
        "top_k": 1,
        "seed": 101
    }))
    .unwrap();
    let (st_tk1, tk1_body) = read_body(
        dispatch(
            Method::POST,
            "/v1/chat/completions",
            &top_k1_req,
            state.clone(),
        )
        .await,
    )
    .await;
    assert_eq!(st_tk1, StatusCode::OK);
    let tk1_json: Value = serde_json::from_str(&tk1_body).unwrap();
    assert_eq!(
        tk1_json["choices"][0]["message"]["content"], "Hello!",
        "top_k=1 must map to greedy decoding regardless of temperature/seed"
    );

    // Invalid negative, f32-overflow, and f32-underflow sampling parameters rejected with 400!
    for bad_payload in [
        json!({"messages": [{"role": "user", "content": "Hi"}], "temperature": -0.2}),
        json!({"messages": [{"role": "user", "content": "Hi"}], "temperature": 1.0e300}),
        json!({"messages": [{"role": "user", "content": "Hi"}], "temperature": 1.0e-50}),
        json!({"messages": [{"role": "user", "content": "Hi"}], "top_p": 1.0e-50}),
        json!({"messages": [{"role": "user", "content": "Hi"}], "temperature": 0.7, "top_p": 0.9}),
        json!({"messages": [{"role": "user", "content": "Hi"}], "top_logprobs": 5}),
        json!({"messages": [{"role": "user", "content": "Hi"}], "logprobs": false, "top_logprobs": 5}),
        json!({"messages": [{"role": "user", "content": "Hi"}], "logprobs": true, "top_logprobs": -1}),
        json!({"messages": [{"role": "user", "content": "Hi"}], "logprobs": true, "top_logprobs": 21}),
    ] {
        let bytes = serde_json::to_vec(&bad_payload).unwrap();
        let (st_bad, _) =
            read_body(dispatch(Method::POST, "/v1/chat/completions", &bytes, state.clone()).await)
                .await;
        assert_eq!(
            st_bad,
            StatusCode::BAD_REQUEST,
            "expected 400 for {bad_payload}"
        );
    }

    // Verify stop-string cutting mid-speculative-step charges exact completion_tokens (9, not 10)
    // identically across both non-streaming and SSE streaming!
    for streaming in [false, true] {
        let stop_req = serde_json::to_vec(&json!({
            "model": "kimi-k3.1-pro",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 32,
            "stream": streaming,
            "stream_options": { "include_usage": true },
            "stop": ["!"]
        }))
        .unwrap();
        let (st_stop, stop_body) = read_body(
            dispatch(
                Method::POST,
                "/v1/chat/completions",
                &stop_req,
                state.clone(),
            )
            .await,
        )
        .await;
        assert_eq!(st_stop, StatusCode::OK);
        if streaming {
            let mut got_content = String::new();
            let mut got_comp = 0u64;
            for line in stop_body.lines() {
                if let Some(data) = line.strip_prefix("data: ")
                    && data != "[DONE]"
                {
                    let v: Value = serde_json::from_str(data).unwrap();
                    if let Some(c) = v["choices"][0]["delta"]["content"].as_str() {
                        got_content.push_str(c);
                    }
                    if let Some(ct) = v["usage"]["completion_tokens"].as_u64() {
                        got_comp = ct;
                    }
                }
            }
            assert_eq!(got_content, "Hello");
            assert_eq!(
                got_comp, 9,
                "streaming stop cut must not charge post-stop tokens in same step"
            );
        } else {
            let v: Value = serde_json::from_str(&stop_body).unwrap();
            assert_eq!(v["choices"][0]["message"]["content"], "Hello");
            assert_eq!(v["choices"][0]["finish_reason"], "stop");
            assert_eq!(
                v["usage"]["completion_tokens"], 9,
                "sync stop cut must not charge post-stop tokens in same step"
            );
        }
    }

    // 3. Fire C=8 CONCURRENT requests (4 streaming SSE + 4 non-streaming) sharing the cached prefix!
    let mut handles = Vec::new();
    let mut submissions = Vec::new();
    for i in 0..8usize {
        let st_c = state.clone();
        let streaming = i % 2 == 0;
        let expected_content = if i % 2 == 0 { "Hello!" } else { "Hi!" };
        let payload = serde_json::to_vec(&json!({
            "model": "kimi-k3.1-pro",
            "messages": [
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": if i % 2 == 0 { "Hi" } else { "Hello" }}
            ],
            "max_tokens": 32,
            "stream": streaming,
            "stream_options": { "include_usage": true },
            "temperature": 0.6,
            "top_p": 1.0,
            "seed": (1000 + i) as i64
        }))
        .unwrap();
        let (submitted, submission) = tokio::sync::oneshot::channel();
        submissions.push(submission);
        handles.push(tokio::spawn(async move {
            let (status, body) = submit_and_read(payload, st_c, streaming, submitted).await;
            (streaming, expected_content, status, body)
        }));
    }
    tokio::time::timeout(
        Duration::from_secs(30),
        futures_util::future::try_join_all(submissions),
    )
    .await
    .expect("concurrent requests did not reach submission")
    .unwrap();
    let written = poll_fn(|cx| Pin::new(&mut control).poll_write(cx, b"S"))
        .await
        .unwrap();
    assert_eq!(written, 1);

    for h in handles {
        let (streaming, expected_content, status, body) = h.await.unwrap();
        assert_eq!(status, StatusCode::OK);
        if streaming {
            assert!(body.ends_with("data: [DONE]\n\n"));
            let mut got_content = String::new();
            let mut got_reasoning = String::new();
            let mut got_cached = 0u64;
            for line in body.lines() {
                if let Some(data) = line.strip_prefix("data: ")
                    && data != "[DONE]"
                {
                    let v: Value = serde_json::from_str(data).unwrap();
                    if let Some(r) = v["choices"][0]["delta"]["reasoning_content"].as_str() {
                        got_reasoning.push_str(r);
                    }
                    if let Some(c) = v["choices"][0]["delta"]["content"].as_str() {
                        got_content.push_str(c);
                    }
                    if let Some(ct) = v["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64()
                    {
                        got_cached = ct;
                    }
                }
            }
            assert_eq!(got_reasoning, "plan");
            assert_eq!(got_content, expected_content);
            assert_eq!(
                got_cached, 256,
                "expected 256-token aligned prefix cache hit in SSE usage: {body}"
            );
        } else {
            let v: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(v["choices"][0]["message"]["content"], expected_content);
            assert_eq!(v["choices"][0]["finish_reason"], "stop");
            assert_eq!(
                v["usage"]["prompt_tokens_details"]["cached_tokens"]
                    .as_u64()
                    .unwrap_or(0),
                256,
                "expected 256-token aligned prefix cache hit in non-streaming usage: {v}"
            );
        }
    }

    // 4. Mid-stream SSE cancellation: read first frame then drop response body immediately!
    {
        let cancel_req = serde_json::to_vec(&json!({
            "model": "kimi-k3.1-pro",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 32,
            "stream": true,
            "seed": 2000,
        }))
        .unwrap();
        let resp = dispatch(
            Method::POST,
            "/v1/chat/completions",
            &cancel_req,
            state.clone(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let mut body = resp.into_body();
        // Wait for the mock to start generation, then disconnect and await slot release.
        let first = body.frame().await;
        assert!(first.is_some());
        expect_mock_event(&mut control, b'A').await;
        drop(body);
        expect_mock_event(&mut control, b'R').await;
    }

    // 5. Verify Prometheus /metrics reflects real 4M KV pool, C=16 concurrency, vllm:spec_decode_*,
    // and 256-aligned prefix hits for knapcio/speedbench --metrics, load, and longctx!
    let (st_m, metrics) =
        read_body(dispatch(Method::GET, "/metrics", b"", state.clone()).await).await;
    assert_eq!(st_m, StatusCode::OK);
    for needle in [
        "vllm:kv_cache_size_tokens 4194304",
        "vllm:spec_decode_num_drafts ",
        "vllm:spec_decode_num_drafts_total ",
        "vllm:spec_decode_num_draft_tokens ",
        "vllm:spec_decode_num_draft_tokens_total ",
        "vllm:spec_decode_num_accepted_tokens ",
        "vllm:spec_decode_num_accepted_tokens_total ",
        "vllm:prefix_cache_queries_total ",
        "vllm:prefix_cache_hits_total 8",
        "vllm:prompt_tokens_cached_total 2048",
        "vllm:generation_tokens_total ",
        "vllm:request_generation_tokens_count ",
        "tessera:batch_concurrency_max 16",
        "tessera:prefix_cache_hits_total 8",
        "tessera:prefix_cache_tokens_total 2048",
    ] {
        assert!(metrics.contains(needle), "missing {needle} in:\n{metrics}");
    }

    // 6. Inspect mock C17 engine telemetry: true concurrency C >= 4, T>0 forwarded, ZERO leaked slots!
    let stats_text = std::fs::read_to_string(tmp.join("batch_stats.txt")).unwrap();
    let max_c = parse_stat(&stats_text, "max_c");
    let live = parse_stat(&stats_text, "live");
    let acquires = parse_stat(&stats_text, "acquires");
    let releases = parse_stat(&stats_text, "releases");
    let prefix_hits = parse_stat(&stats_text, "prefix_hits");
    let stochastic = parse_stat(&stats_text, "stochastic");

    assert!(
        max_c >= 4,
        "expected true concurrent batching (max_c >= 4) across 8 requests, got:\n{stats_text}"
    );
    assert_eq!(live, 0, "leaked active sequence slots!\n{stats_text}");
    assert_eq!(
        acquires, releases,
        "every acquired sequence must be released!\n{stats_text}"
    );
    assert!(
        prefix_hits >= 8,
        "expected >= 8 prefix cache hits, got:\n{stats_text}"
    );
    assert!(
        stochastic >= 9,
        "expected T>0 stochastic acquires forwarded to engine, got:\n{stats_text}"
    );

    drop(state);
    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn batch_step_graph_cache_counters_reach_metrics() {
    let tmp = std::env::temp_dir().join(format!("kimi_serve_gstat_test_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let lib_path = build_mock_batch_lib(&tmp);
    let lib = KimiFastLib::load(Some(&lib_path)).unwrap();
    let engine = FastEngine::open(
        lib,
        &InitParams {
            rank: 0,
            world_size: 1,
            max_context: 262_144,
            max_batch_rows: 1536,
            enable_ec_mxfp8: false,
            enable_dspark: true,
            enable_l2_prefetch: true,
            pack_path: &tmp,
            rdma_devs: "",
            peers: "",
            spec_len: 4,
            tree_budget: Some(4),
        },
    )
    .unwrap();
    assert!(engine.supports_batching());
    let state = Arc::new(AppState::new(
        "kimi-k3.1-pro".into(),
        262_144,
        262_144,
        engine,
        mock_batch_tokenizer(),
    ));

    let req = serde_json::to_vec(&json!({
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 8
    }))
    .unwrap();
    let (st, _) =
        read_body(dispatch(Method::POST, "/v1/chat/completions", &req, state.clone()).await).await;
    assert_eq!(st, StatusCode::OK);

    // The mock reports graph_stats {3, 97, 2, 41} in every result.
    let (st_m, metrics) =
        read_body(dispatch(Method::GET, "/metrics", b"", state.clone()).await).await;
    assert_eq!(st_m, StatusCode::OK);
    for needle in [
        "# TYPE kimi_fast:wide_copy_bets_total counter",
        "kimi_fast:wide_copy_bets_total{rows=\"24\"} 100",
        "kimi_fast:wide_copy_bets_total{rows=\"64\"} 104",
        "kimi_fast:wide_copy_kept_tokens_total{rows=\"24\"} 105",
        "kimi_fast:wide_copy_kept_tokens_total{rows=\"64\"} 109",
        "# TYPE kimi_fast:dynk_sequence_steps_total counter",
        "kimi_fast:dynk_sequence_steps_total{pct=\"85\"} 10",
        "kimi_fast:dynk_sequence_steps_total{pct=\"75\"} 12",
        "kimi_fast:dynk_sequence_steps_total{pct=\"60\"} 15",
        "# TYPE kimi_fast:graph_captures_total counter",
        "kimi_fast:graph_captures_total{cache=\"c1\"} 3",
        "kimi_fast:graph_replays_total{cache=\"c1\"} 97",
        "kimi_fast:graph_captures_total{cache=\"batch\"} 2",
        "kimi_fast:graph_replays_total{cache=\"batch\"} 41",
    ] {
        assert!(metrics.contains(needle), "missing {needle} in:\n{metrics}");
    }
    drop(state);
    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn batch_and_single_stream_top_logprobs_parity() {
    let tmp = std::env::temp_dir().join(format!("kimi_serve_lp_test_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let lib_path = build_mock_batch_lib(&tmp);

    let lib = KimiFastLib::load(Some(&lib_path)).unwrap();
    let engine = FastEngine::open(
        lib,
        &InitParams {
            rank: 0,
            world_size: 1,
            max_context: 262_144,
            max_batch_rows: 1536,
            enable_ec_mxfp8: false,
            enable_dspark: true,
            enable_l2_prefetch: true,
            pack_path: &tmp,
            rdma_devs: "",
            peers: "",
            spec_len: 4,
            tree_budget: Some(4),
        },
    )
    .unwrap();
    let state = Arc::new(AppState::new(
        "kimi-k3.1-pro".into(),
        262_144,
        262_144,
        engine,
        mock_batch_tokenizer(),
    ));

    // 1. Default top_logprobs=5 when logprobs=true and top_logprobs omitted.
    let def_req = serde_json::to_vec(&json!({
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 32,
        "logprobs": true
    }))
    .unwrap();
    let (st_def, def_body) =
        read_body(dispatch(Method::POST, "/v1/chat/completions", &def_req, state.clone()).await)
            .await;
    assert_eq!(st_def, StatusCode::OK);
    let def_json: Value = serde_json::from_str(&def_body).unwrap();
    let def_content = def_json["choices"][0]["logprobs"]["content"].as_array().unwrap();
    assert_eq!(def_json["choices"][0]["message"]["reasoning_content"], "plan");
    assert_eq!(def_json["choices"][0]["message"]["content"], "Hello!");
    assert_eq!(def_content.len(), 2, "must emit only visible content tokens, got: {def_content:?}");
    assert_eq!(def_content[0]["token"], "Hello");
    assert_eq!(def_content[1]["token"], "!");
    for entry in def_content {
        assert_eq!(entry["top_logprobs"].as_array().unwrap().len(), 5);
    }

    // 2. top_logprobs=0 yields exact chosen token logprob + empty top_logprobs array.
    let k0_req = serde_json::to_vec(&json!({
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 32,
        "logprobs": true,
        "top_logprobs": 0
    }))
    .unwrap();
    let (st_k0, k0_body) =
        read_body(dispatch(Method::POST, "/v1/chat/completions", &k0_req, state.clone()).await)
            .await;
    assert_eq!(st_k0, StatusCode::OK);
    let k0_json: Value = serde_json::from_str(&k0_body).unwrap();
    let k0_content = k0_json["choices"][0]["logprobs"]["content"].as_array().unwrap();
    assert!(!k0_content.is_empty());
    assert!(k0_content[0]["logprob"].as_f64().unwrap().is_finite());
    assert_eq!(k0_content[0]["top_logprobs"].as_array().unwrap().len(), 0);

    // 3. top_logprobs=20 exact parity between non-streaming and SSE streaming (including mid-step stop cut!).
    for (stop_opt, exp_content, exp_tokens) in [
        (None, "Hello!", vec!["Hello", "!"]),
        (Some(json!(["!"])), "Hello", vec!["Hello"]),
    ] {
        let mut sync_obj = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 32,
            "logprobs": true,
            "top_logprobs": 20,
            "stream": false
        });
        let mut sse_obj = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 32,
            "logprobs": true,
            "top_logprobs": 20,
            "stream": true,
            "stream_options": { "include_usage": true }
        });
        if let Some(st_v) = stop_opt {
            sync_obj["stop"] = st_v.clone();
            sse_obj["stop"] = st_v;
        }
        let (st_s, sync_body) = read_body(
            dispatch(
                Method::POST,
                "/v1/chat/completions",
                &serde_json::to_vec(&sync_obj).unwrap(),
                state.clone(),
            )
            .await,
        )
        .await;
        assert_eq!(st_s, StatusCode::OK);
        let sync_json: Value = serde_json::from_str(&sync_body).unwrap();
        assert_eq!(sync_json["choices"][0]["message"]["content"], exp_content);
        let sync_lps = sync_json["choices"][0]["logprobs"]["content"]
            .as_array()
            .unwrap();
        let got_tokens: Vec<&str> = sync_lps
            .iter()
            .map(|item| item["token"].as_str().unwrap())
            .collect();
        assert_eq!(got_tokens, exp_tokens);
        for item in sync_lps {
            assert_eq!(item["top_logprobs"].as_array().unwrap().len(), 20);
            assert!(!item["bytes"].as_array().unwrap().is_empty());
        }

        let (st_sse, sse_body) = read_body(
            dispatch(
                Method::POST,
                "/v1/chat/completions",
                &serde_json::to_vec(&sse_obj).unwrap(),
                state.clone(),
            )
            .await,
        )
        .await;
        assert_eq!(st_sse, StatusCode::OK);
        let mut sse_lps = Vec::new();
        for line in sse_body.lines() {
            if let Some(data) = line.strip_prefix("data: ")
                && data != "[DONE]"
            {
                let v: Value = serde_json::from_str(data).unwrap();
                if let Some(arr) = v["choices"][0]["logprobs"]["content"].as_array() {
                    assert!(
                        v["choices"][0]["delta"]["content"].as_str().is_some(),
                        "SSE logprobs must attach only to visible content chunks: {v}"
                    );
                    sse_lps.extend(arr.iter().cloned());
                }
            }
        }
        assert_eq!(
            sse_lps, *sync_lps,
            "SSE choices[0].logprobs.content must match non-streaming 1:1"
        );
    }

    // 4. Single-stream logprobs symbols (`kimi_fast_set_top_logprobs` / `kimi_fast_get_step_logprobs`),
    //    plus zero-overhead skip when disabled and strict C17 compilation against `kimi_fast.h`.
    let single_src = r#"
#include "kimi_fast.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint32_t cursor;
    uint32_t top_k;
    uint32_t last_n;
    uint32_t set_calls;
    char     stats_path[512];
    KimiTokenLogprob last_lps[16];
} SingleLpMock;
static const uint32_t SCRIPT[] = { 10, 1, 11, 2, 0, 12, 2, 13, 14, 1, 12, 2, 1, 16, 2, 3, 15 };
static void write_single_stats(const SingleLpMock* m) {
    if (!m->stats_path[0]) return;
    FILE* f = fopen(m->stats_path, "w");
    if (!f) return;
    fprintf(f, "set_calls=%u\n", m->set_calls);
    fclose(f);
}
static void fill_lp(KimiTokenLogprob* r, uint32_t tok, uint32_t k, uint32_t step) {
    memset(r, 0, sizeof(*r));
    r->token_id = tok;
    r->logprob = -0.1f - 0.01f * (float)step;
    r->top_k = k;
    r->top_token_ids[0] = tok;
    r->top_logprobs[0] = r->logprob;
    uint32_t c = 20u;
    for (uint32_t j = 1u; j < k; j++) {
        if (c == tok) c++;
        r->top_token_ids[j] = c++;
        r->top_logprobs[j] = r->logprob - 0.2f * (float)j;
    }
}
KimiFastStatus kimi_fast_init(const KimiFastConfig* cfg, KimiFastHandle** out_h) {
    SingleLpMock* m = (SingleLpMock*)calloc(1, sizeof(SingleLpMock));
    if (!m) return KIMI_FAST_ERR_OOM;
    if (cfg && cfg->pack_path) {
        snprintf(m->stats_path, sizeof(m->stats_path), "%s/single_stats.txt", cfg->pack_path);
    }
    write_single_stats(m);
    *out_h = (KimiFastHandle*)m;
    return KIMI_FAST_OK;
}
KimiFastStatus kimi_fast_prefill_chunk(KimiFastHandle* h, uint32_t s, const uint32_t* t, uint32_t n, uint32_t p, uint32_t* out) {
    (void)s; (void)t; (void)n; (void)p;
    SingleLpMock* m = (SingleLpMock*)h;
    *out = SCRIPT[0];
    m->cursor = 1u;
    m->last_n = (m->top_k > 0u) ? 1u : 0u;
    if (m->top_k > 0u) fill_lp(&m->last_lps[0], *out, m->top_k, 0u);
    return KIMI_FAST_OK;
}
KimiFastStatus kimi_fast_step_verify(KimiFastHandle* h, const KimiStepState* st, uint32_t* out, uint32_t* out_n) {
    (void)st;
    SingleLpMock* m = (SingleLpMock*)h;
    uint32_t n = 0u;
    m->last_n = 0u;
    // After prefill, a one-row step then three-row verifies end with [separator, EOS, Hi].
    uint32_t width = m->cursor == 1u ? 1u : 3u;
    while (n < width && m->cursor < sizeof(SCRIPT) / sizeof(SCRIPT[0])) {
        uint32_t tok = SCRIPT[m->cursor];
        if (m->top_k > 0u) fill_lp(&m->last_lps[n], tok, m->top_k, m->cursor);
        out[n++] = tok;
        m->cursor++;
    }
    if (n == 0u) {
        out[0] = 3u;
        if (m->top_k > 0u) fill_lp(&m->last_lps[0], 3u, m->top_k, m->cursor);
        n = 1u;
    }
    if (m->top_k > 0u) m->last_n = n;
    *out_n = n;
    return KIMI_FAST_OK;
}
KimiFastStatus kimi_fast_commit(KimiFastHandle* h, uint32_t s, const uint32_t* p, uint32_t c) { (void)h; (void)s; (void)p; (void)c; return KIMI_FAST_OK; }
KimiFastStatus kimi_fast_run_follower(KimiFastHandle* h) { (void)h; return KIMI_FAST_OK; }
KimiFastStatus kimi_fast_set_top_logprobs(KimiFastHandle* h, uint32_t k) {
    SingleLpMock* m = (SingleLpMock*)h;
    if (!m || k > 20u) return KIMI_FAST_ERR_INVALID_ARG;
    m->top_k = k;
    m->last_n = 0u;
    m->set_calls++;
    write_single_stats(m);
    return KIMI_FAST_OK;
}
KimiFastStatus kimi_fast_get_step_logprobs(KimiFastHandle* h, KimiTokenLogprob* out, uint32_t max_t, uint32_t* out_c) {
    SingleLpMock* m = (SingleLpMock*)h;
    uint32_t n = m->last_n < max_t ? m->last_n : max_t;
    if (n > 0u) memcpy(out, m->last_lps, (size_t)n * sizeof(KimiTokenLogprob));
    *out_c = n;
    return KIMI_FAST_OK;
}
void kimi_fast_free(KimiFastHandle* h) { free(h); }
"#;
    let sc_path = tmp.join("mock_single_lp.c");
    std::fs::write(&sc_path, single_src).unwrap();
    #[cfg(target_os = "macos")]
    let (slib_name, sshared) = ("libmock_single_lp.dylib", "-dynamiclib");
    #[cfg(not(target_os = "macos"))]
    let (slib_name, sshared) = ("libmock_single_lp.so", "-shared");
    let include_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("repo root")
        .join("include");
    let slib_path = tmp.join(slib_name);
    let cc_ok = Command::new("cc")
        .args([
            "-std=c17",
            "-Wall",
            "-Wextra",
            "-Werror",
            sshared,
            "-fPIC",
            "-O2",
            "-I",
        ])
        .arg(&include_dir)
        .arg("-o")
        .arg(&slib_path)
        .arg(&sc_path)
        .status()
        .unwrap();
    assert!(
        cc_ok.success(),
        "C17 compilation against include/kimi_fast.h must succeed"
    );

    let slib = KimiFastLib::load(Some(&slib_path)).unwrap();
    let seng = FastEngine::open(
        slib,
        &InitParams {
            rank: 0,
            world_size: 1,
            max_context: 2048,
            max_batch_rows: 1536,
            enable_ec_mxfp8: false,
            enable_dspark: true,
            enable_l2_prefetch: true,
            pack_path: &tmp,
            rdma_devs: "",
            peers: "",
            spec_len: 4,
            tree_budget: None,
        },
    )
    .unwrap();
    assert!(!seng.supports_batching());
    assert!(seng.caps.supports_logprobs);
    let sstate = Arc::new(AppState::new(
        "kimi-k3.1-pro".into(),
        2048,
        2048,
        seng,
        mock_batch_tokenizer(),
    ));

    // Request with logprobs disabled must NOT invoke `kimi_fast_set_top_logprobs`.
    let s_off_req = serde_json::to_vec(&json!({
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 32,
        "stream": false
    }))
    .unwrap();
    let (st_off, off_body) =
        read_body(dispatch(Method::POST, "/v1/chat/completions", &s_off_req, sstate.clone()).await)
            .await;
    assert_eq!(st_off, StatusCode::OK);
    let off_json: Value = serde_json::from_str(&off_body).unwrap();
    assert!(off_json["choices"][0]["logprobs"].is_null());
    let single_stats = std::fs::read_to_string(tmp.join("single_stats.txt")).unwrap();
    assert_eq!(parse_stat(&single_stats, "set_calls"), 0);

    let s_sync_req = serde_json::to_vec(&json!({
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 32,
        "logprobs": true,
        "top_logprobs": 20,
        "stream": false
    }))
    .unwrap();
    let s_sse_req = serde_json::to_vec(&json!({
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 32,
        "logprobs": true,
        "top_logprobs": 20,
        "stream": true
    }))
    .unwrap();
    let (st_ss, ss_body) =
        read_body(dispatch(Method::POST, "/v1/chat/completions", &s_sync_req, sstate.clone()).await)
            .await;
    assert_eq!(st_ss, StatusCode::OK);
    let ss_json: Value = serde_json::from_str(&ss_body).unwrap();
    assert_eq!(ss_json["choices"][0]["message"]["reasoning_content"], "plan");
    assert_eq!(ss_json["choices"][0]["message"]["content"], "Hello!");
    assert_eq!(ss_json["usage"]["completion_tokens"], 15);
    assert_eq!(ss_json["choices"][0]["finish_reason"], "stop");
    let ss_lps = ss_json["choices"][0]["logprobs"]["content"].as_array().unwrap();
    let ss_toks: Vec<&str> = ss_lps.iter().map(|i| i["token"].as_str().unwrap()).collect();
    assert_eq!(ss_toks, vec!["Hello", "!"]);
    assert_eq!(ss_lps[0]["top_logprobs"].as_array().unwrap().len(), 20);

    let (st_ss_e, ss_sse_body) =
        read_body(dispatch(Method::POST, "/v1/chat/completions", &s_sse_req, sstate.clone()).await)
            .await;
    assert_eq!(st_ss_e, StatusCode::OK);
    let mut ss_sse_lps = Vec::new();
    for line in ss_sse_body.lines() {
        if let Some(data) = line.strip_prefix("data: ")
            && data != "[DONE]"
        {
            let v: Value = serde_json::from_str(data).unwrap();
            if let Some(arr) = v["choices"][0]["logprobs"]["content"].as_array() {
                assert!(v["choices"][0]["delta"]["content"].as_str().is_some());
                ss_sse_lps.extend(arr.iter().cloned());
            }
        }
    }
    assert_eq!(ss_sse_lps, *ss_lps);

    // Subsequent disabled request still issues zero set_calls because guard restored 0 cleanly.
    let calls_before = parse_stat(
        &std::fs::read_to_string(tmp.join("single_stats.txt")).unwrap(),
        "set_calls",
    );
    let (st_off2, _) =
        read_body(dispatch(Method::POST, "/v1/chat/completions", &s_off_req, sstate.clone()).await)
            .await;
    assert_eq!(st_off2, StatusCode::OK);
    let calls_after = parse_stat(
        &std::fs::read_to_string(tmp.join("single_stats.txt")).unwrap(),
        "set_calls",
    );
    assert_eq!(calls_after, calls_before);

    check_forced_usage(state, sstate).await;
    std::fs::remove_dir_all(tmp).unwrap();
}

async fn check_forced_usage(batch: Arc<AppState>, single: Arc<AppState>) {
    let forced_req = serde_json::to_vec(&json!({
        "messages": [{"role": "user", "content": "Hi"}],
        "reasoning_effort": "none",
        "max_tokens": 16,
        "logprobs": true,
        "top_logprobs": 20,
        "forced_tokens": [13, 3, 14],
        "stream": false
    }))
    .unwrap();
    let (st_f_batch, _) =
        read_body(dispatch(Method::POST, "/v1/chat/completions", &forced_req, batch).await)
            .await;
    assert_eq!(st_f_batch, StatusCode::BAD_REQUEST);
    let (st_f_ss, f_ss_body) =
        read_body(dispatch(Method::POST, "/v1/chat/completions", &forced_req, single).await)
            .await;
    assert_eq!(st_f_ss, StatusCode::OK);
    let f_json: Value = serde_json::from_str(&f_ss_body).unwrap();
    assert_eq!(f_json["choices"][0]["message"]["content"], "Hello<|end_of_msg|>!");
    assert_eq!(f_json["usage"]["completion_tokens"], 3);
    let f_lps = f_json["choices"][0]["logprobs"]["content"]
        .as_array()
        .unwrap();
    let predictions: Vec<_> = f_lps.iter().map(|lp| lp["token"].as_str().unwrap()).collect();
    assert_eq!(predictions, ["plan", "<|close|>", "think"]);
    assert_eq!(f_lps[0]["top_logprobs"].as_array().unwrap().len(), 20);
    assert_eq!(f_lps[2]["top_logprobs"].as_array().unwrap().len(), 20);
}

#[tokio::test]
async fn image_chat_hands_ordered_grids_and_wrappers_to_acquire() {
    let tmp = std::env::temp_dir().join(format!("kimi-image-chat-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    #[cfg(feature = "KIMI_VISION")]
    let images = {
        let part = |data: &[u8]| {
            json!({"type": "image_url", "image_url": {
                "url": format!("data:image/png;base64,{}", base64::encode(data))
            }})
        };
        json!([part(include_bytes!("fixtures/vision/colors_rgb_900x300.png")),
                        {"type":"text","text":"compare to <|media_pad|>"},
                        part(include_bytes!("fixtures/vision/alpha_text_800x300.png"))])
    };
    #[cfg(not(feature = "KIMI_VISION"))]
    let images = json!([{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]);
    for (enabled, single) in [(false, false), (true, false), (true, true)] {
        let dir = tmp.join(format!("{enabled}-{single}"));
        std::fs::create_dir_all(&dir).unwrap();
        // plan, close-think/open-response, Hello; the single-image mock supports prefill only.
        let tokens = [10, 1, 11, 2, 0, 12, 2, 13];
        let cap = if single { 1 } else { tokens.len() };
        let path = compile_batch_mode(&dir, &tokens, 1, enabled, single, None);
        let state = usage_test_state(
            KimiFastLib::load(Some(&path)).unwrap(),
            &dir,
            mock_batch_tokenizer(),
        );
        let (_, models) =
            read_body(dispatch(Method::GET, "/v1/models", &[], state.clone()).await).await;
        let model: Value = serde_json::from_str(&models).unwrap();
        let accepts_images = enabled && cfg!(feature = "KIMI_VISION");
        assert_eq!(
            model["data"][0]["vision"].as_bool(),
            accepts_images.then_some(true)
        );
        assert_eq!(model["data"][0]["vision_preferred_rank"].as_u64(), accepts_images.then_some(3));
        assert_eq!(model["data"][0]["vision_tower_rank"].as_u64(), accepts_images.then_some(0));
        for stream in [false, true] {
            let req = json!({
                "messages": [{"role":"user","content":images}], "enable_thinking": false,
                "stream": stream, "stream_options": {"include_usage": true},
                "temperature": 0, "max_tokens": cap
            });
            let (status, body) = read_body(
                dispatch(
                    Method::POST,
                    "/v1/chat/completions",
                    &serde_json::to_vec(&req).unwrap(),
                    state.clone(),
                )
                .await,
            )
            .await;
            if accepts_images {
                assert_eq!(status, StatusCode::OK, "{body}");
                let reply = parse_usage_reply(&body, stream);
                let expected = match (single, stream) {
                    (true, _) => ("", "plan"),
                    (false, true) => ("", "planHello"),
                    (false, false) => ("plan", "Hello"),
                };
                assert_eq!((reply.reasoning.as_str(), reply.content.as_str()), expected);
            } else {
                assert_eq!(status, StatusCode::BAD_REQUEST);
                assert!(body.contains("text-only"));
            }
        }
        #[cfg(feature = "KIMI_VISION")]
        if enabled && !single {
            let jpeg = include_bytes!("fixtures/vision/progressive-41x27.jpg");
            for bytes in [&[0xff, 0xd8, 0, 0xff, 0xd9][..], &jpeg[..jpeg.len() - 1],
                          include_bytes!("fixtures/vision/cmyk.jpg").as_slice()] {
                let url = format!("data:image/jpeg;base64,{}", base64::encode(bytes));
                let req = json!({"messages":[{"role":"user","content":[
                    {"type":"image_url","image_url":{"url":url}}]}]});
                let (status, body) = read_body(dispatch(Method::POST, "/v1/chat/completions",
                    &serde_json::to_vec(&req).unwrap(), state.clone()).await).await;
                assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
                assert!(body.contains("JPEG"), "{body}");
            }
            let grid = include_bytes!("fixtures/vision/grid3x3_840x840.png");
            let mut trailing = grid.to_vec();
            trailing.push(0);
            let mut unpadded = base64::encode(grid);
            assert!(unpadded.ends_with("=="));
            unpadded.pop();
            for (payload, error) in [
                (base64::encode(include_bytes!("fixtures/vision/excess-idat.png")), "invalid PNG"),
                (base64::encode(trailing), "invalid PNG"),
                (base64::encode(include_bytes!("fixtures/vision/overlong-side.png")), "source dimensions"),
                (unpadded, "padding"),
                ("A".repeat((8_usize << 20).div_ceil(3) * 4), "compressed image"),
            ] {
                let req = json!({"messages":[{"role":"user","content":[{"type":"image_url",
                    "image_url":{"url":format!("data:image/png;base64,{payload}")}}]}]});
                let (status, body) = read_body(dispatch(Method::POST, "/v1/chat/completions",
                    &serde_json::to_vec(&req).unwrap(), state.clone()).await).await;
                assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
                let body: Value = serde_json::from_str(&body).unwrap();
                assert_eq!(body["error"]["type"], "invalid_request_error");
                assert!(body["error"]["message"].as_str().unwrap().contains(error), "{body}");
            }
        }
        let remote = json!({"messages":[{"role":"user","content":[{"type":"image_url",
            "image_url":{"url":"https://invalid.example/photo.png"}}]}]});
        let (status, _) = read_body(
            dispatch(
                Method::POST,
                "/v1/chat/completions",
                &serde_json::to_vec(&remote).unwrap(),
                state,
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }
    std::fs::remove_dir_all(tmp).unwrap();
}
