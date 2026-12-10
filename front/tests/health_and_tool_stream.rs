//! Mock-FFI integration tests for `GET /health_generate` and incremental SSE streaming of
//! `tool_calls[i].function.arguments`.

use http::{Method, StatusCode};
use http_body_util::BodyExt;
use kimi_serve::ffi::{BatchEvent, BatchGenParams, FastEngine, InitParams, KimiFastLib};
use kimi_serve::http::{
    AppState, ConnTimeouts, HEALTH_GENERATE_MAX_CONCURRENT, MAX_STOP_SEQUENCE_BYTES,
    MAX_STOP_SEQUENCES, dispatch, serve_connection,
};
use kimi_serve::tokenizer::KimiTokenizer;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const OPEN: &[u8] = b"<|open|>";
const CLOSE: &[u8] = b"<|close|>";
const SEP: &[u8] = b"<|sep|>";
const EOM: &[u8] = b"<|end_of_msg|>";
const SPECIALS: [&[u8]; 4] = [OPEN, CLOSE, SEP, EOM];

/// Seed that selects the tool-call script in the batched mock.
const TOOL_SEED: u64 = 7;

/// Token stream (one entry per token) for a thinking turn with content and two tool calls.
/// The city value splits multi-byte UTF-8 characters across tokens.
#[rustfmt::skip]
fn tool_script_pieces() -> Vec<&'static [u8]> {
    vec![
        b"Need", b" weather", CLOSE, b"think", SEP,
        OPEN, b"response", SEP, b"Checking", b" now.", CLOSE, b"response", SEP,
        OPEN, b"tools", SEP,
        OPEN, b"call", b" tool=\"get_weather\"", b" index=\"1\"", SEP,
        OPEN, b"argument", b" key=\"city\"", b" type=\"string\"", SEP,
        b"\xC5", b"\x81\xC3\xB3d", b"\xC5\xBA", b" \"Old", b" Town\"", CLOSE, b"argument", SEP,
        OPEN, b"argument", b" key=\"days\"", b" type=\"number\"", SEP, b"3", CLOSE, b"argument", SEP,
        OPEN, b"argument", b" key=\"opts\"", b" type=\"object\"", SEP,
        b"{\"unit\":", b" \"C\"}", CLOSE, b"argument", SEP,
        CLOSE, b"call", SEP,
        OPEN, b"call", b" tool=\"lookup\"", b" index=\"2\"", SEP,
        OPEN, b"json", b" type=\"object\"", SEP,
        b" {\"q\":", b" \"a", CLOSE, b"json", SEP, b"b\",", b" \"n\":", b" [1,", b" 2]}", b" ",
        CLOSE, b"json", SEP,
        CLOSE, b"call", SEP,
        CLOSE, b"tools", SEP, CLOSE, b"message", SEP, EOM,
    ]
}

/// Default script: reasoning "plan", content "Hello!".
#[rustfmt::skip]
fn default_script_pieces() -> Vec<&'static [u8]> {
    vec![
        b"plan", CLOSE, b"think", SEP, OPEN, b"response", SEP, b"Hello", b"!", CLOSE,
        b"response", SEP, EOM,
    ]
}

const CALL0_ARGS: &str = r#"{"city":"Łódź \"Old Town\"","days":3,"opts":{"unit": "C"}}"#;
const CALL1_ARGS: &str = r#"{"q": "a<|close|>json<|sep|>b", "n": [1, 2]}"#;

/// GPT-2 byte-to-unicode table used by the ByteLevel decoder.
fn byte_to_unicode() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..=255u32 {
        let printable = (0x21..=0x7E).contains(&b)
            || (0xA1..=0xAC).contains(&b)
            || (0xAE..=0xFF).contains(&b);
        table[b as usize] = if printable {
            char::from_u32(b).unwrap()
        } else {
            n += 1;
            char::from_u32(255 + n).unwrap()
        };
    }
    table
}

struct Vocab {
    tokenizer: KimiTokenizer,
    ids: Vec<(Vec<u8>, u32)>,
}

impl Vocab {
    fn id(&self, piece: &[u8]) -> u32 {
        self.ids.iter().find(|(p, _)| p == piece).unwrap().1
    }

    fn script(&self, pieces: &[&[u8]]) -> Vec<u32> {
        pieces.iter().map(|p| self.id(p)).collect()
    }
}

fn build_vocab() -> Vocab {
    let table = byte_to_unicode();
    let mut ids: Vec<(Vec<u8>, u32)> = SPECIALS
        .iter()
        .enumerate()
        .map(|(i, s)| (s.to_vec(), i as u32))
        .collect();
    let mut vocab = serde_json::Map::new();
    for (p, id) in &ids {
        vocab.insert(String::from_utf8(p.clone()).unwrap(), json!(id));
    }
    vocab.insert("<unk>".into(), json!(4));
    let mut next = 10u32;
    for piece in tool_script_pieces().into_iter().chain(default_script_pieces()) {
        if ids.iter().any(|(p, _)| p == piece) {
            continue;
        }
        let key: String = piece.iter().map(|&b| table[b as usize]).collect();
        vocab.insert(key, json!(next));
        ids.push((piece.to_vec(), next));
        next += 1;
    }
    let added: Vec<Value> = SPECIALS
        .iter()
        .enumerate()
        .map(|(i, s)| {
            json!({"id": i, "content": String::from_utf8(s.to_vec()).unwrap(), "single_word": false,
                   "lstrip": false, "rstrip": false, "normalized": false, "special": i == 3})
        })
        .collect();
    let tok_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
        "model": {"type": "WordLevel", "unk_token": "<unk>", "vocab": vocab}
    });
    Vocab {
        tokenizer: KimiTokenizer::from_bytes(&serde_json::to_vec(&tok_json).unwrap()).unwrap(),
        ids,
    }
}

fn c_array(ids: &[u32]) -> String {
    ids.iter().map(u32::to_string).collect::<Vec<_>>().join(", ")
}

/// Batched mock. Behaviour is controlled by `<pack_path>/mock_mode`, read on every acquire:
/// `ok` (default), `hang` (sequence never produces tokens), `error` (non-fatal acquire
/// failure), `fatal` (fatal device error that latches the engine unhealthy), `hostoom` (agreed
/// per-request host allocation rejection). In `block` mode
/// `kimi_fast_batch_step` itself does not return until the mode changes (a stalled native
/// call). In `badid` mode every step result carries a sequence id that was not submitted. In
/// `releasefail` mode a release retires the sequence and then reports an error (so a retry
/// finds nothing); in `releaseonce` mode the first release fails without retiring anything.
/// `<pack_path>/max_conc` (optional) sets the advertised slot count, every successful acquire
/// appends its `max_tokens` to `<pack_path>/acquire_log`, and with `<pack_path>/admit_limit`
/// an acquire of a longer prompt is rejected with `KIMI_BATCH_ERR_ADMISSION` while any
/// sequence is live. `calls` in the stats counts every acquire call. While
/// `<pack_path>/reject_steps` holds N > 0, a batch step does nothing and returns
/// `KIMI_BATCH_ERR_ADMISSION`, decrementing N unless it is 1000000 or more; `rejects` counts
/// them and `release_calls` counts every release call. A step is also rejected that way while
/// it includes the slot named in `<pack_path>/reject_seq`, or has more sequences than
/// `<pack_path>/reject_batch_over`. `<pack_path>/step_ms` sets how long a step takes (default
/// 2 ms); `step_calls` counts step calls as they start. In `stepfault` mode a step returns
/// `KIMI_BATCH_ERR_STATE`. `<pack_path>/long_prefill_steps` (optional) sets how many steps a prompt
/// of 1024 or more tokens spends prefilling (default 1), each returning no token, as the engine's
/// chunked prefill does.
const MOCK_BATCH_SRC: &str = r#"
#define _POSIX_C_SOURCE 200809L
#include "kimi_fast_batch.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    uint32_t rank; uint32_t world_size; uint32_t max_context; uint32_t max_batch_rows;
    uint32_t enable_ec_mxfp8; uint32_t enable_dspark; uint32_t enable_l2_prefetch;
    const char* pack_path; const char* rdma_devs; const char* peers;
} KimiFastConfig;

typedef struct {
    int active; int hang; uint32_t cursor; uint32_t prefill_rem;
    const uint32_t* script; uint32_t script_len;
} Slot;

typedef struct {
    uint32_t rank;
    char dir[512];
    Slot slots[KIMI_BATCH_MAX_CONCURRENCY];
    uint32_t acquires, releases, calls, rejects, release_calls, step_calls;
    int release_failed;
} MockHandle;

static const uint32_t SCRIPT_DEFAULT[] = { @DEFAULT_SCRIPT@ };
static const uint32_t SCRIPT_TOOLS[] = { @TOOL_SCRIPT@ };

static void write_stats(const MockHandle* h) {
    char path[600];
    uint32_t live = 0;
    for (uint32_t i = 0; i < KIMI_BATCH_MAX_CONCURRENCY; i++) live += h->slots[i].active ? 1u : 0u;
    char tmp[620];
    snprintf(path, sizeof(path), "%s/stats.txt", h->dir);
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    FILE* f = fopen(tmp, "w");
    if (!f) return;
    fprintf(f, "live=%u\nacquires=%u\nreleases=%u\ncalls=%u\nrejects=%u\nrelease_calls=%u\nstep_calls=%u\n",
            live, h->acquires, h->releases, h->calls, h->rejects, h->release_calls, h->step_calls);
    fclose(f);
    rename(tmp, path);
}

/// Reads an unsigned number from `<dir>/<name>`; `dflt` when the file is absent.
static unsigned read_num(const MockHandle* h, const char* name, unsigned dflt) {
    char path[600];
    unsigned v = dflt;
    snprintf(path, sizeof(path), "%s/%s", h->dir, name);
    FILE* f = fopen(path, "r");
    if (!f) return dflt;
    if (fscanf(f, "%u", &v) != 1) v = dflt;
    fclose(f);
    return v;
}

static void read_mode(const MockHandle* h, char* out, size_t cap) {
    char path[600];
    snprintf(path, sizeof(path), "%s/mock_mode", h->dir);
    strncpy(out, "ok", cap);
    FILE* f = fopen(path, "r");
    if (!f) return;
    if (!fgets(out, (int)cap, f)) strncpy(out, "ok", cap);
    fclose(f);
}

int kimi_fast_init(const KimiFastConfig* cfg, void** out_handle) {
    MockHandle* h = (MockHandle*)calloc(1, sizeof(MockHandle));
    if (!h) return -2;
    h->rank = cfg->rank;
    snprintf(h->dir, sizeof(h->dir), "%s", cfg->pack_path ? cfg->pack_path : ".");
    write_stats(h);
    *out_handle = h;
    return 0;
}

int kimi_fast_prefill_chunk(void* h, uint32_t s, const uint32_t* t, uint32_t n, uint32_t p, uint32_t* o) {
    (void)h; (void)s; (void)t; (void)n; (void)p; (void)o; return -1;
}
int kimi_fast_step_verify(void* h, const void* st, uint32_t* o, uint32_t* n) {
    (void)h; (void)st; (void)o; (void)n; return -1;
}
int kimi_fast_commit(void* h, uint32_t s, const uint32_t* p, uint32_t c) {
    (void)h; (void)s; (void)p; (void)c; return -1;
}
int kimi_fast_run_follower(void* h) { (void)h; return -1; }
void kimi_fast_free(void* h) { free(h); }

int32_t kimi_fast_query_caps(KimiFastHandle* handle, KimiFastCaps* caps) {
    if (!handle || !caps) return KIMI_BATCH_ERR_INVALID_ARG;
    memset(caps, 0, sizeof(*caps));
    caps->abi_version = KIMI_BATCH_ABI_VERSION;
    caps->max_context_tokens = 65536u;
    caps->max_concurrency = 16u;
    {
        const MockHandle* h = (const MockHandle*)handle;
        char path[600];
        unsigned conc = 0u;
        snprintf(path, sizeof(path), "%s/max_conc", h->dir);
        FILE* f = fopen(path, "r");
        if (f) {
            if (fscanf(f, "%u", &conc) == 1 && conc >= 1u && conc <= 16u) caps->max_concurrency = conc;
            fclose(f);
        }
    }
    caps->supports_t_gt_0 = 1u;
    caps->supports_batching = 1u;
    caps->kv_pool_tokens = 1048576ull;
    return KIMI_BATCH_OK;
}

int32_t kimi_fast_seq_acquire(KimiFastHandle* handle, const uint32_t* prompt, uint32_t n_prompt,
                              uint64_t seed, float temp, float top_p, uint32_t max_tokens,
                              uint32_t* out_seq_id, uint32_t* out_prefix_hit) {
    (void)temp; (void)top_p;
    MockHandle* h = (MockHandle*)handle;
    if (!h || !prompt || n_prompt == 0u || !out_seq_id || !out_prefix_hit) return KIMI_BATCH_ERR_INVALID_ARG;
    char mode[32];
    read_mode(h, mode, sizeof(mode));
    if (strncmp(mode, "error", 5) == 0) return KIMI_BATCH_ERR_STATE;
    if (strncmp(mode, "fatal", 5) == 0) return KIMI_BATCH_ERR_CUDA;
    if (strncmp(mode, "hostoom", 7) == 0) return KIMI_BATCH_ERR_HOST_OOM;
    if (strncmp(mode, "kvcap", 5) == 0) return KIMI_BATCH_ERR_KV_CAP;
    h->calls++;
    write_stats(h);
    {
        char path[600];
        unsigned limit = 0u;
        int live = 0;
        snprintf(path, sizeof(path), "%s/admit_limit", h->dir);
        FILE* f = fopen(path, "r");
        if (f) {
            if (fscanf(f, "%u", &limit) != 1) limit = 0u;
            fclose(f);
            for (uint32_t i = 0; i < KIMI_BATCH_MAX_CONCURRENCY; i++) live |= h->slots[i].active;
            if (limit > 0u && n_prompt > limit && live) return KIMI_BATCH_ERR_ADMISSION;
        }
    }
    uint32_t slot = KIMI_BATCH_MAX_CONCURRENCY;
    for (uint32_t i = 0; i < KIMI_BATCH_MAX_CONCURRENCY; i++) {
        if (!h->slots[i].active) { slot = i; break; }
    }
    if (slot == KIMI_BATCH_MAX_CONCURRENCY) return KIMI_BATCH_ERR_ADMISSION;
    Slot* s = &h->slots[slot];
    memset(s, 0, sizeof(*s));
    s->active = 1;
    s->hang = strncmp(mode, "hang", 4) == 0;
    s->prefill_rem = n_prompt >= 1024u ? read_num(h, "long_prefill_steps", 1u) : 1u;
    if (seed == @TOOL_SEED@ull) {
        s->script = SCRIPT_TOOLS;
        s->script_len = (uint32_t)(sizeof(SCRIPT_TOOLS) / sizeof(SCRIPT_TOOLS[0]));
    } else {
        s->script = SCRIPT_DEFAULT;
        s->script_len = (uint32_t)(sizeof(SCRIPT_DEFAULT) / sizeof(SCRIPT_DEFAULT[0]));
    }
    h->acquires++;
    write_stats(h);
    {
        char path[600];
        snprintf(path, sizeof(path), "%s/acquire_log", h->dir);
        FILE* f = fopen(path, "a");
        if (f) { fprintf(f, "%u\n", max_tokens); fclose(f); }
    }
    *out_seq_id = slot;
    *out_prefix_hit = 0u;
    return KIMI_BATCH_OK;
}

int32_t kimi_fast_batch_step(KimiFastHandle* handle, const uint32_t* seqs, uint32_t n_active,
                             KimiBatchSeqResult* out) {
    MockHandle* h = (MockHandle*)handle;
    if (!h || !seqs || !out || n_active == 0u || n_active > KIMI_BATCH_MAX_CONCURRENCY) return KIMI_BATCH_ERR_INVALID_ARG;
    h->step_calls++;
    write_stats(h);
    struct timespec ts = { 0, 2000000L };
    unsigned step_ms = read_num(h, "step_ms", 2u);
    struct timespec step_ts = { (time_t)(step_ms / 1000u), (long)(step_ms % 1000u) * 1000000L };
    nanosleep(&step_ts, NULL);
    {
        unsigned bad = read_num(h, "reject_seq", 1000000u);
        unsigned over = read_num(h, "reject_batch_over", 1000000u);
        int reject = n_active > over;
        for (uint32_t i = 0; i < n_active; i++) reject |= seqs[i] == bad;
        if (reject) {
            h->rejects++;
            write_stats(h);
            return KIMI_BATCH_ERR_ADMISSION;
        }
    }
    {
        char path[600];
        unsigned left = 0u;
        snprintf(path, sizeof(path), "%s/reject_steps", h->dir);
        FILE* f = fopen(path, "r");
        if (f) {
            if (fscanf(f, "%u", &left) != 1) left = 0u;
            fclose(f);
        }
        if (left > 0u) {
            if (left < 1000000u) {
                f = fopen(path, "w");
                if (f) { fprintf(f, "%u", left - 1u); fclose(f); }
            }
            h->rejects++;
            write_stats(h);
            return KIMI_BATCH_ERR_ADMISSION;
        }
    }
    char mode[32];
    for (;;) {
        read_mode(h, mode, sizeof(mode));
        if (strncmp(mode, "block", 5) != 0) break;
        nanosleep(&ts, NULL);
    }
    if (strncmp(mode, "stepfault", 9) == 0) return KIMI_BATCH_ERR_STATE;
    for (uint32_t i = 0; i < n_active; i++) {
        KimiBatchSeqResult* r = &out[i];
        memset(r, 0, sizeof(*r));
        r->seq_id = seqs[i];
        if (strncmp(mode, "badid", 5) == 0) {
            r->seq_id = seqs[i] + 1000u;
            continue;
        }
        if (seqs[i] >= KIMI_BATCH_MAX_CONCURRENCY || !h->slots[seqs[i]].active) {
            r->status = KIMI_BATCH_ERR_NOT_FOUND;
            continue;
        }
        Slot* s = &h->slots[seqs[i]];
        if (s->hang || s->prefill_rem > 0u) {
            if (s->prefill_rem > 0u) s->prefill_rem--;
            r->flags |= KIMI_BATCH_RES_PREFILLING;
            continue;
        }
        uint32_t n = 0u;
        while (n < 2u && s->cursor < s->script_len) r->tokens[n++] = s->script[s->cursor++];
        r->num_tokens = n;
        r->kv_pos = s->cursor;
        if (s->cursor >= s->script_len) r->flags |= KIMI_BATCH_RES_FINISHED;
    }
    return KIMI_BATCH_OK;
}

int32_t kimi_fast_seq_release(KimiFastHandle* handle, uint32_t seq_id) {
    MockHandle* h = (MockHandle*)handle;
    if (!h || seq_id >= KIMI_BATCH_MAX_CONCURRENCY) return KIMI_BATCH_ERR_INVALID_ARG;
    h->release_calls++;
    write_stats(h);
    if (!h->slots[seq_id].active) return KIMI_BATCH_ERR_NOT_FOUND;
    char mode[32];
    read_mode(h, mode, sizeof(mode));
    if (strncmp(mode, "releaseonce", 11) == 0 && !h->release_failed) {
        h->release_failed = 1;
        return KIMI_BATCH_ERR_STATE;
    }
    h->slots[seq_id].active = 0;
    h->releases++;
    write_stats(h);
    return strncmp(mode, "releasefail", 11) == 0 ? KIMI_BATCH_ERR_STATE : KIMI_BATCH_OK;
}
"#;

/// Single-stream mock. `<pack_path>/mock_mode`: `ok`, `slow` (prefill sleeps 600 ms),
/// or `fatal` (prefill fails with a sticky device error). `<pack_path>/boot_temp` (optional)
/// sets the temperature the engine starts with; while it is above zero the prefill samples
/// `<|end_of_msg|>` instead of the greedy first token. `kimi_fast_set_sampling` changes it and
/// counts its calls in `<pack_path>/sampling_calls`.
const MOCK_SINGLE_SRC: &str = r#"
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    uint32_t rank; uint32_t world_size; uint32_t max_context; uint32_t max_batch_rows;
    uint32_t enable_ec_mxfp8; uint32_t enable_dspark; uint32_t enable_l2_prefetch;
    const char* pack_path; const char* rdma_devs; const char* peers;
} KimiFastConfig;

typedef struct { uint32_t rank; char dir[512]; float temp; unsigned sampling_calls; } MockHandle;

int kimi_fast_init(const KimiFastConfig* cfg, void** out_handle) {
    MockHandle* h = (MockHandle*)calloc(1, sizeof(MockHandle));
    if (!h) return -2;
    h->rank = cfg->rank;
    snprintf(h->dir, sizeof(h->dir), "%s", cfg->pack_path ? cfg->pack_path : ".");
    char path[600];
    snprintf(path, sizeof(path), "%s/boot_temp", h->dir);
    FILE* f = fopen(path, "r");
    if (f) {
        if (fscanf(f, "%f", &h->temp) != 1) h->temp = 0.0f;
        fclose(f);
    }
    *out_handle = h;
    return 0;
}

int kimi_fast_set_sampling(void* handle, float temperature, uint64_t seed) {
    (void)seed;
    MockHandle* h = (MockHandle*)handle;
    h->temp = temperature;
    h->sampling_calls++;
    char path[600];
    snprintf(path, sizeof(path), "%s/sampling_calls", h->dir);
    FILE* f = fopen(path, "w");
    if (f) { fprintf(f, "%u", h->sampling_calls); fclose(f); }
    return 0;
}

int kimi_fast_prefill_chunk(void* handle, uint32_t seq_id, const uint32_t* tokens,
                            uint32_t num_tokens, uint32_t start_pos, uint32_t* out_next_token) {
    (void)seq_id; (void)tokens; (void)num_tokens; (void)start_pos;
    MockHandle* h = (MockHandle*)handle;
    char path[600], mode[32] = "ok";
    snprintf(path, sizeof(path), "%s/mock_mode", h->dir);
    FILE* f = fopen(path, "r");
    if (f) { if (!fgets(mode, sizeof(mode), f)) strcpy(mode, "ok"); fclose(f); }
    if (strncmp(mode, "fatal", 5) == 0) return -3;
    if (strncmp(mode, "slow", 4) == 0) {
        struct timespec ts = { 0, 600000000L };
        nanosleep(&ts, NULL);
    }
    *out_next_token = h->temp > 0.0f ? 3u : @FIRST_TOKEN@u;
    return 0;
}

int kimi_fast_step_verify(void* handle, const void* st, uint32_t* out, uint32_t* n) {
    (void)handle; (void)st;
    out[0] = 3u;
    *n = 1u;
    return 0;
}

int kimi_fast_commit(void* h, uint32_t s, const uint32_t* p, uint32_t c) {
    (void)h; (void)s; (void)p; return c == 0u ? -1 : 0;
}
int kimi_fast_run_follower(void* h) { (void)h; return -1; }
void kimi_fast_free(void* h) { free(h); }
"#;

fn compile(dir: &Path, name: &str, src: &str) -> PathBuf {
    let c_path = dir.join(format!("{name}.c"));
    std::fs::write(&c_path, src).unwrap();
    #[cfg(target_os = "macos")]
    let (lib_name, shared) = (format!("lib{name}.dylib"), "-dynamiclib");
    #[cfg(not(target_os = "macos"))]
    let (lib_name, shared) = (format!("lib{name}.so"), "-shared");
    let include_dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().join("include");
    let lib_path = dir.join(lib_name);
    let status = Command::new("cc")
        .args(["-std=c17", "-Wall", "-Wextra", "-Werror", shared, "-fPIC", "-O2", "-I"])
        .arg(&include_dir)
        .arg("-o")
        .arg(&lib_path)
        .arg(&c_path)
        .status()
        .expect("invoke C compiler");
    assert!(status.success(), "failed to compile {name}");
    lib_path
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("kimi_serve_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn open_state(dir: &Path, lib_path: &Path, vocab: Vocab) -> Arc<AppState> {
    let lib = KimiFastLib::load(Some(lib_path)).unwrap();
    let engine = FastEngine::open(
        lib,
        &InitParams {
            rank: 0,
            world_size: 1,
            max_context: 65_536,
            max_batch_rows: 1536,
            enable_ec_mxfp8: false,
            enable_dspark: false,
            enable_l2_prefetch: false,
            pack_path: dir,
            rdma_devs: "",
            peers: "",
            spec_len: 1,
            tree_budget: None,
        },
    )
    .unwrap();
    Arc::new(AppState::new(
        "kimi-k3.1-pro".into(),
        65_536,
        65_536,
        engine,
        vocab.tokenizer,
    ))
}

fn batched_state(tag: &str) -> (PathBuf, Arc<AppState>) {
    batched_state_with_slots(tag, None)
}

fn batched_state_with_slots(tag: &str, max_conc: Option<u32>) -> (PathBuf, Arc<AppState>) {
    let dir = temp_dir(tag);
    if let Some(n) = max_conc {
        std::fs::write(dir.join("max_conc"), n.to_string()).unwrap();
    }
    let vocab = build_vocab();
    let src = MOCK_BATCH_SRC
        .replace("@DEFAULT_SCRIPT@", &c_array(&vocab.script(&default_script_pieces())))
        .replace("@TOOL_SCRIPT@", &c_array(&vocab.script(&tool_script_pieces())))
        .replace("@TOOL_SEED@", &TOOL_SEED.to_string());
    let lib = compile(&dir, &format!("mock_{tag}"), &src);
    let state = open_state(&dir, &lib, vocab);
    assert!(state.engine.supports_batching());
    (dir, state)
}

fn set_mode(dir: &Path, mode: &str) {
    std::fs::write(dir.join("mock_mode"), mode).unwrap();
}

/// Switches the mock out of `block` mode when dropped, so a failing assertion unwinds instead
/// of hanging forever while the engine joins a scheduler stuck in the native step.
struct UnblockOnDrop(PathBuf);

impl Drop for UnblockOnDrop {
    fn drop(&mut self) {
        // Best effort: the test may already have removed its temp dir.
        let _ = std::fs::write(self.0.join("mock_mode"), "ok");
    }
}

fn stat(dir: &Path, key: &str) -> u32 {
    std::fs::read_to_string(dir.join("stats.txt"))
        .unwrap_or_default()
        .lines()
        .find_map(|l| l.strip_prefix(&format!("{key}=")))
        .and_then(|v| v.parse().ok())
        .unwrap_or(u32::MAX)
}

async fn wait_for_no_live_slots(dir: &Path) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while stat(dir, "live") != 0 {
        assert!(Instant::now() < deadline, "sequence slot leaked");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(stat(dir, "acquires"), stat(dir, "releases"));
}

/// Waits until every probe slot is free again, i.e. the engine dropped all probes.
async fn wait_for_probes_drained(state: &Arc<AppState>) {
    wait_for_probes_in_flight(state, 0).await;
}

async fn wait_for_probes_in_flight(state: &Arc<AppState>, n: usize) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while state.health_probes_in_flight() != n {
        assert!(
            Instant::now() < deadline,
            "expected {n} probes in flight, have {}",
            state.health_probes_in_flight()
        );
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
}

async fn get(state: &Arc<AppState>, target: &str) -> (StatusCode, Value) {
    let resp = dispatch(Method::GET, target, b"", state.clone()).await;
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, serde_json::from_slice(&bytes).unwrap())
}

async fn post_chat(state: &Arc<AppState>, body: &Value) -> (StatusCode, String) {
    let raw = serde_json::to_vec(body).unwrap();
    let resp = dispatch(Method::POST, "/v1/chat/completions", &raw, state.clone()).await;
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

fn tool_request(stream: bool, max_tokens: usize) -> Value {
    json!({
        "messages": [{"role": "user", "content": "Weather in the city?"}],
        "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
        "max_tokens": max_tokens,
        "seed": TOOL_SEED,
        "stream": stream,
    })
}

#[derive(Debug, Default, PartialEq)]
struct StreamedCall {
    id: String,
    kind: String,
    name: String,
    arguments: String,
    arg_chunks: usize,
}

#[derive(Debug, Default)]
struct StreamSummary {
    reasoning: String,
    content: String,
    calls: Vec<StreamedCall>,
    finish_reason: Option<String>,
    /// Order of delta kinds as they arrived ("r", "c", "t<index>").
    order: Vec<String>,
}

fn summarize_sse(body: &str) -> StreamSummary {
    assert!(body.ends_with("data: [DONE]\n\n"), "missing [DONE]: {body}");
    let mut out = StreamSummary::default();
    for line in body.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            continue;
        }
        let v: Value = serde_json::from_str(data).unwrap();
        assert!(v.get("error").is_none(), "stream error: {v}");
        let Some(choice) = v["choices"].get(0) else {
            continue;
        };
        if let Some(fr) = choice["finish_reason"].as_str() {
            out.finish_reason = Some(fr.to_string());
        }
        let delta = &choice["delta"];
        if let Some(r) = delta["reasoning_content"].as_str() {
            out.reasoning.push_str(r);
            out.order.push("r".into());
        }
        if let Some(c) = delta["content"].as_str() {
            out.content.push_str(c);
            out.order.push("c".into());
        }
        if let Some(tcs) = delta["tool_calls"].as_array() {
            assert_eq!(tcs.len(), 1, "one tool call per chunk");
            let tc = &tcs[0];
            let idx = tc["index"].as_u64().unwrap() as usize;
            out.order.push(format!("t{idx}"));
            if let Some(id) = tc["id"].as_str() {
                assert_eq!(out.calls.len(), idx, "header must arrive once, in index order");
                assert!(tc["function"]["name"].is_string());
                out.calls.push(StreamedCall {
                    id: id.to_string(),
                    kind: tc["type"].as_str().unwrap().to_string(),
                    name: tc["function"]["name"].as_str().unwrap().to_string(),
                    ..Default::default()
                });
            } else {
                assert!(tc.get("type").is_none() && tc["function"].get("name").is_none());
            }
            let call = &mut out.calls[idx];
            let args = tc["function"]["arguments"].as_str().unwrap();
            if !args.is_empty() {
                call.arguments.push_str(args);
                call.arg_chunks += 1;
            }
        }
    }
    out
}

fn assert_parity(stream: &StreamSummary, sync_body: &str) {
    let v: Value = serde_json::from_str(sync_body).unwrap();
    let choice = &v["choices"][0];
    let msg = &choice["message"];
    assert_eq!(msg["reasoning_content"].as_str().unwrap_or(""), stream.reasoning);
    assert_eq!(msg["content"].as_str().unwrap_or(""), stream.content);
    assert_eq!(choice["finish_reason"].as_str(), stream.finish_reason.as_deref());
    let sync_calls = msg["tool_calls"].as_array().cloned().unwrap_or_default();
    assert_eq!(sync_calls.len(), stream.calls.len());
    for (s, c) in sync_calls.iter().zip(&stream.calls) {
        assert_eq!(s["id"], c.id.as_str());
        assert_eq!(s["type"], c.kind.as_str());
        assert_eq!(s["function"]["name"], c.name.as_str());
        assert_eq!(
            s["function"]["arguments"].as_str().unwrap(),
            c.arguments,
            "exact byte parity of arguments"
        );
    }
}

#[tokio::test]
async fn sse_streams_tool_call_arguments_incrementally_with_exact_parity() {
    let (dir, state) = batched_state("tool_stream");

    let (st, sse) = post_chat(&state, &tool_request(true, 512)).await;
    assert_eq!(st, StatusCode::OK);
    let stream = summarize_sse(&sse);
    assert_eq!(stream.reasoning, "Need weather");
    assert_eq!(stream.content, "Checking now.");
    assert_eq!(stream.finish_reason.as_deref(), Some("tool_calls"));
    assert_eq!(stream.calls.len(), 2);
    assert_eq!(
        (stream.calls[0].id.as_str(), stream.calls[0].kind.as_str(), stream.calls[0].name.as_str()),
        ("call_1", "function", "get_weather")
    );
    assert_eq!(stream.calls[0].arguments, CALL0_ARGS);
    assert_eq!((stream.calls[1].id.as_str(), stream.calls[1].name.as_str()), ("call_2", "lookup"));
    assert_eq!(stream.calls[1].arguments, CALL1_ARGS);
    for call in &stream.calls {
        serde_json::from_str::<Value>(&call.arguments)
            .expect("concatenated arguments are valid JSON");
        assert!(call.arg_chunks >= 3, "arguments must stream in several deltas: {call:?}");
    }
    // Reasoning, then content, then call 0 entirely, then call 1 entirely.
    let mut kinds = stream.order.clone();
    kinds.dedup();
    assert_eq!(kinds, ["r", "c", "t0", "t1"]);

    let (st, sync) = post_chat(&state, &tool_request(false, 512)).await;
    assert_eq!(st, StatusCode::OK);
    assert_parity(&stream, &sync);
    let v: Value = serde_json::from_str(&sync).unwrap();
    assert_eq!(v["choices"][0]["message"]["content"], "Checking now.");

    // Truncation inside call 0's arguments: partial call in both modes, finish_reason=length.
    for max_tokens in [24usize, 30, 33, 47, 70] {
        let (_, sse) = post_chat(&state, &tool_request(true, max_tokens)).await;
        let stream = summarize_sse(&sse);
        let (_, sync) = post_chat(&state, &tool_request(false, max_tokens)).await;
        assert_parity(&stream, &sync);
        assert_eq!(stream.finish_reason.as_deref(), Some("length"), "max_tokens={max_tokens}");
        assert!(!stream.calls.is_empty(), "max_tokens={max_tokens} must cut inside a call");
        let full = [CALL0_ARGS, CALL1_ARGS];
        for (i, call) in stream.calls.iter().enumerate() {
            assert!(full[i].starts_with(&call.arguments), "max_tokens={max_tokens}: {call:?}");
        }
    }

    wait_for_no_live_slots(&dir).await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn health_generate_batched_ok_timeout_and_error_paths() {
    let (dir, state) = batched_state("health_batched");

    // 200 OK: a real 1-token generation completes through the scheduler.
    let (st, v) = get(&state, "/health_generate").await;
    assert_eq!(st, StatusCode::OK, "{v}");
    assert_eq!(v["status"], "ok");
    assert_eq!(v["generated_tokens"], 1);
    assert_eq!(v["timeout_ms"], 10_000);
    assert!(v["elapsed_ms"].as_u64().is_some());

    // Query validation and clamping.
    let (st, _) = get(&state, "/health_generate?timeout_ms=abc").await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    let (st, v) = get(&state, "/health_generate?timeout_ms=1").await;
    assert_eq!((st, v["timeout_ms"].as_u64()), (StatusCode::OK, Some(100)));
    let (_, v) = get(&state, "/health_generate?foo=1&timeout_ms=99999999").await;
    assert_eq!(v["timeout_ms"], 120_000);

    // 503 timeout: the engine accepts the sequence but never produces a token.
    set_mode(&dir, "hang");
    let probe = tokio::spawn({
        let state = state.clone();
        async move { get(&state, "/health_generate?timeout_ms=300").await }
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    // `/health` stays responsive while the probe is stuck.
    let t0 = Instant::now();
    let (st, v) = get(&state, "/health").await;
    assert_eq!((st, v["status"].as_str()), (StatusCode::OK, Some("ok")));
    assert!(t0.elapsed() < Duration::from_millis(100));
    assert!(!probe.is_finished());
    let (st, v) = probe.await.unwrap();
    assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(v["status"], "unhealthy");
    assert!(v["error"].as_str().unwrap().contains("did not complete within 300 ms"), "{v}");
    let elapsed = v["elapsed_ms"].as_u64().unwrap();
    assert!((300..2_000).contains(&elapsed), "elapsed_ms={elapsed}");
    // Cancellation on timeout releases the sequence slot and, after the scheduler dropped the
    // probe, its probe slot.
    wait_for_no_live_slots(&dir).await;
    wait_for_probes_drained(&state).await;

    // Recovery once the engine produces tokens again.
    set_mode(&dir, "ok");
    let (st, _) = get(&state, "/health_generate").await;
    assert_eq!(st, StatusCode::OK);

    // 503 backend error (non-fatal): reported by the probe, `/health` stays 200.
    set_mode(&dir, "error");
    let (st, v) = get(&state, "/health_generate").await;
    assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE);
    assert!(v["error"].as_str().unwrap().contains("kimi_fast_seq_acquire failed"), "{v}");
    assert_eq!(get(&state, "/health").await.0, StatusCode::OK);

    // 503 fatal device error: latches the engine unhealthy for every later probe.
    set_mode(&dir, "fatal");
    let (st, v) = get(&state, "/health_generate").await;
    assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE);
    assert!(v["error"].as_str().unwrap().contains("failed: -3"), "{v}");
    assert_eq!(get(&state, "/health").await.0, StatusCode::SERVICE_UNAVAILABLE);
    set_mode(&dir, "ok");
    let t0 = Instant::now();
    let (st, v) = get(&state, "/health_generate").await;
    assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE);
    assert!(v["error"].as_str().unwrap().contains("engine unhealthy"), "{v}");
    assert!(t0.elapsed() < Duration::from_secs(1));

    wait_for_no_live_slots(&dir).await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn health_generate_and_tool_streams_under_concurrent_load() {
    let (dir, state) = batched_state("health_load");

    let mut tasks = Vec::new();
    for i in 0..24usize {
        let state = state.clone();
        tasks.push(tokio::spawn(async move {
            // Probes: i = 0, 6, 12, 18 -> exactly the probe cap, so none is rejected as busy.
            match i % 6 {
                0 => {
                    let (st, v) = get(&state, "/health_generate?timeout_ms=5000").await;
                    assert_eq!(st, StatusCode::OK, "{v}");
                }
                1 | 3 | 5 => {
                    let (st, sse) = post_chat(&state, &tool_request(true, 512)).await;
                    assert_eq!(st, StatusCode::OK);
                    let s = summarize_sse(&sse);
                    assert_eq!(s.calls.len(), 2);
                    assert_eq!(s.calls[0].arguments, CALL0_ARGS);
                    assert_eq!(s.calls[1].arguments, CALL1_ARGS);
                    assert_eq!(s.finish_reason.as_deref(), Some("tool_calls"));
                }
                _ => {
                    let (st, body) = post_chat(&state, &tool_request(false, 512)).await;
                    assert_eq!(st, StatusCode::OK);
                    let v: Value = serde_json::from_str(&body).unwrap();
                    let calls = v["choices"][0]["message"]["tool_calls"].as_array().unwrap();
                    assert_eq!(calls[0]["function"]["arguments"], CALL0_ARGS);
                    assert_eq!(calls[1]["function"]["arguments"], CALL1_ARGS);
                }
            }
        }));
    }
    for t in tasks {
        t.await.unwrap();
    }
    wait_for_no_live_slots(&dir).await;

    // Probes that time out while competing with live traffic must not leak slots either.
    set_mode(&dir, "hang");
    let mut probes = Vec::new();
    for _ in 0..8 {
        let state = state.clone();
        probes.push(tokio::spawn(async move {
            get(&state, "/health_generate?timeout_ms=150").await.0
        }));
    }
    for p in probes {
        assert_eq!(p.await.unwrap(), StatusCode::SERVICE_UNAVAILABLE);
    }
    wait_for_no_live_slots(&dir).await;
    wait_for_probes_drained(&state).await;
    set_mode(&dir, "ok");
    assert_eq!(get(&state, "/health_generate").await.0, StatusCode::OK);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn health_generate_single_stream_ok_timeout_and_fatal() {
    let dir = temp_dir("health_single");
    let vocab = build_vocab();
    let first = vocab.id(b"Hello");
    let lib = compile(
        &dir,
        "mock_health_single",
        &MOCK_SINGLE_SRC.replace("@FIRST_TOKEN@", &first.to_string()),
    );
    let state = open_state(&dir, &lib, vocab);
    assert!(!state.engine.supports_batching());

    let (st, v) = get(&state, "/health_generate").await;
    assert_eq!(st, StatusCode::OK, "{v}");
    assert_eq!(v["generated_tokens"], 1);

    // Slow engine: probe times out with 503 while `/health` stays responsive.
    set_mode(&dir, "slow");
    let probe = tokio::spawn({
        let state = state.clone();
        async move { get(&state, "/health_generate?timeout_ms=150").await }
    });
    tokio::time::sleep(Duration::from_millis(40)).await;
    let t0 = Instant::now();
    assert_eq!(get(&state, "/health").await.0, StatusCode::OK);
    assert!(t0.elapsed() < Duration::from_millis(100));
    let (st, v) = probe.await.unwrap();
    assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE);
    assert!(v["error"].as_str().unwrap().contains("did not complete"), "{v}");
    // The timed-out probe is still inside the native call, so it keeps its probe slot.
    assert_eq!(state.health_probes_in_flight(), 1);

    // The stuck generation still holds the engine; the next probe waits for it and succeeds.
    set_mode(&dir, "ok");
    let (st, v) = get(&state, "/health_generate?timeout_ms=5000").await;
    assert_eq!(st, StatusCode::OK, "{v}");
    wait_for_probes_drained(&state).await;

    // Fatal device error -> 503 from the probe and from `/health`.
    set_mode(&dir, "fatal");
    let (st, v) = get(&state, "/health_generate").await;
    assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE);
    assert!(v["error"].as_str().unwrap().contains("kimi_fast_prefill_chunk failed: -3"), "{v}");
    assert_eq!(get(&state, "/health").await.0, StatusCode::SERVICE_UNAVAILABLE);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn health_generate_rejects_excess_probes_and_holds_slots_until_engine_drains() {
    let (dir, state) = batched_state("health_saturate");

    // Stall the native batch step: probes get admitted or queued but never finish.
    let _unblock = UnblockOnDrop(dir.clone());
    set_mode(&dir, "block");
    let mut probes = Vec::new();
    for _ in 0..HEALTH_GENERATE_MAX_CONCURRENT {
        let state = state.clone();
        probes.push(tokio::spawn(async move {
            get(&state, "/health_generate?timeout_ms=200").await
        }));
    }
    wait_for_probes_in_flight(&state, HEALTH_GENERATE_MAX_CONCURRENT).await;

    // Cap saturated: an excess probe is rejected at once instead of waiting on a semaphore.
    let t0 = Instant::now();
    let (st, v) = get(&state, "/health_generate?timeout_ms=120000").await;
    assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE, "{v}");
    assert_eq!(v["status"], "unhealthy");
    assert!(v["error"].as_str().unwrap().contains("too many health probes"), "{v}");
    assert!(t0.elapsed() < Duration::from_millis(100), "{:?}", t0.elapsed());
    let t0 = Instant::now();
    assert_eq!(get(&state, "/health").await.0, StatusCode::OK);
    assert!(t0.elapsed() < Duration::from_millis(100));

    for p in probes {
        let (st, v) = p.await.unwrap();
        assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE);
        assert!(v["error"].as_str().unwrap().contains("did not complete within 200 ms"), "{v}");
    }
    // The HTTP side gave up, but the scheduler is still stuck inside the native call and has
    // not dropped the probes: their slots stay held, so new probes cannot pile up behind it.
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(state.health_probes_in_flight(), HEALTH_GENERATE_MAX_CONCURRENT);
    let t0 = Instant::now();
    let (st, v) = get(&state, "/health_generate").await;
    assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE);
    assert!(v["error"].as_str().unwrap().contains("too many health probes"), "{v}");
    assert!(t0.elapsed() < Duration::from_millis(100));

    // Once the native call returns, the scheduler sweeps the cancelled probes and frees slots.
    set_mode(&dir, "ok");
    wait_for_probes_drained(&state).await;
    wait_for_no_live_slots(&dir).await;
    let (st, v) = get(&state, "/health_generate").await;
    assert_eq!(st, StatusCode::OK, "{v}");
    wait_for_probes_drained(&state).await;

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn priority_probes_cannot_starve_queued_regular_requests() {
    // One sequence slot: every admission decision is observable in the acquire log.
    let (dir, state) = batched_state_with_slots("health_fair", Some(1));
    let regular = |max_tokens: usize| {
        json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": max_tokens,
            "stream": false,
        })
    };

    // R1 occupies the only slot while the native step is stalled.
    let _unblock = UnblockOnDrop(dir.clone());
    set_mode(&dir, "block");
    let r1 = tokio::spawn({
        let state = state.clone();
        async move { post_chat(&state, &regular(64)).await }
    });
    let deadline = Instant::now() + Duration::from_secs(5);
    while stat(&dir, "live") != 1 {
        assert!(Instant::now() < deadline, "R1 was not admitted");
        tokio::time::sleep(Duration::from_millis(2)).await;
    }

    // Queue R2 first, then a full backlog of probes that jump ahead of it.
    let r2 = tokio::spawn({
        let state = state.clone();
        async move { post_chat(&state, &regular(65)).await }
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    let mut probes = Vec::new();
    for _ in 0..HEALTH_GENERATE_MAX_CONCURRENT {
        let state = state.clone();
        probes.push(tokio::spawn(async move {
            get(&state, "/health_generate?timeout_ms=10000").await
        }));
    }
    wait_for_probes_in_flight(&state, HEALTH_GENERATE_MAX_CONCURRENT).await;
    tokio::time::sleep(Duration::from_millis(100)).await;

    set_mode(&dir, "ok");
    for r in [r1, r2] {
        let (st, body) = r.await.unwrap();
        assert_eq!(st, StatusCode::OK, "{body}");
    }
    for p in probes {
        let (st, v) = p.await.unwrap();
        assert_eq!(st, StatusCode::OK, "{v}");
    }

    // Admission order on the single slot: R1, then at most two probes, then the waiting R2,
    // then the remaining probes (without the cap R2 would only run after all four probes).
    let log: Vec<u32> = std::fs::read_to_string(dir.join("acquire_log"))
        .unwrap()
        .lines()
        .map(|l| l.parse().unwrap())
        .collect();
    assert_eq!(log, [64, 1, 1, 65, 1, 1], "acquire order (max_tokens)");

    wait_for_no_live_slots(&dir).await;
    wait_for_probes_drained(&state).await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn second_tool_call_truncated_in_header_reports_length_in_both_modes() {
    let (dir, state) = batched_state("tool_header_cut");

    // The tool script's second call starts at token 56 (`<|open|>`) and its header `<|sep|>`
    // is token 60: cuts at 57..=60 end inside the second call's open tag or header.
    for max_tokens in 57usize..=60 {
        let (st, sse) = post_chat(&state, &tool_request(true, max_tokens)).await;
        assert_eq!(st, StatusCode::OK);
        let stream = summarize_sse(&sse);
        let (st, sync) = post_chat(&state, &tool_request(false, max_tokens)).await;
        assert_eq!(st, StatusCode::OK);
        assert_parity(&stream, &sync);
        assert_eq!(
            stream.finish_reason.as_deref(),
            Some("length"),
            "max_tokens={max_tokens}: a truncated second call must not report tool_calls"
        );
        assert_eq!(stream.calls.len(), 1, "max_tokens={max_tokens}: partial header not reported");
        assert_eq!(stream.calls[0].arguments, CALL0_ARGS);
    }

    // Control: the first call is complete and the second call's header was parsed (61 tokens);
    // the second call is unclosed, so the result is still `length`.
    let (_, sse) = post_chat(&state, &tool_request(true, 61)).await;
    let stream = summarize_sse(&sse);
    assert_eq!(stream.finish_reason.as_deref(), Some("length"));
    assert_eq!(stream.calls.len(), 2);

    wait_for_no_live_slots(&dir).await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn stop_parameter_count_and_length_are_bounded() {
    let (dir, state) = batched_state("stop_limits");
    let chat = |stop: Value| json!({"messages": [{"role": "user", "content": "Hi"}], "stop": stop});
    let at_limit = vec!["x".repeat(MAX_STOP_SEQUENCE_BYTES); MAX_STOP_SEQUENCES];
    let (st, body) = post_chat(&state, &chat(json!(at_limit))).await;
    assert_eq!(st, StatusCode::OK, "{body}");

    let too_many = vec!["x"; MAX_STOP_SEQUENCES + 1];
    let too_long = "x".repeat(MAX_STOP_SEQUENCE_BYTES + 1);
    for stop in [json!(too_many), json!(too_long), json!(["ok", too_long])] {
        let (st, body) = post_chat(&state, &chat(stop.clone())).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "stop={stop}: {body}");
        let raw = serde_json::to_vec(&json!({"prompt": "Hi", "stop": stop})).unwrap();
        let resp = dispatch(Method::POST, "/v1/completions", &raw, state.clone()).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }
    wait_for_no_live_slots(&dir).await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn acquire_overload_rejects_one_request_and_keeps_the_engine_healthy() {
    let (dir, state) = batched_state("host_oom");
    let chat = json!({"messages": [{"role": "user", "content": "Hi"}]});
    for mode in ["hostoom", "kvcap"] {
        set_mode(&dir, mode);
        let (st, body) = post_chat(&state, &chat).await;
        assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["error"]["type"], "overloaded", "{v}");
        let raw = serde_json::to_vec(&json!({"prompt": "Hi"})).unwrap();
        let resp = dispatch(Method::POST, "/v1/completions", &raw, state.clone()).await;
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    }
    for (path, body) in [
        ("/v1/chat/completions", json!({"stream": true, "messages": [{"role": "user", "content": "Hi"}]})),
        ("/v1/completions", json!({"stream": true, "prompt": "Hi"})),
    ] {
        let resp = dispatch(Method::POST, path, &serde_json::to_vec(&body).unwrap(), state.clone()).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let sse = resp.into_body().collect().await.unwrap().to_bytes();
        let text = std::str::from_utf8(&sse).unwrap();
        assert!(text.contains(r#""type":"overloaded""#) && text.ends_with("data: [DONE]\n\n"), "{text}");
    }
    assert_eq!(get(&state, "/health").await.0, StatusCode::OK);
    assert_eq!(stat(&dir, "acquires"), 0, "no sequence was acquired");

    set_mode(&dir, "ok");
    let (st, body) = post_chat(&state, &chat).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    wait_for_no_live_slots(&dir).await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn image_and_unknown_content_parts_are_rejected() {
    let (dir, state) = batched_state("media_parts");
    let image = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}});
    let audio = json!({"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}});
    for (part, needle) in [(image, "text-only"), (audio, "unsupported content part")] {
        for stream in [false, true] {
            let req = json!({
                "messages": [{"role": "user", "content": [{"type": "text", "text": "Describe"}, part]}],
                "stream": stream,
            });
            let (st, body) = post_chat(&state, &req).await;
            assert_eq!(st, StatusCode::BAD_REQUEST, "{body}");
            let v: Value = serde_json::from_str(&body).unwrap();
            let msg = v["error"]["message"].as_str().unwrap();
            assert!(msg.contains(needle), "{msg}");
        }
    }
    let (st, body) = post_chat(
        &state,
        &json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}]}),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{body}");
    assert_eq!(stat(&dir, "acquires"), 1);
    wait_for_no_live_slots(&dir).await;
    let _ = std::fs::remove_dir_all(&dir);
}

async fn write_all(stream: &tokio::net::TcpStream, mut data: &[u8]) {
    while !data.is_empty() {
        stream.writable().await.unwrap();
        match stream.try_write(data) {
            Ok(n) => data = &data[n..],
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {}
            Err(e) => panic!("write: {e}"),
        }
    }
}

/// Reads some bytes; returns 0 once the peer has closed (or reset) the connection.
async fn read_some(stream: &tokio::net::TcpStream, buf: &mut [u8]) -> usize {
    loop {
        stream.readable().await.unwrap();
        match stream.try_read(buf) {
            Ok(n) => return n,
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {}
            Err(_) => return 0,
        }
    }
}

/// Reads one `Content-Length` response from a keep-alive connection.
async fn read_one_response(stream: &tokio::net::TcpStream) -> String {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        let text = String::from_utf8_lossy(&buf).to_string();
        if let Some((head, body)) = text.split_once("\r\n\r\n") {
            let len = head
                .to_ascii_lowercase()
                .lines()
                .find_map(|l| l.strip_prefix("content-length: ")?.trim().parse::<usize>().ok())
                .expect("content-length");
            if body.len() >= len {
                return text;
            }
        }
        let n = read_some(stream, &mut chunk).await;
        assert!(n > 0, "connection closed mid-response: {text}");
        buf.extend_from_slice(&chunk[..n]);
    }
}

/// Reads until the server closes the connection and returns what was received.
async fn read_until_closed(stream: &tokio::net::TcpStream, limit: Duration) -> String {
    let mut out = Vec::new();
    let mut chunk = [0u8; 4096];
    tokio::time::timeout(limit, async {
        loop {
            let n = read_some(stream, &mut chunk).await;
            if n == 0 {
                break;
            }
            out.extend_from_slice(&chunk[..n]);
        }
    })
    .await
    .expect("server did not close the connection in time");
    String::from_utf8_lossy(&out).to_string()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn connection_timeouts_close_stalled_clients_but_not_long_responses() {
    use tokio::net::{TcpListener, TcpStream};

    let (dir, state) = batched_state("conn_timeouts");
    let timeouts = ConnTimeouts {
        header_read: Duration::from_millis(300),
        body_read: Duration::from_millis(300),
        write_progress: Duration::from_millis(300),
    };
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (_shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
    let server_state = state.clone();
    let server = tokio::spawn(async move {
        loop {
            let (stream, _) = listener.accept().await.unwrap();
            tokio::spawn(serve_connection(
                stream,
                server_state.clone(),
                timeouts,
                shutdown_rx.clone(),
            ));
        }
    });

    // An idle keep-alive connection is closed after the header timeout.
    let idle = TcpStream::connect(addr).await.unwrap();
    write_all(&idle, b"GET /health HTTP/1.1\r\nHost: t\r\n\r\n").await;
    assert!(read_one_response(&idle).await.starts_with("HTTP/1.1 200"));
    let started = Instant::now();
    assert_eq!(read_until_closed(&idle, Duration::from_secs(5)).await, "");
    assert!(started.elapsed() >= Duration::from_millis(200));

    // A client that never finishes its request head is disconnected.
    let slow_head = TcpStream::connect(addr).await.unwrap();
    write_all(&slow_head, b"GET /health HTTP/1.1\r\nHost:").await;
    let _ = read_until_closed(&slow_head, Duration::from_secs(5)).await;

    // A body that stalls gets 408 and frees its in-flight slot.
    let slow_body = TcpStream::connect(addr).await.unwrap();
    write_all(
        &slow_body,
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\nContent-Length: 100\r\n\r\n{\"messages\"",
    )
    .await;
    let resp = read_until_closed(&slow_body, Duration::from_secs(5)).await;
    assert!(resp.starts_with("HTTP/1.1 408"), "{resp}");
    assert_eq!(state.requests_in_flight(), 0);

    // Generations that outlast every connection timeout complete normally.
    set_mode(&dir, "block");
    let _unblock = UnblockOnDrop(dir.clone());
    let mut long = Vec::new();
    for stream in [true, false] {
        let body = serde_json::to_string(&json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": stream,
        }))
        .unwrap();
        let conn = TcpStream::connect(addr).await.unwrap();
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        write_all(&conn, req.as_bytes()).await;
        long.push(tokio::spawn(async move {
            read_until_closed(&conn, Duration::from_secs(10)).await
        }));
    }
    tokio::time::sleep(Duration::from_millis(1000)).await;
    assert_eq!(state.requests_in_flight(), 2);
    set_mode(&dir, "ok");
    let sse = long.remove(0).await.unwrap();
    assert!(sse.starts_with("HTTP/1.1 200"), "{sse}");
    assert!(sse.contains("Hello") && sse.contains("data: [DONE]"), "{sse}");
    let sync = long.remove(0).await.unwrap();
    assert!(sync.starts_with("HTTP/1.1 200"), "{sync}");
    assert!(sync.contains("\"content\":\"Hello!\""), "{sync}");

    server.abort();
    wait_for_no_live_slots(&dir).await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn health_generate_reports_busy_when_every_slot_is_taken_but_the_engine_steps() {
    let (dir, state) = batched_state_with_slots("health_busy", Some(1));

    // A regular request holds the only slot; in `hang` mode its steps succeed but never finish.
    set_mode(&dir, "hang");
    let long = tokio::spawn({
        let state = state.clone();
        async move {
            let body = json!({"messages": [{"role": "user", "content": "Hi"}], "stream": false});
            post_chat(&state, &body).await
        }
    });
    let deadline = Instant::now() + Duration::from_secs(5);
    while stat(&dir, "live") != 1 {
        assert!(Instant::now() < deadline, "regular request was not admitted");
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    let (st, v) = get(&state, "/health_generate?timeout_ms=300").await;
    assert_eq!(st, StatusCode::OK, "{v}");
    assert_eq!(v["status"], "busy");
    assert!(v["detail"].as_str().unwrap().contains("batch steps"), "{v}");

    // A stalled native step is not progress: the probe still fails.
    let _unblock = UnblockOnDrop(dir.clone());
    set_mode(&dir, "block");
    tokio::time::sleep(Duration::from_millis(100)).await;
    let (st, v) = get(&state, "/health_generate?timeout_ms=300").await;
    assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE, "{v}");
    assert!(v["error"].as_str().unwrap().contains("did not complete within 300 ms"), "{v}");

    set_mode(&dir, "ok");
    long.abort();
    wait_for_probes_drained(&state).await;
    wait_for_no_live_slots(&dir).await;
    let (st, v) = get(&state, "/health_generate").await;
    assert_eq!((st, v["status"].as_str()), (StatusCode::OK, Some("ok")), "{v}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn health_probe_kv_refusal_waits_for_incumbent_progress() {
    let (dir, state) = batched_state_with_slots("health_kvcap", Some(2));
    set_mode(&dir, "hang");
    let cancel = Arc::new(AtomicBool::new(false));
    let mut rx = submit_long(&state, cancel.clone());
    assert!(matches!(rx.recv().await, Some(BatchEvent::Admitted { .. })));
    set_mode(&dir, "kvcap");
    let (status, body) = get(&state, "/health_generate?timeout_ms=300").await;
    cancel.store(true, Ordering::Release);
    drop(rx);
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["status"], "busy");
    wait_for_no_live_slots(&dir).await;
    let (status, _) = get(&state, "/health_generate").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Submits a long prompt (`long_prefill_steps` applies) straight to the batch scheduler.
fn submit_long(
    state: &Arc<AppState>,
    cancel: Arc<AtomicBool>,
) -> tokio::sync::mpsc::Receiver<BatchEvent> {
    let params = BatchGenParams {
        prompt: vec![20; 4096],
        max_tokens: 64,
        stop_ids: Vec::new(),
        seed: 0,
        temperature: 0.0,
        top_p: 1.0,
        top_logprobs: None,
    };
    state.engine.submit_batch(params, cancel).unwrap()
}

/// Waits until the scheduler has run `n` more steps while `live` sequences were held.
async fn wait_for_steps(dir: &Path, live: u32, n: u32) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while stat(dir, "live") != live {
        assert!(Instant::now() < deadline, "expected {live} live sequences");
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    let start = stat(dir, "step_calls");
    while stat(dir, "step_calls") < start + n {
        assert!(Instant::now() < deadline, "the scheduler stopped stepping");
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
}

/// A long prompt prefilled alone returns from the engine after every chunk with no token. Between
/// chunks the scheduler answers a health probe, admits and completes a second request, and
/// honours a cancellation of the prefilling request; an uncancelled one still finishes.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn single_sequence_prefill_admits_probes_and_cancels_between_chunks() {
    let (dir, state) = batched_state("prefill_between_chunks");
    std::fs::write(dir.join("step_ms"), "10").unwrap();
    std::fs::write(dir.join("long_prefill_steps"), "60").unwrap();

    // A long prefill runs alone, one chunk per step, without producing a token.
    let cancel_a = Arc::new(AtomicBool::new(false));
    let mut rx_a = submit_long(&state, cancel_a.clone());
    assert!(matches!(rx_a.recv().await, Some(BatchEvent::Admitted { .. })));
    wait_for_steps(&dir, 1, 3).await;
    assert!(rx_a.try_recv().is_err(), "no token before the prefill ends");

    // A probe and a short request are served while it is still prefilling.
    let t0 = Instant::now();
    let (st, v) = get(&state, "/health_generate?timeout_ms=2000").await;
    assert_eq!((st, v["status"].as_str()), (StatusCode::OK, Some("ok")), "{v}");
    let chat = json!({"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 8});
    let (st, body) = post_chat(&state, &chat).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    assert!(t0.elapsed() < Duration::from_millis(500), "served behind the prefill");
    wait_for_steps(&dir, 1, 1).await;
    assert!(rx_a.try_recv().is_err(), "the long request is still prefilling");

    // Left alone, the long request completes normally.
    let mut tokens = 0usize;
    let done = tokio::time::timeout(Duration::from_secs(10), async {
        while let Some(ev) = rx_a.recv().await {
            match ev {
                BatchEvent::Tokens { tokens: t, .. } => tokens += t.len(),
                BatchEvent::Done { generated, .. } => return generated,
                other => panic!("unexpected event {other:?}"),
            }
        }
        panic!("stream closed without Done");
    })
    .await
    .unwrap();
    assert!(done > 0 && done == tokens);
    wait_for_no_live_slots(&dir).await;

    // A cancellation lands between chunks: the prefilling sequence is released at once.
    std::fs::write(dir.join("long_prefill_steps"), "1000000").unwrap();
    let cancel_b = Arc::new(AtomicBool::new(false));
    let mut rx_b = submit_long(&state, cancel_b.clone());
    assert!(matches!(rx_b.recv().await, Some(BatchEvent::Admitted { .. })));
    wait_for_steps(&dir, 1, 3).await;
    let t0 = Instant::now();
    cancel_b.store(true, Ordering::Release);
    state.engine.notify_cancel();
    wait_for_no_live_slots(&dir).await;
    assert!(t0.elapsed() < Duration::from_millis(500));
    let closed = tokio::time::timeout(Duration::from_secs(2), rx_b.recv()).await.unwrap();
    assert!(closed.is_none(), "a cancelled request gets no further events");
    assert!(state.engine.is_healthy());
    let _ = std::fs::remove_dir_all(&dir);
}

/// Serves exactly one connection on a listener with a small send buffer; the returned task
/// finishes when the server is done with that connection.
async fn serve_one_connection(
    state: &Arc<AppState>,
    timeouts: ConnTimeouts,
) -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
    let sock = tokio::net::TcpSocket::new_v4().unwrap();
    sock.set_send_buffer_size(65_536).unwrap();
    sock.bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let listener = sock.listen(4).unwrap();
    let addr = listener.local_addr().unwrap();
    let state = state.clone();
    let task = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        let (_shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
        serve_connection(stream, state, timeouts, shutdown_rx).await;
    });
    (addr, task)
}

/// Sends a completion whose echoed prompt makes a response of more than `len` bytes.
async fn request_large_response(addr: std::net::SocketAddr, len: usize) -> tokio::net::TcpStream {
    let sock = tokio::net::TcpSocket::new_v4().unwrap();
    sock.set_recv_buffer_size(65_536).unwrap();
    let conn = sock.connect(addr).await.unwrap();
    let body = serde_json::to_string(&json!({"prompt": "a".repeat(len), "echo": true, "max_tokens": 1}))
        .unwrap();
    let req = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    write_all(&conn, req.as_bytes()).await;
    conn
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn write_progress_deadline_drops_stalled_readers_but_not_slow_ones() {
    const LEN: usize = 1 << 20;
    let (dir, state) = batched_state("write_stall");
    let timeouts = ConnTimeouts {
        header_read: Duration::from_secs(10),
        body_read: Duration::from_secs(10),
        write_progress: Duration::from_millis(300),
    };

    // The client reads the response head, then stops reading but keeps the socket open.
    let (addr, server) = serve_one_connection(&state, timeouts).await;
    let conn = request_large_response(addr, LEN).await;
    let mut head = Vec::new();
    let mut chunk = [0u8; 16_384];
    while !head.windows(4).any(|w| w == b"\r\n\r\n") {
        let n = read_some(&conn, &mut chunk).await;
        assert!(n > 0, "no response head");
        head.extend_from_slice(&chunk[..n]);
    }
    assert!(head.starts_with(b"HTTP/1.1 200"), "{}", String::from_utf8_lossy(&head));
    let stalled_at = Instant::now();
    tokio::time::timeout(Duration::from_secs(5), server)
        .await
        .expect("a stalled reader must lose its connection")
        .unwrap();
    assert!(stalled_at.elapsed() >= Duration::from_millis(250));
    let rest = read_until_closed(&conn, Duration::from_secs(5)).await;
    assert!(head.len() + rest.len() < LEN, "the whole response was buffered: the test proves nothing");
    assert_eq!(state.requests_in_flight(), 0);

    // A client that keeps reading, with pauses shorter than the deadline, gets everything even
    // though the transfer takes longer than the deadline.
    let (addr, server) = serve_one_connection(&state, timeouts).await;
    let conn = request_large_response(addr, LEN).await;
    let started = Instant::now();
    let mut got = Vec::new();
    loop {
        let n = read_some(&conn, &mut chunk).await;
        if n == 0 {
            break;
        }
        got.extend_from_slice(&chunk[..n]);
        if got.ends_with(b"}") && got.windows(4).any(|w| w == b"\r\n\r\n") {
            let text = String::from_utf8_lossy(&got);
            let (head, body) = text.split_once("\r\n\r\n").unwrap();
            let len = head
                .to_ascii_lowercase()
                .lines()
                .find_map(|l| l.strip_prefix("content-length: ")?.trim().parse::<usize>().ok())
                .unwrap();
            if body.len() >= len {
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(started.elapsed() > Duration::from_millis(300), "transfer too fast to test the deadline");
    let text = String::from_utf8_lossy(&got);
    let body: Value = serde_json::from_str(text.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert!(body["choices"][0]["text"].as_str().unwrap().len() >= LEN);
    drop(conn);
    tokio::time::timeout(Duration::from_secs(5), server).await.unwrap().unwrap();

    wait_for_no_live_slots(&dir).await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn completions_serve_only_the_loaded_model_and_name_it() {
    let (dir, state) = batched_state("model_names");
    let post = |path: &'static str, body: Value| {
        let state = state.clone();
        async move {
            let raw = serde_json::to_vec(&body).unwrap();
            let resp = dispatch(Method::POST, path, &raw, state).await;
            let status = resp.status();
            let bytes = resp.into_body().collect().await.unwrap().to_bytes();
            (status, String::from_utf8(bytes.to_vec()).unwrap())
        }
    };
    let chat = |model: Option<&str>, stream: bool| {
        let mut v = json!({"messages": [{"role": "user", "content": "Hi"}], "stream": stream});
        if let Some(m) = model {
            v["model"] = json!(m);
        }
        v
    };
    let text = |model: Option<&str>, stream: bool| {
        let mut v = json!({"prompt": "Hi", "max_tokens": 4, "stream": stream});
        if let Some(m) = model {
            v["model"] = json!(m);
        }
        v
    };
    for stream in [false, true] {
        for (path, body) in [
            ("/v1/chat/completions", chat(Some("gpt-4o"), stream)),
            ("/v1/completions", text(Some("gpt-4o"), stream)),
        ] {
            let (st, body) = post(path, body).await;
            assert_eq!(st, StatusCode::NOT_FOUND, "{path}: {body}");
            assert!(body.contains("model not found: gpt-4o"), "{body}");
        }
        for model in [None, Some("kimi-k3.1-pro")] {
            for (path, body) in [
                ("/v1/chat/completions", chat(model, stream)),
                ("/v1/completions", text(model, stream)),
            ] {
                let (st, body) = post(path, body).await;
                assert_eq!(st, StatusCode::OK, "{path}: {body}");
                let first = body.strip_prefix("data: ").unwrap_or(&body);
                let first = first.split("\n\n").next().unwrap();
                let v: Value = serde_json::from_str(first).unwrap();
                assert_eq!(v["model"], "kimi-k3.1-pro", "{path}: {body}");
            }
        }
    }
    let (st, _) = get(&state, "/v1/models/gpt-4o").await;
    assert_eq!(st, StatusCode::NOT_FOUND);

    // Text-completion logprobs are not implemented: asking for them is a 400, not ignored.
    for lp in [json!(0), json!(5), json!(true)] {
        let (st, body) = post("/v1/completions", json!({"prompt": "Hi", "logprobs": lp})).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "logprobs={lp}: {body}");
        assert!(body.contains("logprobs is not supported on /v1/completions"), "{body}");
    }
    for lp in [Value::Null, json!(false)] {
        let (st, body) = post("/v1/completions", json!({"prompt": "Hi", "logprobs": lp})).await;
        assert_eq!(st, StatusCode::OK, "logprobs={lp}: {body}");
    }
    wait_for_no_live_slots(&dir).await;
    let _ = std::fs::remove_dir_all(&dir);
}

/// Reads an SSE response; once the first delta arrives, runs `after_first` (to change the
/// mock's behaviour mid-generation), then reads the rest.
async fn stream_chat_with(
    state: &Arc<AppState>,
    body: &Value,
    after_first: impl FnOnce(),
) -> String {
    let raw = serde_json::to_vec(body).unwrap();
    let resp = dispatch(Method::POST, "/v1/chat/completions", &raw, state.clone()).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let mut body = resp.into_body();
    let mut out = Vec::new();
    let mut hook = Some(after_first);
    while let Some(frame) = body.frame().await {
        let data = frame.unwrap().into_data().unwrap();
        out.extend_from_slice(&data);
        if out.windows(7).any(|w| w == b"\"delta\"") && String::from_utf8_lossy(&out).matches("data: ").count() >= 2 {
            if let Some(f) = hook.take() {
                f();
            }
        }
    }
    String::from_utf8(out).unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn rejected_batch_steps_are_retried_without_failing_the_stream() {
    let (dir, state) = batched_state("step_reject_retry");
    let (st, baseline_sync) = post_chat(&state, &tool_request(false, 512)).await;
    assert_eq!(st, StatusCode::OK);
    let baseline = summarize_sse(&post_chat(&state, &tool_request(true, 512)).await.1);

    // Two rejected steps in the middle of a stream: same output, engine healthy.
    let reject = dir.join("reject_steps");
    let sse = stream_chat_with(&state, &tool_request(true, 512), || {
        std::fs::write(&reject, "2").unwrap();
    })
    .await;
    let stream = summarize_sse(&sse);
    assert_eq!(stat(&dir, "rejects"), 2);
    assert_eq!(
        (&stream.reasoning, &stream.content, &stream.finish_reason),
        (&baseline.reasoning, &baseline.content, &baseline.finish_reason)
    );
    assert_eq!(stream.calls, baseline.calls);
    assert_parity(&stream, &baseline_sync);
    std::fs::write(&reject, "2").unwrap();
    let (st, sync) = post_chat(&state, &tool_request(false, 512)).await;
    assert_eq!(st, StatusCode::OK);
    let (got, want): (Value, Value) =
        (serde_json::from_str(&sync).unwrap(), serde_json::from_str(&baseline_sync).unwrap());
    assert_eq!((&got["choices"], &got["usage"]), (&want["choices"], &want["usage"]));
    assert_eq!(stat(&dir, "rejects"), 4);
    assert_eq!(get(&state, "/health").await.0, StatusCode::OK);
    wait_for_no_live_slots(&dir).await;
    assert_eq!(stat(&dir, "release_calls"), stat(&dir, "releases"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn persistently_rejected_steps_end_the_request_cleanly() {
    let (dir, state) = batched_state("step_reject_forever");
    let reject = dir.join("reject_steps");
    let chat = json!({"messages": [{"role": "user", "content": "Hi"}], "stream": false});

    // Rejected from the first step: no output, so a retryable 503 (an error event when streamed).
    std::fs::write(&reject, "1000000").unwrap();
    let started = Instant::now();
    let (st, body) = post_chat(&state, &chat).await;
    assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert!(body.contains("no capacity to continue"), "{body}");
    let rejects = stat(&dir, "rejects");
    assert!((3..=8).contains(&rejects), "rejected steps must back off, not spin: {rejects}");
    assert!(started.elapsed() < Duration::from_secs(5));
    let mut streamed = chat.clone();
    streamed["stream"] = json!(true);
    let (st, sse) = post_chat(&state, &streamed).await;
    assert_eq!(st, StatusCode::OK);
    assert!(sse.contains("no capacity to continue") && sse.ends_with("data: [DONE]\n\n"), "{sse}");

    // Rejected after output was produced: the stream ends with finish_reason "length".
    std::fs::remove_file(&reject).unwrap();
    let sse = stream_chat_with(&state, &tool_request(true, 512), || {
        std::fs::write(&reject, "1000000").unwrap();
    })
    .await;
    let stream = summarize_sse(&sse);
    assert_eq!(stream.finish_reason.as_deref(), Some("length"), "{sse}");

    // Every sequence was released exactly once and the engine still serves requests.
    std::fs::remove_file(&reject).unwrap();
    assert_eq!(get(&state, "/health").await.0, StatusCode::OK);
    let (st, body) = post_chat(&state, &chat).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    wait_for_no_live_slots(&dir).await;
    assert_eq!(stat(&dir, "release_calls"), stat(&dir, "acquires"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn failed_release_then_not_found_marks_the_engine_unhealthy() {
    let (dir, state) = batched_state("release_fault");
    let chat = json!({"messages": [{"role": "user", "content": "Hi"}]});
    // A release that fails once and then succeeds leaves the engine healthy.
    set_mode(&dir, "releaseonce");
    let (st, body) = post_chat(&state, &chat).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    wait_for_no_live_slots(&dir).await;
    assert_eq!(get(&state, "/health").await.0, StatusCode::OK);

    // A release that retires the sequence and still reports an error: the retry finds nothing.
    // That is not a clean release, and nothing is released again after it.
    set_mode(&dir, "releasefail");
    let (st, body) = post_chat(&state, &chat).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let deadline = Instant::now() + Duration::from_secs(5);
    while get(&state, "/health").await.0 != StatusCode::SERVICE_UNAVAILABLE {
        assert!(Instant::now() < deadline, "engine stayed healthy");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let calls = stat(&dir, "release_calls");
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(stat(&dir, "release_calls"), calls, "a failed release must not be retried in a loop");
    let (st, _) = post_chat(&state, &chat).await;
    assert_eq!(st, StatusCode::INTERNAL_SERVER_ERROR);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn batch_results_for_sequences_never_submitted_fail_closed() {
    let (dir, state) = batched_state("bad_seq_id");
    set_mode(&dir, "badid");
    let (st, body) = post_chat(&state, &json!({"messages": [{"role": "user", "content": "Hi"}]})).await;
    assert_eq!(st, StatusCode::INTERNAL_SERVER_ERROR, "{body}");
    assert!(body.contains("was not submitted"), "{body}");
    assert_eq!(get(&state, "/health").await.0, StatusCode::SERVICE_UNAVAILABLE);
    wait_for_no_live_slots(&dir).await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn admission_waits_for_capacity_without_resending_the_prompt_every_step() {
    let (dir, state) = batched_state("admission_gate");
    let completion = |prompt: String| {
        let state = state.clone();
        async move {
            let raw = serde_json::to_vec(&json!({"prompt": prompt, "max_tokens": 4})).unwrap();
            let resp = dispatch(Method::POST, "/v1/completions", &raw, state).await;
            let status = resp.status();
            let bytes = resp.into_body().collect().await.unwrap().to_bytes();
            (status, String::from_utf8(bytes.to_vec()).unwrap())
        }
    };
    // A holds a slot and keeps the engine stepping without finishing.
    set_mode(&dir, "hang");
    let a = tokio::spawn({
        let state = state.clone();
        async move { post_chat(&state, &json!({"messages": [{"role": "user", "content": "Hi"}]})).await }
    });
    let deadline = Instant::now() + Duration::from_secs(5);
    while stat(&dir, "live") != 1 {
        assert!(Instant::now() < deadline, "A was not admitted");
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    set_mode(&dir, "ok");
    // Prompts longer than 16 tokens do not fit while a sequence is live.
    std::fs::write(dir.join("admit_limit"), "16").unwrap();
    let b = tokio::spawn(completion("x ".repeat(200)));
    tokio::time::sleep(Duration::from_millis(400)).await;
    let attempts = stat(&dir, "calls") - 1;
    assert!(
        (1..=6).contains(&attempts),
        "a rejected request must wait for capacity, not retry every step: {attempts} attempts"
    );
    // A short request behind it is admitted meanwhile.
    let (st, body) = tokio::time::timeout(Duration::from_secs(5), completion("x".into()))
        .await
        .expect("a request that fits must not wait behind a blocked one");
    assert_eq!(st, StatusCode::OK, "{body}");
    assert!(!b.is_finished());
    // Once A goes away, B is admitted.
    a.abort();
    let (st, body) = tokio::time::timeout(Duration::from_secs(5), b).await.unwrap().unwrap();
    assert_eq!(st, StatusCode::OK, "{body}");
    wait_for_no_live_slots(&dir).await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn single_stream_requests_are_greedy_whatever_the_boot_temperature() {
    let dir = temp_dir("single_greedy");
    let vocab = build_vocab();
    let first = vocab.id(b"Hello");
    let lib = compile(
        &dir,
        "mock_single_greedy",
        &MOCK_SINGLE_SRC.replace("@FIRST_TOKEN@", &first.to_string()),
    );
    std::fs::write(dir.join("boot_temp"), "0.7").unwrap();
    let state = open_state(&dir, &lib, vocab);
    assert!(!state.engine.supports_batching());
    for _ in 0..2 {
        let raw = serde_json::to_vec(&json!({"prompt": "Hi", "temperature": 0, "max_tokens": 4})).unwrap();
        let resp = dispatch(Method::POST, "/v1/completions", &raw, state.clone()).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["choices"][0]["text"], "Hello", "{v}");
    }
    let calls = std::fs::read_to_string(dir.join("sampling_calls")).unwrap();
    assert_eq!(calls.trim(), "1", "greedy mode is set once, not per request");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn single_stream_context_is_the_native_single_stream_limit() {
    let dir = temp_dir("single_ctx");
    let vocab = build_vocab();
    let first = vocab.id(b"Hello");
    let lib = compile(
        &dir,
        "mock_single_ctx",
        &MOCK_SINGLE_SRC.replace("@FIRST_TOKEN@", &first.to_string()),
    );
    let engine = FastEngine::open(
        KimiFastLib::load(Some(&lib)).unwrap(),
        &InitParams {
            rank: 0,
            world_size: 6,
            max_context: 1_048_576,
            max_batch_rows: 1536,
            enable_ec_mxfp8: false,
            enable_dspark: false,
            enable_l2_prefetch: false,
            pack_path: &dir,
            rdma_devs: "",
            peers: "",
            spec_len: 1,
            tree_budget: None,
        },
    )
    .unwrap();
    let state = Arc::new(AppState::new("kimi-k3.1-pro".into(), 1_048_576, 1_048_576, engine, vocab.tokenizer));
    let (_, models) = get(&state, "/v1/models").await;
    assert_eq!(models["data"][0]["max_model_len"], 4096);
    let long = serde_json::to_vec(&json!({"prompt": "x ".repeat(5000), "max_tokens": 4})).unwrap();
    let resp = dispatch(Method::POST, "/v1/completions", &long, state.clone()).await;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let short = serde_json::to_vec(&json!({"prompt": "Hi", "max_tokens": 4})).unwrap();
    let resp = dispatch(Method::POST, "/v1/completions", &short, state.clone()).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Starts a streamed chat request; the receiver fires once its first delta has arrived.
fn spawn_stream(
    state: &Arc<AppState>,
    body: Value,
) -> (tokio::task::JoinHandle<String>, tokio::sync::oneshot::Receiver<()>) {
    let (tx, rx) = tokio::sync::oneshot::channel();
    let state = state.clone();
    let task = tokio::spawn(async move {
        stream_chat_with(&state, &body, move || {
            let _ = tx.send(());
        })
        .await
    });
    (task, rx)
}

async fn wait_for_stat(dir: &Path, key: &str, at_least: u32) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while stat(dir, key) == u32::MAX || stat(dir, key) < at_least {
        assert!(Instant::now() < deadline, "{key} never reached {at_least}");
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_step_that_fails_after_the_forward_is_fatal_at_once() {
    let (dir, state) = batched_state("step_fault");
    let mode_dir = dir.clone();
    let sse = stream_chat_with(&state, &tool_request(true, 512), move || {
        set_mode(&mode_dir, "stepfault");
    })
    .await;
    assert!(sse.contains("kimi_fast_batch_step failed: -12"), "{sse}");
    assert!(sse.ends_with("data: [DONE]\n\n"));
    assert_eq!(get(&state, "/health").await.0, StatusCode::SERVICE_UNAVAILABLE);
    wait_for_no_live_slots(&dir).await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cancelling_the_last_sequence_during_step_backoff_admits_the_queued_request() {
    let (dir, state) = batched_state("backoff_cancel");
    let reject = dir.join("reject_seq");
    std::fs::write(&reject, "0").unwrap();
    let chat = json!({"messages": [{"role": "user", "content": "Hi"}]});
    let a = tokio::spawn({
        let state = state.clone();
        let chat = chat.clone();
        async move { post_chat(&state, &chat).await }
    });
    wait_for_stat(&dir, "rejects", 2).await;
    // Queued while steps are rejected: nothing is admitted meanwhile.
    let b = tokio::spawn({
        let state = state.clone();
        async move {
            let raw = serde_json::to_vec(&json!({"prompt": "Hi", "max_tokens": 4})).unwrap();
            let resp = dispatch(Method::POST, "/v1/completions", &raw, state).await;
            let status = resp.status();
            let bytes = resp.into_body().collect().await.unwrap().to_bytes();
            (status, String::from_utf8(bytes.to_vec()).unwrap())
        }
    });
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert!(!b.is_finished());
    assert_eq!(stat(&dir, "calls"), 1, "no admission attempt while steps are rejected");
    a.abort();
    std::fs::remove_file(&reject).unwrap();
    let (st, body) = tokio::time::timeout(Duration::from_secs(5), b).await.unwrap().unwrap();
    assert_eq!(st, StatusCode::OK, "{body}");
    assert_eq!(stat(&dir, "calls"), 2, "the queued request reached the engine");
    wait_for_no_live_slots(&dir).await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cancellation_during_a_rejected_step_is_not_held_by_the_backoff() {
    let (dir, state) = batched_state("cancel_in_call");
    std::fs::write(dir.join("step_ms"), "150").unwrap();
    std::fs::write(dir.join("reject_seq"), "0").unwrap();
    let a = tokio::spawn({
        let state = state.clone();
        async move { post_chat(&state, &json!({"messages": [{"role": "user", "content": "Hi"}]})).await }
    });
    // After three rejections the next one is followed by a 400 ms backoff.
    wait_for_stat(&dir, "rejects", 3).await;
    let calls = stat(&dir, "step_calls");
    wait_for_stat(&dir, "step_calls", calls + 1).await;
    // Cancel while the native call that will return the rejection is running.
    let cancelled_at = Instant::now();
    a.abort();
    wait_for_no_live_slots(&dir).await;
    let waited = cancelled_at.elapsed();
    assert!(waited < Duration::from_millis(380), "release waited for the backoff: {waited:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_probe_during_step_backoff_reports_busy() {
    let (dir, state) = batched_state("probe_backoff");
    let reject = dir.join("reject_seq");
    std::fs::write(&reject, "0").unwrap();
    let a = tokio::spawn({
        let state = state.clone();
        async move { post_chat(&state, &json!({"messages": [{"role": "user", "content": "Hi"}]})).await }
    });
    wait_for_stat(&dir, "rejects", 1).await;
    let (st, v) = get(&state, "/health_generate?timeout_ms=200").await;
    assert_eq!(st, StatusCode::OK, "{v}");
    assert_eq!(v["status"], "busy", "{v}");
    a.abort();
    std::fs::remove_file(&reject).unwrap();
    wait_for_probes_drained(&state).await;
    wait_for_no_live_slots(&dir).await;
    let (st, v) = get(&state, "/health_generate").await;
    assert_eq!((st, v["status"].as_str()), (StatusCode::OK, Some("ok")), "{v}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn persistent_rejection_ends_the_sequence_that_cannot_run_alone() {
    let (dir, state) = batched_state("shed_culprit");
    std::fs::write(dir.join("step_ms"), "20").unwrap();
    // A starts first and has more output when B joins; A is the one the engine cannot run.
    let (a, a_started) = spawn_stream(&state, tool_request(true, 512));
    a_started.await.unwrap();
    let (b, b_started) = spawn_stream(&state, tool_request(true, 512));
    b_started.await.unwrap();
    std::fs::write(dir.join("reject_seq"), "0").unwrap();
    let a = summarize_sse(&a.await.unwrap());
    let b = summarize_sse(&b.await.unwrap());
    assert_eq!(a.finish_reason.as_deref(), Some("length"));
    assert_eq!(b.finish_reason.as_deref(), Some("tool_calls"));
    assert_eq!(b.calls.len(), 2);
    assert_eq!((b.calls[0].arguments.as_str(), b.calls[1].arguments.as_str()), (CALL0_ARGS, CALL1_ARGS));
    std::fs::remove_file(dir.join("reject_seq")).unwrap();
    assert_eq!(get(&state, "/health").await.0, StatusCode::OK);
    wait_for_no_live_slots(&dir).await;
    assert_eq!(stat(&dir, "release_calls"), stat(&dir, "acquires"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sequences_that_only_run_alone_all_finish_and_none_is_shed() {
    let (dir, state) = batched_state("solo_only");
    std::fs::write(dir.join("step_ms"), "5").unwrap();
    let (a, a_started) = spawn_stream(&state, tool_request(true, 512));
    a_started.await.unwrap();
    // From now on the engine runs at most one sequence per step.
    std::fs::write(dir.join("reject_batch_over"), "1").unwrap();
    let (b, _) = spawn_stream(&state, tool_request(true, 512));
    let mut shorts = Vec::new();
    for _ in 0..2 {
        tokio::time::sleep(Duration::from_millis(300)).await;
        let state = state.clone();
        shorts.push(tokio::spawn(async move {
            post_chat(&state, &json!({"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 8})).await
        }));
    }
    for long in [a, b] {
        let s = summarize_sse(&tokio::time::timeout(Duration::from_secs(30), long).await.unwrap().unwrap());
        assert_eq!(s.finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!((s.calls[0].arguments.as_str(), s.calls[1].arguments.as_str()), (CALL0_ARGS, CALL1_ARGS));
    }
    for short in shorts {
        let (st, body) = short.await.unwrap();
        assert_eq!(st, StatusCode::OK, "{body}");
    }
    assert!(stat(&dir, "rejects") > 0, "the batch-size limit was never hit");
    wait_for_no_live_slots(&dir).await;
    let _ = std::fs::remove_dir_all(&dir);
}
