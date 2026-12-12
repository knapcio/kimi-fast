use crate::ffi::{GraphCacheCounters, PrefixCacheCounters};
use std::fmt::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Prometheus metrics compatible with `knapcio/speedbench --metrics`, `speedbench load`,
/// and `speedbench longctx` (exporting both standard `vllm:*` and `tessera:*` families).
pub struct Metrics {
    kv_cache_size_tokens: AtomicU64,
    requests_running: AtomicU64,
    http_connections_open: AtomicU64,
    completion_requests_total: AtomicU64,
    requests_finished_total: AtomicU64,
    prompt_tokens_total: AtomicU64,
    generation_tokens_total: AtomicU64,
    spec_verify_steps_total: AtomicU64,
    spec_draft_tokens_total: AtomicU64,
    spec_accepted_tokens_total: AtomicU64,
    prefix_counters: Arc<PrefixCacheCounters>,
    graph_counters: Arc<GraphCacheCounters>,
    batch_concurrency_max: AtomicU64,
}

impl Metrics {
    pub fn new(kv_cache_tokens: u64) -> Self {
        Self::with_engine_counters(
            kv_cache_tokens,
            1,
            Arc::new(PrefixCacheCounters::default()),
            Arc::new(GraphCacheCounters::default()),
        )
    }

    pub fn with_engine_counters(
        kv_cache_tokens: u64,
        max_concurrency: u64,
        prefix_counters: Arc<PrefixCacheCounters>,
        graph_counters: Arc<GraphCacheCounters>,
    ) -> Self {
        Self {
            kv_cache_size_tokens: AtomicU64::new(kv_cache_tokens),
            requests_running: AtomicU64::new(0),
            http_connections_open: AtomicU64::new(0),
            completion_requests_total: AtomicU64::new(0),
            requests_finished_total: AtomicU64::new(0),
            prompt_tokens_total: AtomicU64::new(0),
            generation_tokens_total: AtomicU64::new(0),
            spec_verify_steps_total: AtomicU64::new(0),
            spec_draft_tokens_total: AtomicU64::new(0),
            spec_accepted_tokens_total: AtomicU64::new(0),
            prefix_counters,
            graph_counters,
            batch_concurrency_max: AtomicU64::new(max_concurrency.max(1)),
        }
    }

    pub fn inc_conn(&self) {
        self.http_connections_open.fetch_add(1, Ordering::Relaxed);
    }

    pub fn dec_conn(&self) {
        self.http_connections_open.fetch_sub(1, Ordering::Relaxed);
    }

    pub fn start_request(&self) {
        self.requests_running.fetch_add(1, Ordering::Relaxed);
        self.completion_requests_total
            .fetch_add(1, Ordering::Relaxed);
    }

    pub fn end_request(&self) {
        self.requests_running.fetch_sub(1, Ordering::Relaxed);
        self.requests_finished_total.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_prompt_tokens(&self, count: u64) {
        if count > 0 {
            self.prompt_tokens_total.fetch_add(count, Ordering::Relaxed);
        }
    }

    pub fn record_generation_tokens(&self, count: u64) {
        if count > 0 {
            self.generation_tokens_total
                .fetch_add(count, Ordering::Relaxed);
        }
    }

    pub fn record_spec_step(&self, drafted: u64, accepted: u64) {
        self.spec_verify_steps_total.fetch_add(1, Ordering::Relaxed);
        self.spec_draft_tokens_total
            .fetch_add(drafted, Ordering::Relaxed);
        self.spec_accepted_tokens_total
            .fetch_add(accepted, Ordering::Relaxed);
    }

    pub fn render_prometheus(&self) -> String {
        let kv = self.kv_cache_size_tokens.load(Ordering::Relaxed);
        let running = self.requests_running.load(Ordering::Relaxed);
        let conns = self.http_connections_open.load(Ordering::Relaxed);
        let reqs = self.completion_requests_total.load(Ordering::Relaxed);
        let finished = self.requests_finished_total.load(Ordering::Relaxed);
        let prompt_toks = self.prompt_tokens_total.load(Ordering::Relaxed);
        let gen_toks = self.generation_tokens_total.load(Ordering::Relaxed);
        let steps = self.spec_verify_steps_total.load(Ordering::Relaxed);
        let drafted = self.spec_draft_tokens_total.load(Ordering::Relaxed);
        let accepted = self.spec_accepted_tokens_total.load(Ordering::Relaxed);
        let pc_queries = self.prefix_counters.queries_total.load(Ordering::Relaxed);
        let pc_hits = self.prefix_counters.hits_total.load(Ordering::Relaxed);
        let pc_toks = self.prefix_counters.tokens_total.load(Ordering::Relaxed);
        let max_c = self.batch_concurrency_max.load(Ordering::Relaxed);
        let g = &self.graph_counters;
        let c1_cap = g.c1_captures.load(Ordering::Relaxed);
        let c1_rep = g.c1_replays.load(Ordering::Relaxed);
        let b_cap = g.batch_captures.load(Ordering::Relaxed);
        let b_rep = g.batch_replays.load(Ordering::Relaxed);
        let mut output = format!(
            "# HELP vllm:kv_cache_size_tokens KV cache capacity in tokens.\n\
             # TYPE vllm:kv_cache_size_tokens gauge\n\
             vllm:kv_cache_size_tokens {kv}\n\
             # HELP vllm:num_requests_running Requests currently executing.\n\
             # TYPE vllm:num_requests_running gauge\n\
             vllm:num_requests_running {running}\n\
             # HELP vllm:spec_decode_num_drafts Total decode/speculative verification steps.\n\
             # TYPE vllm:spec_decode_num_drafts counter\n\
             vllm:spec_decode_num_drafts {steps}\n\
             # HELP vllm:spec_decode_num_drafts_total Total decode/speculative verification steps.\n\
             # TYPE vllm:spec_decode_num_drafts_total counter\n\
             vllm:spec_decode_num_drafts_total {steps}\n\
             # HELP vllm:spec_decode_num_draft_tokens Total speculative draft tokens proposed.\n\
             # TYPE vllm:spec_decode_num_draft_tokens counter\n\
             vllm:spec_decode_num_draft_tokens {drafted}\n\
             # HELP vllm:spec_decode_num_draft_tokens_total Total speculative draft tokens proposed.\n\
             # TYPE vllm:spec_decode_num_draft_tokens_total counter\n\
             vllm:spec_decode_num_draft_tokens_total {drafted}\n\
             # HELP vllm:spec_decode_num_accepted_tokens Total speculative draft tokens accepted.\n\
             # TYPE vllm:spec_decode_num_accepted_tokens counter\n\
             vllm:spec_decode_num_accepted_tokens {accepted}\n\
             # HELP vllm:spec_decode_num_accepted_tokens_total Total speculative draft tokens accepted.\n\
             # TYPE vllm:spec_decode_num_accepted_tokens_total counter\n\
             vllm:spec_decode_num_accepted_tokens_total {accepted}\n\
             # HELP vllm:prompt_tokens_total Total prompt tokens processed.\n\
             # TYPE vllm:prompt_tokens_total counter\n\
             vllm:prompt_tokens_total {prompt_toks}\n\
             # HELP vllm:prompt_tokens_cached_total Total prompt tokens served from prefix cache.\n\
             # TYPE vllm:prompt_tokens_cached_total counter\n\
             vllm:prompt_tokens_cached_total {pc_toks}\n\
             # HELP vllm:generation_tokens_total Total completion tokens generated.\n\
             # TYPE vllm:generation_tokens_total counter\n\
             vllm:generation_tokens_total {gen_toks}\n\
             # HELP vllm:request_generation_tokens_count Total finished generation requests.\n\
             # TYPE vllm:request_generation_tokens_count counter\n\
             vllm:request_generation_tokens_count {finished}\n\
             # HELP vllm:prefix_cache_queries_total Total prefix cache lookups.\n\
             # TYPE vllm:prefix_cache_queries_total counter\n\
             vllm:prefix_cache_queries_total {pc_queries}\n\
             # HELP vllm:prefix_cache_hits_total Requests that matched prefix-cached blocks.\n\
             # TYPE vllm:prefix_cache_hits_total counter\n\
             vllm:prefix_cache_hits_total {pc_hits}\n\
             # HELP tessera:requests_running Requests currently executing.\n\
             # TYPE tessera:requests_running gauge\n\
             tessera:requests_running {running}\n\
             # HELP tessera:http_connections_open Active HTTP connections.\n\
             # TYPE tessera:http_connections_open gauge\n\
             tessera:http_connections_open {conns}\n\
             # HELP tessera:completion_requests_total Total completion requests.\n\
             # TYPE tessera:completion_requests_total counter\n\
             tessera:completion_requests_total {reqs}\n\
             # HELP tessera:spec_verify_steps_total Total speculative verification steps.\n\
             # TYPE tessera:spec_verify_steps_total counter\n\
             tessera:spec_verify_steps_total {steps}\n\
             # HELP tessera:spec_draft_tokens_total Total speculative draft tokens proposed.\n\
             # TYPE tessera:spec_draft_tokens_total counter\n\
             tessera:spec_draft_tokens_total {drafted}\n\
             # HELP tessera:spec_accepted_tokens_total Total speculative draft tokens accepted.\n\
             # TYPE tessera:spec_accepted_tokens_total counter\n\
             tessera:spec_accepted_tokens_total {accepted}\n\
             # HELP tessera:prefix_cache_hits_total Requests that matched prefix-cached blocks.\n\
             # TYPE tessera:prefix_cache_hits_total counter\n\
             tessera:prefix_cache_hits_total {pc_hits}\n\
             # HELP tessera:prefix_cache_tokens_total Total prompt tokens skipped via prefix cache.\n\
             # TYPE tessera:prefix_cache_tokens_total counter\n\
             tessera:prefix_cache_tokens_total {pc_toks}\n\
             # HELP tessera:batch_concurrency_max Maximum concurrent sequences supported.\n\
             # TYPE tessera:batch_concurrency_max gauge\n\
             tessera:batch_concurrency_max {max_c}\n\
             # HELP kimi_fast:graph_captures_total Decode CUDA graphs captured on rank 0, by cache.\n\
             # TYPE kimi_fast:graph_captures_total counter\n\
             kimi_fast:graph_captures_total{{cache=\"c1\"}} {c1_cap}\n\
             kimi_fast:graph_captures_total{{cache=\"batch\"}} {b_cap}\n\
             # HELP kimi_fast:graph_replays_total Cached decode CUDA graphs replayed on rank 0, by cache.\n\
             # TYPE kimi_fast:graph_replays_total counter\n\
             kimi_fast:graph_replays_total{{cache=\"c1\"}} {c1_rep}\n\
             kimi_fast:graph_replays_total{{cache=\"batch\"}} {b_rep}\n\
             # HELP kimi_fast:dynk_sequence_steps_total Committed speculative sequence-steps by base retained mass percent.\n\
             # TYPE kimi_fast:dynk_sequence_steps_total counter\n"
        );
        for (pct, counter) in [85, 80, 75, 70, 65, 60].iter().zip(&g.dynk_steps) {
            let steps = counter.load(Ordering::Relaxed);
            writeln!(output, "kimi_fast:dynk_sequence_steps_total{{pct=\"{pct}\"}} {steps}").unwrap();
        }
        if g.wide_copy_active.load(Ordering::Acquire) {
            for (name, counts) in [("bets", &g.wide_copy[..5]), ("kept_tokens", &g.wide_copy[5..])] {
                writeln!(output, "# TYPE kimi_fast:wide_copy_{name}_total counter").unwrap();
                for (rows, count) in [24, 32, 40, 48, 64].iter().zip(counts) {
                    let value = count.load(Ordering::Relaxed);
                    writeln!(output, "kimi_fast:wide_copy_{name}_total{{rows=\"{rows}\"}} {value}").unwrap();
                }
            }
        }
        output
    }
}
