use crate::tokenizer::IncrementalTokenize;
use std::path::PathBuf;

/// Command-line configuration for `kimi-serve`.
#[derive(Clone, Debug)]
pub struct Args {
    pub model: PathBuf,
    pub model_id: String,
    pub draft: Option<PathBuf>,
    pub lib: Option<PathBuf>,
    pub host: String,
    pub port: u16,
    pub rank: u32,
    pub peers: String,
    pub verbs: String,
    pub max_model_len: u32,
    pub kv_cache_tokens: u32,
    pub max_batch_rows: u32,
    pub spec_len: usize,
    pub tree_budget: Option<u32>,
    pub enable_ec_mxfp8: bool,
    pub enable_l2_prefetch: bool,
    /// Opt-in LOSSY W4A8 / W6A8 dense decode weights (`--turbo`; the mix is the library's compile-time
    /// KIMI_TURBO_PROFILE); every rank must use the same value.
    pub enable_turbo: bool,
    pub kv_admission_cap: bool,
    pub incremental_tokenize: IncrementalTokenize,
    pub nvme_cache_dir: Option<PathBuf>,
    pub nvme_cache_max_gib: u64,
}

/// Outcome of parsing `kimi-serve` CLI arguments.
#[derive(Clone, Debug)]
pub enum ParseOutcome {
    Run(Box<Args>),
    Help(String),
}

impl Args {
    pub fn parse_env() -> Result<Self, String> {
        let raw: Vec<String> = std::env::args().skip(1).collect();
        Self::parse_from(&raw)
    }

    pub fn parse_env_outcome() -> Result<ParseOutcome, String> {
        let raw: Vec<String> = std::env::args().skip(1).collect();
        Self::parse_from_outcome(&raw)
    }

    pub fn parse_from(raw: &[String]) -> Result<Self, String> {
        match Self::parse_from_outcome(raw)? {
            ParseOutcome::Run(args) => Ok(*args),
            ParseOutcome::Help(help) => Err(help),
        }
    }

    pub fn parse_from_outcome(raw: &[String]) -> Result<ParseOutcome, String> {
        let mut model: Option<PathBuf> = None;
        let mut model_id: Option<String> = None;
        let mut draft: Option<PathBuf> = None;
        let mut lib: Option<PathBuf> = None;
        let mut host = String::from("127.0.0.1");
        let mut port: u16 = 8199;
        let mut rank: u32 = 0;
        let mut peers = std::env::var("KIMI_FAST_PEERS").unwrap_or_default();
        let mut verbs = String::from("rocep1s0f0:3,roceP2p1s0f0:3");
        let mut max_model_len: u32 = 262_144;
        let mut kv_cache_tokens: Option<u32> = None;
        let mut max_batch_rows: u32 = 1536;
        let mut spec_len: usize = 4;
        let mut tree_budget: Option<u32> = None;
        let mut enable_ec_mxfp8 = false;
        let mut enable_l2_prefetch = true;
        let mut enable_turbo = false;
        let mut kv_admission_cap = false;
        let mut incremental_tokenize = IncrementalTokenize::Off;
        let mut nvme_cache_dir: Option<PathBuf> = None;
        let mut nvme_cache_max_gib: u64 = 200;

        let mut i = 0usize;
        while i < raw.len() {
            let arg = raw[i].as_str();
            let next = |idx: &mut usize, flag: &str| -> Result<String, String> {
                *idx += 1;
                raw.get(*idx)
                    .cloned()
                    .ok_or_else(|| format!("missing value for {flag}"))
            };
            match arg {
                "-h" | "--help" => return Ok(ParseOutcome::Help(usage())),
                "--model" => model = Some(PathBuf::from(next(&mut i, arg)?)),
                "--model-id" => model_id = Some(next(&mut i, arg)?),
                "--draft" => draft = Some(PathBuf::from(next(&mut i, arg)?)),
                "--lib" => lib = Some(PathBuf::from(next(&mut i, arg)?)),
                "--host" => host = next(&mut i, arg)?,
                "--port" => {
                    let v = next(&mut i, arg)?;
                    port = v.parse().map_err(|_| format!("invalid --port: {v}"))?;
                }
                "--rank" => {
                    let v = next(&mut i, arg)?;
                    rank = v.parse().map_err(|_| format!("invalid --rank: {v}"))?;
                }
                "--peers" => peers = next(&mut i, arg)?,
                "--verbs" => verbs = next(&mut i, arg)?,
                "--max-model-len" => {
                    let v = next(&mut i, arg)?;
                    max_model_len = v
                        .parse()
                        .map_err(|_| format!("invalid --max-model-len: {v}"))?;
                }
                "--kv-cache-tokens" => {
                    let v = next(&mut i, arg)?;
                    kv_cache_tokens = Some(
                        v.parse()
                            .map_err(|_| format!("invalid --kv-cache-tokens: {v}"))?,
                    );
                }
                "--max-batch-rows" => {
                    let v = next(&mut i, arg)?;
                    max_batch_rows = v
                        .parse()
                        .map_err(|_| format!("invalid --max-batch-rows: {v}"))?;
                }
                "--spec-len" => {
                    let v = next(&mut i, arg)?;
                    spec_len = v.parse().map_err(|_| format!("invalid --spec-len: {v}"))?;
                }
                "--tree-budget" => {
                    let v = next(&mut i, arg)?;
                    tree_budget = Some(
                        v.parse()
                            .map_err(|_| format!("invalid --tree-budget: {v}"))?,
                    );
                }
                "--ec-mxfp8" => enable_ec_mxfp8 = true,
                "--no-l2-prefetch" => enable_l2_prefetch = false,
                "--incremental-tokenize" => {
                    incremental_tokenize = match next(&mut i, arg)?.as_str() {
                        "off" => IncrementalTokenize::Off,
                        "on" => IncrementalTokenize::On,
                        "check" => IncrementalTokenize::Check,
                        v => return Err(format!(
                            "invalid --incremental-tokenize: {v}; expected off, on or check"
                        )),
                    };
                }
                "--turbo" => enable_turbo = true,
                "--kv-admission-cap" => kv_admission_cap = true,
                "--nvme-cache-dir" => nvme_cache_dir = Some(PathBuf::from(next(&mut i, arg)?)),
                "--nvme-cache-max-gib" => {
                    let v = next(&mut i, arg)?;
                    nvme_cache_max_gib = v
                        .parse()
                        .map_err(|_| format!("invalid --nvme-cache-max-gib: {v}"))?;
                }
                other if !other.starts_with('-') && model.is_none() => {
                    model = Some(PathBuf::from(other));
                }
                other => return Err(format!("unknown argument: {other}\n\n{}", usage())),
            }
            i += 1;
        }

        let model = model.ok_or_else(|| format!("--model <dir> is required\n\n{}", usage()))?;
        let model_id = model_id.unwrap_or_else(|| {
            model
                .file_name()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .unwrap_or("kimi-k3.1-pro")
                .to_string()
        });
        if max_model_len == 0 {
            return Err("invalid --max-model-len: must be >= 1".into());
        }
        let kv_cache_tokens = kv_cache_tokens.unwrap_or(max_model_len);
        if kv_cache_tokens == 0 {
            return Err("invalid --kv-cache-tokens: must be >= 1".into());
        }
        let max_batch_rows = max_batch_rows.max(6);
        let spec_len = spec_len.clamp(1, crate::ffi::KIMI_MAX_DECODE_M);

        Ok(ParseOutcome::Run(Box::new(Self {
            model,
            model_id,
            draft,
            lib,
            host,
            port,
            rank,
            peers,
            verbs,
            max_model_len,
            kv_cache_tokens,
            max_batch_rows,
            spec_len,
            tree_budget,
            enable_ec_mxfp8,
            enable_l2_prefetch,
            enable_turbo,
            kv_admission_cap,
            incremental_tokenize,
            nvme_cache_dir,
            nvme_cache_max_gib,
        })))
    }

    /// World size derived from `--peers` CSV (`1` when empty).
    pub fn world_size(&self) -> u32 {
        let count = self
            .peers
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .count();
        (count as u32).max(1)
    }
}

fn usage() -> String {
    concat!(
        "Usage: kimi-serve --model <dir> [options]\n\n",
        "Options:\n",
        "  --model <dir>             Model directory (tokenizer.json + weights/pack)\n",
        "  --model-id <name>         Model ID exposed in /v1/models (default: model dir name)\n",
        "  --draft <dir>             Optional DSpark draft model directory\n",
        "  --lib <path>              Path to libkimi_fast.so\n",
        "  --host <addr>             Bind address for rank 0 (default: 127.0.0.1)\n",
        "  --port <port>             Bind port for rank 0 (default: 8199)\n",
        "  --rank <n>                Rank index 0..world-1 (default: 0)\n",
        "  --peers <csv>             Comma-separated peer endpoints\n",
        "  --verbs <csv>             Comma-separated RDMA devs (default: rocep1s0f0:3,roceP2p1s0f0:3)\n",
        "  --max-model-len <n>       Maximum context length (default: 262144; up to 4194304)\n",
        "  --kv-cache-tokens <n>     KV cache pool capacity in tokens (default: --max-model-len; up to 4194304)\n",
        "  --max-batch-rows <n>      Prefill chunk size (default: 1536)\n",
        "  --spec-len <n>            Speculative draft length 1..16 (default: 4)\n",
        "  --tree-budget <n>         Optional DSpark tree budget\n",
        "  --ec-mxfp8                [DEPRECATED, no-op] Ignored; engine uses raw L1 MXFP8\n",
        "  --no-l2-prefetch          Disable RDMA-wait L2 prefetch\n",
        "  --kv-admission-cap        Guarantee KV capacity through each admitted output budget (all ranks)\n",
        "  --incremental-tokenize <off|on|check>  Cache chat message text and IDs (default: off; check compares the full prompt)\n",
        "  --turbo                   Opt-in LOSSY W4A8/W6A8 dense decode weights (library build profile;\n",
        "                            MXFP4/MXFP6 x MXFP8; pass on every rank)\n",
        "  --nvme-cache-dir <path>   Opt-in L2 NVMe prefix cache directory (0700; default: disabled)\n",
        "  --nvme-cache-max-gib <n>  Per-node L2 NVMe prefix cache budget in GiB (default: 200)\n",
    )
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incremental_tokenize_is_opt_in_and_accepts_check_mode() {
        let mut raw = vec!["--model".into(), "/tmp/model".into()];
        assert_eq!(
            Args::parse_from(&raw).unwrap().incremental_tokenize,
            IncrementalTokenize::Off
        );
        raw.push("--incremental-tokenize".into());
        assert!(Args::parse_from(&raw).is_err());
        for (value, mode) in [
            ("off", IncrementalTokenize::Off),
            ("on", IncrementalTokenize::On),
            ("check", IncrementalTokenize::Check),
        ] {
            raw.push(value.into());
            assert_eq!(Args::parse_from(&raw).unwrap().incremental_tokenize, mode);
            raw.pop();
        }
        raw.push("invalid".into());
        assert!(Args::parse_from(&raw).is_err());
    }

    #[test]
    fn defaults_host_to_loopback() {
        let args = Args::parse_from(&["--model".into(), "/tmp/model".into()]).unwrap();
        assert_eq!(args.host, "127.0.0.1");
        assert_eq!(args.port, 8199);
        assert_eq!(args.world_size(), 1);
    }

    #[test]
    fn accepts_1m_to_4m_context_and_kv_pool_without_clamping() {
        let args = Args::parse_from(&[
            "--model".into(),
            "/tmp/model".into(),
            "--max-model-len".into(),
            "1048576".into(),
            "--kv-cache-tokens".into(),
            "4194304".into(),
        ])
        .unwrap();
        assert_eq!(args.max_model_len, 1_048_576);
        assert_eq!(args.kv_cache_tokens, 4_194_304);
    }

    #[test]
    fn accepts_deprecated_ec_mxfp8_flag_and_defaults_nvme_cache_off() {
        let args = Args::parse_from(&[
            "--model".into(),
            "/tmp/model".into(),
            "--ec-mxfp8".into(),
        ])
        .unwrap();
        assert!(args.enable_ec_mxfp8);
        assert!(args.nvme_cache_dir.is_none());
        assert_eq!(args.nvme_cache_max_gib, 200);
    }

    #[test]
    fn parses_nvme_cache_dir_and_max_gib() {
        let args = Args::parse_from(&[
            "--model".into(),
            "/tmp/model".into(),
            "--nvme-cache-dir".into(),
            "/var/cache/kimi-nvme".into(),
            "--nvme-cache-max-gib".into(),
            "150".into(),
        ])
        .unwrap();
        assert_eq!(
            args.nvme_cache_dir.as_deref(),
            Some(std::path::Path::new("/var/cache/kimi-nvme"))
        );
        assert_eq!(args.nvme_cache_max_gib, 150);

        let err = Args::parse_from(&[
            "--model".into(),
            "/tmp/model".into(),
            "--nvme-cache-max-gib".into(),
            "not-a-number".into(),
        ]);
        assert!(err.is_err());
    }

    #[test]
    fn turbo_is_off_by_default_and_opt_in() {
        let args = Args::parse_from(&["--model".into(), "/tmp/model".into()]).unwrap();
        assert!(!args.enable_turbo);
        assert!(!args.kv_admission_cap);
        let args = Args::parse_from(&[
            "--model".into(),
            "/tmp/model".into(),
            "--turbo".into(),
            "--kv-admission-cap".into(),
        ])
        .unwrap();
        assert!(args.enable_turbo);
        assert!(args.kv_admission_cap);
        match Args::parse_from_outcome(&["--help".into()]) {
            Ok(ParseOutcome::Help(text)) => assert!(text.contains("--turbo")),
            other => panic!("expected Help outcome, got {other:?}"),
        }
    }

    #[test]
    fn help_flag_returns_help_outcome_not_error() {
        for flag in ["-h", "--help"] {
            match Args::parse_from_outcome(&[flag.into()]) {
                Ok(ParseOutcome::Help(text)) => {
                    assert!(text.contains("Usage: kimi-serve"));
                }
                other => panic!("expected Help outcome for {flag}, got {other:?}"),
            }
        }
    }
}
