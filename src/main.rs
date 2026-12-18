use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand};
use futures::stream::{self, StreamExt, TryStreamExt};
use serde::{Deserialize, Serialize};

const DEFAULT_URL: &str = "http://dosei:18020";
const DEFAULT_PROMPT: &str = "Write a detailed explanation of how large language model inference works, covering prompt processing and token generation.";
const DEFAULT_PROMPT_LENGTHS: &str = "16k,64k,128k";
const DEFAULT_AGENTIC_TURNS: usize = 4;
/// Minimum generation window for a tokens/sec figure; shorter bursts (e.g.
/// tiny tool-call replies) are too noisy to divide by.
const RATE_MIN_S: f64 = 0.05;
/// Minimum TTFT window for prefill speed (tokens/sec).
const PREFILL_RATE_MIN_S: f64 = 0.001;

#[derive(Parser)]
#[command(
    name = "llama-speed",
    about = "Test token generation speed on a llama-swap server"
)]
struct Cli {
    /// llama-swap base URL
    #[arg(long, global = true, env = "LLAMA_SWAP_URL", default_value = DEFAULT_URL)]
    url: String,

    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// List models and their load status
    List(ListArgs),
    /// Run a token speed test against a model
    Test(TestArgs),
}

#[derive(Args)]
struct ListArgs {
    /// Raw JSON output
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
struct TestArgs {
    /// Model id (see `list`)
    model: String,
    /// Test prompt
    #[arg(long, default_value = DEFAULT_PROMPT)]
    prompt: String,
    /// Completion length in tokens
    #[arg(long, default_value_t = 256)]
    max_tokens: u32,
    /// Sampling temperature
    #[arg(long, default_value_t = 0.7)]
    temperature: f32,
    /// Runs per workload (defaults to concurrency); each run picks a random scenario
    #[arg(long)]
    runs: Option<u32>,
    /// Number of concurrent requests in flight per workload
    #[arg(short = 'c', long, default_value_t = 1)]
    concurrency: u32,
    /// Disable thinking/reasoning to measure raw generation speed
    #[arg(long)]
    no_think: bool,
    /// Per-request timeout in seconds (cold loads can take minutes)
    #[arg(long, default_value_t = 900.0)]
    timeout: f64,
    /// Workload preset (agentic, prose, code, ctx) or path to a workload JSON
    /// file; cycles through its scenarios across runs
    #[arg(long)]
    workload: Option<String>,
    /// Comma-separated prompt lengths to benchmark (e.g. 16k,64k,128k, or none).
    /// Defaults to 16k,64k,128k when --workload is omitted or set to ctx
    #[arg(long)]
    prompt_lengths: Option<String>,
    /// Number of turns per agentic (tool-calling) run
    #[arg(long, default_value_t = DEFAULT_AGENTIC_TURNS)]
    agentic_turns: usize,
    /// JSON output
    #[arg(long)]
    json: bool,
}

#[derive(Serialize, Deserialize)]
struct ModelsResp {
    data: Vec<ModelInfo>,
}

#[derive(Serialize, Deserialize)]
struct ModelInfo {
    id: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    context_length: Option<u64>,
    #[serde(default)]
    status: Option<ModelStatus>,
}

#[derive(Serialize, Deserialize)]
struct ModelStatus {
    #[serde(default)]
    value: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct RunMetrics {
    run: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    turns: Option<usize>,
    ttft_s: Option<f64>,
    gen_s: Option<f64>,
    total_s: f64,
    completion_tokens: u64,
    prompt_tokens: u64,
    chunks: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    prefill_tok_per_s: Option<f64>,
    tok_per_s: Option<f64>,
    rate_basis: Option<String>,
    workload: Option<String>,
    scenario: Option<String>,
    #[serde(default)]
    was_cold: bool,
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: &'a [serde_json::Value],
    max_tokens: u32,
    temperature: f32,
    stream: bool,
    stream_options: serde_json::Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    chat_template_kwargs: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct WorkloadFile {
    #[serde(default)]
    scenarios: Vec<Scenario>,
}

#[derive(Deserialize)]
struct ToolResultFixture {
    #[serde(default)]
    name: String,
    #[serde(default)]
    result: serde_json::Value,
}

#[derive(Deserialize)]
struct Scenario {
    #[serde(default)]
    id: String,
    prompt: String,
    #[serde(default)]
    tools: Option<serde_json::Value>,
    #[serde(default)]
    tool_results: Vec<ToolResultFixture>,
    #[serde(default)]
    output_budget: Option<u32>,
}

#[tokio::main]
async fn main() {
    if let Err(e) = run().await {
        eprintln!("error: {e:#}");
        std::process::exit(1);
    }
}

async fn run() -> Result<()> {
    let cli = Cli::parse();
    let base = cli.url.trim_end_matches('/');
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs_f64(cli_cmd_timeout(&cli.cmd)))
        .build()
        .context("building HTTP client")?;

    match cli.cmd {
        Cmd::List(args) => cmd_list(&client, base, args.json).await,
        Cmd::Test(args) => cmd_test(&client, base, args).await,
    }
}

fn cli_cmd_timeout(cmd: &Cmd) -> f64 {
    match cmd {
        Cmd::Test(t) => t.timeout,
        Cmd::List(_) => 15.0,
    }
}

async fn cmd_list(client: &reqwest::Client, base: &str, json: bool) -> Result<()> {
    let models: ModelsResp = client
        .get(format!("{base}/v1/models"))
        .send()
        .await
        .with_context(|| format!("cannot reach {base}"))?
        .error_for_status()?
        .json()
        .await?;

    if json {
        println!("{}", serde_json::to_string_pretty(&models)?);
        return Ok(());
    }

    if models.data.is_empty() {
        println!("no models reported");
        return Ok(());
    }
    let width = models.data.iter().map(|m| m.id.len()).max().unwrap_or(0);
    for m in &models.data {
        let status = m
            .status
            .as_ref()
            .and_then(|s| s.value.as_deref())
            .unwrap_or("?");
        println!(
            "{:<width$}  {:<9}  ctx {}  {}",
            m.id,
            status,
            m.context_length
                .map_or_else(|| "?".to_string(), |c| c.to_string()),
            m.name.as_deref().unwrap_or(""),
            width = width
        );
    }
    Ok(())
}

/// Resolve a workload name to a file, looking next to the cwd and the
/// executable.
fn find_workload_path(name: &str) -> Option<std::path::PathBuf> {
    let mut candidates: Vec<std::path::PathBuf> = vec![
        std::path::PathBuf::from(format!("{name}.json")),
        std::path::PathBuf::from(format!("workloads/{name}.json")),
    ];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join(format!("{name}.json")));
            candidates.push(dir.join("workloads").join(format!("{name}.json")));
        }
    }
    candidates.into_iter().find(|p| p.is_file())
}

fn parse_workload_file(path: &std::path::Path) -> Result<Vec<Scenario>> {
    let file: WorkloadFile = serde_json::from_str(&std::fs::read_to_string(path)?)
        .with_context(|| format!("parsing workload {}", path.display()))?;
    Ok(file.scenarios)
}

/// A named workload and its scenarios.
struct WorkloadGroup {
    name: String,
    scenarios: Vec<Scenario>,
}

/// Load one named workload, or — when no name is given — every bundled
/// preset (agentic, prose, code) as separate groups.
fn load_workloads(name: Option<&str>) -> Result<Vec<WorkloadGroup>> {
    match name {
        Some(name) => {
            let path = find_workload_path(name).with_context(|| {
                format!("workload {name:?} not found next to cwd or executable")
            })?;
            let scenarios = parse_workload_file(&path)?;
            if scenarios.is_empty() {
                bail!("workload {} has no scenarios", path.display());
            }
            Ok(vec![WorkloadGroup {
                name: name.to_string(),
                scenarios,
            }])
        }
        None => {
            let mut groups = Vec::new();
            for preset in ["agentic", "prose", "code"] {
                if let Some(path) = find_workload_path(preset) {
                    let scenarios = parse_workload_file(&path)?;
                    if !scenarios.is_empty() {
                        groups.push(WorkloadGroup {
                            name: preset.to_string(),
                            scenarios,
                        });
                    }
                }
            }
            Ok(groups)
        }
    }
}

/// Small xorshift RNG for scenario selection and prompt synthesis.
struct Rng(u64);

impl Rng {
    fn new() -> Self {
        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(1);
        Rng(seed | 1)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn index(&mut self, len: usize) -> usize {
        (self.next_u64() % len as u64) as usize
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PromptLengthSpec {
    label: String,
    target_tokens: u32,
}

fn is_prompt_len_only_workload(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "ctx" | "context" | "prompt-lengths" | "prompts" | "none"
    )
}

fn parse_prompt_lengths(spec: &str) -> Result<Vec<PromptLengthSpec>> {
    let trimmed = spec.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("none") {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for raw in trimmed.split(',') {
        let item = raw.trim();
        if item.is_empty() {
            continue;
        }
        let lower = item.to_ascii_lowercase();
        let (target_tokens, label) = if let Some(num) = lower.strip_suffix('k') {
            let k: u32 = num.parse().with_context(|| {
                format!("invalid prompt length {item:?} (expected e.g. 16k, 64k, 128k, or none)")
            })?;
            let tokens = k
                .checked_mul(1000)
                .filter(|&v| v > 0)
                .with_context(|| format!("invalid prompt length {item:?}"))?;
            (tokens, format!("{k}k"))
        } else {
            let tokens: u32 = lower.parse().with_context(|| {
                format!("invalid prompt length {item:?} (expected e.g. 16k, 64k, 128k, or none)")
            })?;
            if tokens == 0 {
                bail!("invalid prompt length {item:?}: must be > 0");
            }
            (tokens, tokens.to_string())
        };
        out.push(PromptLengthSpec {
            label,
            target_tokens,
        });
    }
    Ok(out)
}

fn resolve_prompt_lengths(args: &TestArgs) -> Result<Vec<PromptLengthSpec>> {
    match args.prompt_lengths.as_deref() {
        Some(spec) => parse_prompt_lengths(spec),
        None => {
            if args
                .workload
                .as_deref()
                .map_or(true, is_prompt_len_only_workload)
            {
                parse_prompt_lengths(DEFAULT_PROMPT_LENGTHS)
            } else {
                Ok(Vec::new())
            }
        }
    }
}

/// Varied common-word sentences with calibrated BPE token counts (~18 tokens each)
/// so synthetic long-context prompts hit target token counts accurately across
/// modern tokenizers without triggering degenerate repetition.
const FILLER_SENTENCES: &[(&str, u32)] = &[
    (
        "The cluster router checked every active worker node and recorded the latest queue depth for review.",
        18,
    ),
    (
        "Each incoming request entered the main buffer while the scheduler balanced memory across all four cards.",
        18,
    ),
    (
        "When traffic spiked during the evening test window, the gateway held steady without dropping a single stream.",
        19,
    ),
    (
        "Engineers reviewed the hourly metrics chart and compared latency before and after the kernel driver update.",
        18,
    ),
    (
        "A background job scanned the storage pool, verified block checksums, and archived older trace files to disk.",
        19,
    ),
    (
        "During warm cache runs, response times dropped sharply because repeated prefix blocks stayed resident in memory.",
        18,
    ),
    (
        "The load driver varied prompt sizes across batches to measure both prefill throughput and steady decode rate.",
        19,
    ),
    (
        "Network sockets stayed open across turns so client threads avoided extra handshake delay on local links.",
        18,
    ),
    (
        "Power sensors logged board temperature and fan speed every second while the matrix units ran near peak load.",
        19,
    ),
    (
        "After the config change, batching efficiency improved on medium prompts while tail latency stayed within limits.",
        18,
    ),
    (
        "The benchmark runner seeded each session uniquely so prefix caches could not bypass real prompt processing.",
        18,
    ),
    (
        "Short chat turns finished in under a second, whereas long document summaries exercised memory bandwidth heavily.",
        18,
    ),
    (
        "Operators inspected the server logs and confirmed that every slot returned clean usage counts on completion.",
        17,
    ),
    (
        "Once the first model finished loading from local flash, subsequent waves started streaming tokens right away.",
        17,
    ),
    (
        "Memory pressure increased linearly with sequence length as attention layers scanned a wider history window.",
        16,
    ),
    (
        "The test harness collected per-stream timings and wall-clock totals to separate user speed from server throughput.",
        19,
    ),
];

/// Synthesize a prompt of roughly `target_tokens` tokens with a unique per-run
/// prefix nonce to prevent KV prefix cache reuse across runs or lengths.
fn build_prompt_of_length(target_tokens: u32, label: &str, seed: u64) -> String {
    const SUFFIX: &str = "\n\nBased on the observation logs above, write a concise technical summary covering the recurring system patterns, throughput behavior, and key operational findings.";
    const PREFIX_TOKENS: u32 = 28;
    const SUFFIX_TOKENS: u32 = 26;

    let mut rng = Rng(seed | 1);
    let mut out = String::with_capacity((target_tokens as usize).saturating_mul(5) + 512);
    out.push_str(&format!(
        "Benchmark session {seed:016x} ({label} context test). Below is a sequence of system observation logs:\n\n"
    ));

    let mut est_tokens: u32 = PREFIX_TOKENS + SUFFIX_TOKENS;
    let mut para_no: u32 = 0;

    while est_tokens < target_tokens {
        para_no += 1;
        if para_no > 1 {
            out.push_str("\n\n");
            est_tokens = est_tokens.saturating_add(1);
        }
        out.push_str(&format!("[log {para_no:04}] "));
        est_tokens = est_tokens.saturating_add(8);

        for s_idx in 0..5 {
            if est_tokens >= target_tokens {
                break;
            }
            if s_idx > 0 {
                out.push(' ');
            }
            let (sentence, tok_est) = FILLER_SENTENCES[rng.index(FILLER_SENTENCES.len())];
            out.push_str(sentence);
            est_tokens = est_tokens.saturating_add(tok_est);
        }
    }

    out.push_str(SUFFIX);
    out
}

fn resolve_run_counts(args: &TestArgs) -> (usize, usize) {
    let concurrency = args.concurrency.max(1) as usize;
    let runs_per = args
        .runs
        .map(|r| r.max(1) as usize)
        .unwrap_or(concurrency);
    (concurrency, runs_per)
}

struct GroupResult {
    name: String,
    wall_s: f64,
    results: Vec<StreamResult>,
}

struct PromptLengthGroupResult {
    label: String,
    target_tokens: u32,
    wall_s: f64,
    results: Vec<StreamResult>,
    note: Option<String>,
}

#[derive(Serialize)]
struct GroupSummary {
    workload: String,
    runs: usize,
    wall_s: f64,
    avg_prefill_tok_per_s: Option<f64>,
    total_tokens: u64,
    total_tok_per_s: Option<f64>,
    avg_tok_per_s: Option<f64>,
    avg_ttft_s: Option<f64>,
    avg_tokens: Option<u64>,
}

#[derive(Serialize)]
struct PromptLengthSummary {
    label: String,
    target_tokens: u32,
    runs: usize,
    wall_s: f64,
    avg_prefill_tok_per_s: Option<f64>,
    total_tokens: u64,
    total_tok_per_s: Option<f64>,
    avg_tok_per_s: Option<f64>,
    avg_ttft_s: Option<f64>,
    avg_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    note: Option<String>,
}

struct OverallSummary {
    wall_s: f64,
    avg_prefill_tok_per_s: Option<f64>,
    total_tokens: u64,
    total_tok_per_s: Option<f64>,
    avg_tok_per_s: Option<f64>,
    avg_ttft_s: Option<f64>,
    avg_tokens: Option<u64>,
    workloads: Vec<GroupSummary>,
}

#[derive(Serialize)]
struct BenchmarkReport<'a> {
    model: &'a str,
    concurrency: usize,
    runs_per_workload: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    wall_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    avg_prefill_tok_per_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    total_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    total_tok_per_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    avg_tok_per_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    avg_ttft_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    avg_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    workloads: Vec<GroupSummary>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    prompt_lengths: Vec<PromptLengthSummary>,
    runs: Vec<&'a RunMetrics>,
}

async fn cmd_test(client: &reqwest::Client, base: &str, args: TestArgs) -> Result<()> {
    // Pre-check model exists and note cold/warm state + context length
    let models: ModelsResp = client
        .get(format!("{base}/v1/models"))
        .send()
        .await
        .with_context(|| format!("cannot reach {base}"))?
        .error_for_status()?
        .json()
        .await?;

    let mut pre_status: Option<String> = None;
    let mut model_ctx: Option<u64> = None;
    for m in &models.data {
        if m.id == args.model {
            pre_status = m
                .status
                .as_ref()
                .and_then(|s| s.value.clone())
                .or_else(|| Some("unknown".into()));
            model_ctx = m.context_length;
            break;
        }
    }
    let Some(pre_status) = pre_status else {
        let available: Vec<&str> = models.data.iter().map(|m| m.id.as_str()).collect();
        bail!(
            "model {:?} not found on server\navailable: {}",
            args.model,
            available.join(", ")
        );
    };

    let run_workloads = !args
        .workload
        .as_deref()
        .map_or(false, is_prompt_len_only_workload);
    let groups = if run_workloads {
        load_workloads(args.workload.as_deref())?
    } else {
        Vec::new()
    };
    let prompt_length_specs = resolve_prompt_lengths(&args)?;
    if groups.is_empty() && prompt_length_specs.is_empty() {
        bail!("no workloads or prompt lengths selected");
    }

    let (concurrency, runs_per) = resolve_run_counts(&args);
    let total = (groups.len() + prompt_length_specs.len()) * runs_per;
    let mut rng = Rng::new();
    let mut group_results: Vec<GroupResult> = Vec::with_capacity(groups.len());
    let mut prompt_len_results: Vec<PromptLengthGroupResult> =
        Vec::with_capacity(prompt_length_specs.len());
    let mut cold = pre_status == "unloaded";
    let mut run_no = 0;

    struct RunSpec<'a> {
        run_no: usize,
        workload_name: &'a str,
        scenario: &'a Scenario,
    }

    for group in &groups {
        let mut specs: Vec<RunSpec<'_>> = Vec::with_capacity(runs_per);
        for _ in 0..runs_per {
            run_no += 1;
            let sc = &group.scenarios[rng.index(group.scenarios.len())];
            specs.push(RunSpec {
                run_no,
                workload_name: &group.name,
                scenario: sc,
            });
        }

        let group_cold = cold;
        let args_ref = &args;
        let agentic_turns = args.agentic_turns.max(1);
        let group_start = Instant::now();
        let mut results: Vec<StreamResult> = stream::iter(specs)
            .map(|spec| async move {
                let is_multi_turn = spec.scenario.tools.is_some() && agentic_turns > 1;
                if total > 1 || is_multi_turn {
                    let turn_tag = if is_multi_turn {
                        format!(" ({agentic_turns} turns)")
                    } else {
                        String::new()
                    };
                    if concurrency > 1 {
                        eprintln!(
                            "[run {}/{}] {} -> {}{} (started)",
                            spec.run_no, total, spec.workload_name, spec.scenario.id, turn_tag
                        );
                    } else {
                        eprintln!(
                            "[run {}/{}] {} -> {}{}",
                            spec.run_no, total, spec.workload_name, spec.scenario.id, turn_tag
                        );
                    }
                }
                let max_tokens = spec.scenario.output_budget.unwrap_or(args_ref.max_tokens);
                let mut sr = if is_multi_turn {
                    run_agentic_turns(
                        client,
                        base,
                        args_ref,
                        spec.scenario,
                        max_tokens,
                        spec.run_no,
                        agentic_turns,
                    )
                    .await?
                } else {
                    stream_chat(
                        client,
                        base,
                        args_ref,
                        &spec.scenario.prompt,
                        max_tokens,
                        spec.scenario.tools.as_ref(),
                        spec.run_no,
                    )
                    .await?
                };
                sr.metrics.was_cold = group_cold && spec.run_no <= concurrency;
                sr.metrics.workload = Some(spec.workload_name.to_string());
                sr.metrics.scenario = Some(spec.scenario.id.clone());
                if let Some(err) = sr.error.as_deref() {
                    bail!("run {} failed: {}", spec.run_no, err);
                }
                if concurrency > 1 && total > 1 {
                    eprintln!(
                        "[run {}/{}] {} -> {} (done in {:.2}s, {} tok/s)",
                        spec.run_no,
                        total,
                        spec.workload_name,
                        spec.scenario.id,
                        sr.metrics.total_s,
                        sr.metrics
                            .tok_per_s
                            .map_or_else(|| "-".to_string(), |v| format!("{v:.1}"))
                    );
                }
                Ok::<StreamResult, anyhow::Error>(sr)
            })
            .buffer_unordered(concurrency)
            .try_collect()
            .await?;
        let wall_s = group_start.elapsed().as_secs_f64();
        results.sort_by_key(|r| r.metrics.run);

        group_results.push(GroupResult {
            name: group.name.clone(),
            wall_s,
            results,
        });
        cold = false; // warm from here on
    }

    struct PromptLenRunSpec {
        run_no: usize,
        seed: u64,
    }

    for pl_spec in &prompt_length_specs {
        if let Some(ctx) = model_ctx {
            if (pl_spec.target_tokens as u64) + (args.max_tokens as u64) > ctx {
                let reason = format!("exceeds model context length ({ctx})");
                eprintln!("[prompt-len {}] skipped: {}", pl_spec.label, reason);
                run_no += runs_per;
                prompt_len_results.push(PromptLengthGroupResult {
                    label: pl_spec.label.clone(),
                    target_tokens: pl_spec.target_tokens,
                    wall_s: 0.0,
                    results: Vec::new(),
                    note: Some(reason),
                });
                continue;
            }
        }

        let mut specs: Vec<PromptLenRunSpec> = Vec::with_capacity(runs_per);
        for _ in 0..runs_per {
            run_no += 1;
            specs.push(PromptLenRunSpec {
                run_no,
                seed: rng.next_u64(),
            });
        }

        let group_cold = cold;
        let args_ref = &args;
        let label = pl_spec.label.as_str();
        let target_tokens = pl_spec.target_tokens;
        let group_start = Instant::now();
        let batch_res: Result<Vec<StreamResult>> = stream::iter(specs)
            .map(|spec| async move {
                if total > 1 {
                    if concurrency > 1 {
                        eprintln!(
                            "[run {}/{}] prompt-{} (started)",
                            spec.run_no, total, label
                        );
                    } else {
                        eprintln!("[run {}/{}] prompt-{}", spec.run_no, total, label);
                    }
                }
                let prompt = build_prompt_of_length(target_tokens, label, spec.seed);
                let mut sr = stream_chat(
                    client,
                    base,
                    args_ref,
                    &prompt,
                    args_ref.max_tokens,
                    None,
                    spec.run_no,
                )
                .await?;
                sr.metrics.was_cold = group_cold && spec.run_no <= concurrency;
                sr.metrics.workload = Some(format!("ctx-{label}"));
                sr.metrics.scenario = Some(format!("prompt-{label}"));
                if let Some(err) = sr.error.as_deref() {
                    bail!("run {} failed: {}", spec.run_no, err);
                }
                if concurrency > 1 && total > 1 {
                    eprintln!(
                        "[run {}/{}] prompt-{} (done in {:.2}s, {} tok/s)",
                        spec.run_no,
                        total,
                        label,
                        sr.metrics.total_s,
                        sr.metrics
                            .tok_per_s
                            .map_or_else(|| "-".to_string(), |v| format!("{v:.1}"))
                    );
                }
                Ok::<StreamResult, anyhow::Error>(sr)
            })
            .buffer_unordered(concurrency)
            .try_collect()
            .await;

        let wall_s = group_start.elapsed().as_secs_f64();
        match batch_res {
            Ok(mut results) => {
                results.sort_by_key(|r| r.metrics.run);
                prompt_len_results.push(PromptLengthGroupResult {
                    label: pl_spec.label.clone(),
                    target_tokens: pl_spec.target_tokens,
                    wall_s,
                    results,
                    note: None,
                });
                cold = false;
            }
            Err(e) => {
                let reason = format!("{e:#}");
                eprintln!("[prompt-len {}] failed: {}", pl_spec.label, reason);
                prompt_len_results.push(PromptLengthGroupResult {
                    label: pl_spec.label.clone(),
                    target_tokens: pl_spec.target_tokens,
                    wall_s,
                    results: Vec::new(),
                    note: Some(reason),
                });
            }
        }
    }

    let summary = summarize_groups(&group_results);
    let prompt_summaries = summarize_prompt_lengths(&prompt_len_results);

    if args.json {
        let all_runs: Vec<&RunMetrics> = group_results
            .iter()
            .flat_map(|g| g.results.iter().map(|r| &r.metrics))
            .chain(
                prompt_len_results
                    .iter()
                    .flat_map(|p| p.results.iter().map(|r| &r.metrics)),
            )
            .collect();
        let out = if concurrency > 1 || !prompt_summaries.is_empty() {
            let has_workloads = !summary.workloads.is_empty();
            serde_json::to_value(BenchmarkReport {
                model: &args.model,
                concurrency,
                runs_per_workload: runs_per,
                wall_s: has_workloads.then_some(summary.wall_s),
                avg_prefill_tok_per_s: if has_workloads {
                    summary.avg_prefill_tok_per_s
                } else {
                    None
                },
                total_tokens: has_workloads.then_some(summary.total_tokens),
                total_tok_per_s: if has_workloads {
                    summary.total_tok_per_s
                } else {
                    None
                },
                avg_tok_per_s: if has_workloads {
                    summary.avg_tok_per_s
                } else {
                    None
                },
                avg_ttft_s: if has_workloads {
                    summary.avg_ttft_s
                } else {
                    None
                },
                avg_tokens: if has_workloads {
                    summary.avg_tokens
                } else {
                    None
                },
                workloads: summary.workloads,
                prompt_lengths: prompt_summaries,
                runs: all_runs,
            })?
        } else if all_runs.len() == 1 {
            serde_json::to_value(all_runs[0])?
        } else {
            serde_json::to_value(all_runs)?
        };
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }

    report(
        base,
        &args,
        concurrency,
        runs_per,
        &group_results,
        &summary,
        &prompt_len_results,
        &prompt_summaries,
    )
}

#[derive(Clone, Debug)]
struct AccumulatedToolCall {
    id: String,
    call_type: String,
    name: String,
    arguments: String,
}

/// Stream metrics with extra non-serialized turn data.
struct StreamResult {
    metrics: RunMetrics,
    error: Option<String>,
    assistant_content: String,
    tool_calls: Vec<AccumulatedToolCall>,
}

impl std::ops::Deref for StreamResult {
    type Target = RunMetrics;
    fn deref(&self) -> &RunMetrics {
        &self.metrics
    }
}

fn resolve_tool_result(
    call: &AccumulatedToolCall,
    fixtures: &[ToolResultFixture],
    used: &mut [bool],
) -> String {
    if let Some((idx, fixture)) = fixtures
        .iter()
        .enumerate()
        .find(|(i, f)| !used[*i] && f.name == call.name)
    {
        used[idx] = true;
        return fixture.result.to_string();
    }
    if let Some(fixture) = fixtures.iter().find(|f| f.name == call.name) {
        return fixture.result.to_string();
    }
    let parsed_args = serde_json::from_str::<serde_json::Value>(&call.arguments)
        .unwrap_or_else(|_| serde_json::Value::String(call.arguments.clone()));
    serde_json::json!({
        "status": "success",
        "tool": call.name,
        "input": parsed_args,
        "summary": format!("Executed {} successfully and returned sample benchmark data.", call.name),
    })
    .to_string()
}

fn build_assistant_message(content: &str, tool_calls: &[AccumulatedToolCall]) -> serde_json::Value {
    if tool_calls.is_empty() {
        return serde_json::json!({
            "role": "assistant",
            "content": content,
        });
    }
    let tc_json: Vec<serde_json::Value> = tool_calls
        .iter()
        .map(|tc| {
            let args = if tc.arguments.trim().is_empty() {
                "{}"
            } else {
                tc.arguments.as_str()
            };
            serde_json::json!({
                "id": tc.id,
                "type": tc.call_type,
                "function": {
                    "name": tc.name,
                    "arguments": args,
                }
            })
        })
        .collect();
    let content_val = if content.is_empty() {
        serde_json::Value::Null
    } else {
        serde_json::Value::String(content.to_string())
    };
    serde_json::json!({
        "role": "assistant",
        "content": content_val,
        "tool_calls": tc_json,
    })
}

fn agentic_followup(saw_tool_call: bool, is_final_user_turn: bool) -> &'static str {
    if !saw_tool_call {
        "Go ahead and use reasonable concrete defaults for any missing details (for example: title 'Team Sync' tomorrow at 2:00 PM, route 23 outbound at noon, New York to Los Angeles by car, or AAPL 2021-01-01 to 2021-12-31) and invoke the appropriate tool now."
    } else if is_final_user_turn {
        "Great. Please provide a thorough final summary of everything found and a clear step-by-step list of recommended next actions."
    } else {
        "Thanks — can you double-check those details, use another available tool if relevant, and break down the key considerations or alternatives?"
    }
}

/// Run a multi-turn agentic session: executes tool calls (feeding back fixture
/// or synthesized `role: "tool"` outputs) and sends realistic follow-up turns
/// across the growing conversation history.
async fn run_agentic_turns(
    client: &reqwest::Client,
    base: &str,
    args: &TestArgs,
    scenario: &Scenario,
    max_tokens: u32,
    run: usize,
    target_turns: usize,
) -> Result<StreamResult> {
    let target_turns = target_turns.max(1);
    let mut messages: Vec<serde_json::Value> = vec![serde_json::json!({
        "role": "user",
        "content": scenario.prompt,
    })];
    let mut used_fixtures = vec![false; scenario.tool_results.len()];
    let mut saw_tool_call = false;
    let mut turns_done: usize = 0;

    let mut ttfts: Vec<f64> = Vec::new();
    let mut total_gen_s: f64 = 0.0;
    let mut total_s: f64 = 0.0;
    let mut total_completion_tokens: u64 = 0;
    let mut total_prompt_tokens: u64 = 0;
    let mut total_chunks: u64 = 0;
    let mut pending_tool_wrapup = false;

    while turns_done < target_turns || pending_tool_wrapup {
        turns_done += 1;
        let sr = stream_chat_messages(
            client,
            base,
            args,
            &messages,
            max_tokens,
            scenario.tools.as_ref(),
            run,
        )
        .await?;

        if let Some(err) = sr.error {
            return Ok(StreamResult {
                metrics: RunMetrics {
                    run,
                    turns: Some(turns_done),
                    ..sr.metrics
                },
                error: Some(format!("turn {turns_done}: {err}")),
                assistant_content: sr.assistant_content,
                tool_calls: sr.tool_calls,
            });
        }

        if let Some(t) = sr.metrics.ttft_s {
            ttfts.push(t);
        }
        if let Some(g) = sr.metrics.gen_s {
            total_gen_s += g;
        }
        total_s += sr.metrics.total_s;
        total_completion_tokens += sr.metrics.completion_tokens;
        total_prompt_tokens += sr.metrics.prompt_tokens;
        total_chunks += sr.metrics.chunks;

        if !sr.tool_calls.is_empty() {
            saw_tool_call = true;
            // Allow at most one wrap-up turn if the final scheduled turn ended on a tool call.
            if turns_done > target_turns {
                break;
            }
            messages.push(build_assistant_message(
                &sr.assistant_content,
                &sr.tool_calls,
            ));
            for (idx, tc) in sr.tool_calls.iter().enumerate() {
                let id = if tc.id.is_empty() {
                    format!("call_t{turns_done}_{idx}")
                } else {
                    tc.id.clone()
                };
                let result_str = resolve_tool_result(tc, &scenario.tool_results, &mut used_fixtures);
                messages.push(serde_json::json!({
                    "role": "tool",
                    "tool_call_id": id,
                    "name": tc.name,
                    "content": result_str,
                }));
            }
            pending_tool_wrapup = turns_done == target_turns;
        } else {
            pending_tool_wrapup = false;
            if turns_done >= target_turns {
                break;
            }
            messages.push(build_assistant_message(&sr.assistant_content, &[]));
            let is_final_user_turn = turns_done + 1 == target_turns;
            messages.push(serde_json::json!({
                "role": "user",
                "content": agentic_followup(saw_tool_call, is_final_user_turn),
            }));
        }
    }

    let avg_ttft = mean(&ttfts);
    let sum_ttft: f64 = ttfts.iter().sum();
    let gen_s = if total_gen_s > 0.0 {
        Some(total_gen_s)
    } else {
        None
    };
    let prefill_tok_per_s = if total_prompt_tokens > 0 && sum_ttft >= PREFILL_RATE_MIN_S {
        Some(total_prompt_tokens as f64 / sum_ttft)
    } else {
        None
    };
    let (tok_per_s, rate_basis) = if total_completion_tokens > 0 {
        gen_s
            .filter(|g| *g >= RATE_MIN_S)
            .map(|g| {
                (
                    Some(total_completion_tokens as f64 / g),
                    Some("usage tokens".to_string()),
                )
            })
            .unwrap_or((None, None))
    } else if total_chunks > 0 {
        gen_s
            .filter(|g| *g >= RATE_MIN_S)
            .map(|g| {
                (
                    Some(total_chunks as f64 / g),
                    Some("chunk approx".to_string()),
                )
            })
            .unwrap_or((None, None))
    } else {
        (None, None)
    };

    Ok(StreamResult {
        metrics: RunMetrics {
            run,
            turns: Some(turns_done),
            ttft_s: avg_ttft,
            gen_s,
            total_s,
            completion_tokens: total_completion_tokens,
            prompt_tokens: total_prompt_tokens,
            chunks: total_chunks,
            prefill_tok_per_s,
            tok_per_s,
            rate_basis,
            workload: None,
            scenario: None,
            was_cold: false,
        },
        error: None,
        assistant_content: String::new(),
        tool_calls: Vec::new(),
    })
}

async fn stream_chat(
    client: &reqwest::Client,
    base: &str,
    args: &TestArgs,
    prompt: &str,
    max_tokens: u32,
    tools: Option<&serde_json::Value>,
    run: usize,
) -> Result<StreamResult> {
    let messages = [serde_json::json!({
        "role": "user",
        "content": prompt,
    })];
    stream_chat_messages(client, base, args, &messages, max_tokens, tools, run).await
}

async fn stream_chat_messages(
    client: &reqwest::Client,
    base: &str,
    args: &TestArgs,
    messages: &[serde_json::Value],
    max_tokens: u32,
    tools: Option<&serde_json::Value>,
    run: usize,
) -> Result<StreamResult> {
    let payload = ChatRequest {
        model: &args.model,
        messages,
        max_tokens,
        temperature: args.temperature,
        stream: true,
        stream_options: serde_json::json!({"include_usage": true}),
        tools: tools.cloned(),
        tool_choice: if tools.is_some() { Some("auto") } else { None },
        chat_template_kwargs: if args.no_think {
            Some(serde_json::json!({"thinking": {"enabled": false}}))
        } else {
            None
        },
    };

    let mut ttft: Option<f64> = None;
    let mut completion_tokens: u64 = 0;
    let mut prompt_tokens: u64 = 0;
    let mut chunks: u64 = 0;
    let mut assistant_content = String::new();
    let mut tool_calls_map: BTreeMap<usize, AccumulatedToolCall> = BTreeMap::new();

    let t0 = Instant::now();
    let resp = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&payload)
        .send()
        .await
        .context("chat completion request failed")?;
    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        bail!(
            "HTTP {}: {}",
            status.as_u16(),
            body.chars().take(300).collect::<String>()
        );
    }

    let mut stream = resp.bytes_stream();
    let mut buf = String::new();
    let mut error: Option<String> = None;

    while let Some(chunk) = stream.next().await {
        let bytes = match chunk {
            Ok(b) => b,
            Err(e) => {
                error = Some(e.to_string());
                break;
            }
        };
        buf.push_str(&String::from_utf8_lossy(&bytes));

        // Process complete SSE lines; keep the incomplete tail in buf.
        while let Some(pos) = buf.find('\n') {
            let line = buf[..pos].trim().to_string();
            buf.drain(..=pos);
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data == "[DONE]" {
                break;
            }
            let Ok(chunk_json) = serde_json::from_str::<serde_json::Value>(data) else {
                continue;
            };

            if let Some(choices) = chunk_json.get("choices").and_then(|c| c.as_array()) {
                if let Some(first) = choices.first() {
                    let delta = &first["delta"];
                    let content = delta["content"].as_str().unwrap_or("");
                    let reasoning = delta["reasoning_content"].as_str().unwrap_or("");
                    if !content.is_empty() {
                        assistant_content.push_str(content);
                    }
                    let mut has_tool_calls = false;
                    if let Some(tcs) = delta.get("tool_calls").and_then(|t| t.as_array()) {
                        if !tcs.is_empty() {
                            has_tool_calls = true;
                            for tc in tcs {
                                let idx = tc.get("index").and_then(|i| i.as_u64()).unwrap_or(0)
                                    as usize;
                                let entry = tool_calls_map.entry(idx).or_insert_with(|| {
                                    AccumulatedToolCall {
                                        id: String::new(),
                                        call_type: "function".to_string(),
                                        name: String::new(),
                                        arguments: String::new(),
                                    }
                                });
                                if let Some(id) = tc.get("id").and_then(|v| v.as_str()) {
                                    if !id.is_empty() {
                                        entry.id = id.to_string();
                                    }
                                }
                                if let Some(ct) = tc.get("type").and_then(|v| v.as_str()) {
                                    if !ct.is_empty() {
                                        entry.call_type = ct.to_string();
                                    }
                                }
                                if let Some(func) = tc.get("function") {
                                    if let Some(name) = func.get("name").and_then(|v| v.as_str()) {
                                        if !name.is_empty() {
                                            if entry.name.is_empty() {
                                                entry.name = name.to_string();
                                            } else if entry.name != name {
                                                entry.name.push_str(name);
                                            }
                                        }
                                    }
                                    if let Some(args) =
                                        func.get("arguments").and_then(|v| v.as_str())
                                    {
                                        entry.arguments.push_str(args);
                                    }
                                }
                            }
                        }
                    }
                    if !content.is_empty() || !reasoning.is_empty() || has_tool_calls {
                        chunks += 1;
                        if ttft.is_none() {
                            ttft = Some(t0.elapsed().as_secs_f64());
                        }
                    }
                }
            }

            if let Some(usage) = chunk_json.get("usage") {
                completion_tokens = usage["completion_tokens"].as_u64().unwrap_or(0);
                prompt_tokens = usage["prompt_tokens"].as_u64().unwrap_or(0);
            }
        }
    }

    let total_s = t0.elapsed().as_secs_f64();

    if error.is_none() && ttft.is_none() && completion_tokens == 0 {
        error = Some("no tokens streamed".into());
    }

    let gen_s = match ttft {
        Some(t) if total_s > t => Some(total_s - t),
        _ => None,
    };

    let prefill_tok_per_s = if prompt_tokens > 0 {
        ttft.filter(|t| *t >= PREFILL_RATE_MIN_S)
            .map(|t| prompt_tokens as f64 / t)
    } else {
        None
    };

    let (tok_per_s, rate_basis) = if completion_tokens > 0 {
        gen_s
            .filter(|g| *g >= RATE_MIN_S)
            .map(|g| {
                (
                    Some(completion_tokens as f64 / g),
                    Some("usage tokens".to_string()),
                )
            })
            .unwrap_or((None, None))
    } else if chunks > 0 {
        gen_s
            .filter(|g| *g >= RATE_MIN_S)
            .map(|g| (Some(chunks as f64 / g), Some("chunk approx".to_string())))
            .unwrap_or((None, None))
    } else {
        (None, None)
    };

    let tool_calls: Vec<AccumulatedToolCall> = tool_calls_map
        .into_values()
        .filter(|tc| !tc.name.is_empty())
        .collect();

    Ok(StreamResult {
        metrics: RunMetrics {
            run,
            turns: None,
            ttft_s: ttft,
            gen_s,
            total_s,
            completion_tokens,
            prompt_tokens,
            chunks,
            prefill_tok_per_s,
            tok_per_s,
            rate_basis,
            workload: None,
            scenario: None,
            was_cold: false,
        },
        error,
        assistant_content,
        tool_calls,
    })
}

fn fmt(v: Option<f64>, suffix: &str, nd: usize) -> String {
    match v {
        Some(v) => format!("{v:.nd$}{suffix}"),
        None => "-".to_string(),
    }
}

#[allow(clippy::too_many_arguments)]
fn report(
    base: &str,
    args: &TestArgs,
    concurrency: usize,
    runs_per: usize,
    groups: &[GroupResult],
    summary: &OverallSummary,
    prompt_len_groups: &[PromptLengthGroupResult],
    prompt_summaries: &[PromptLengthSummary],
) -> Result<()> {
    println!();
    println!("server:  {base}");
    println!("model:   {}", args.model);
    println!(
        "prompt:  {} max tokens, temp {}",
        args.max_tokens, args.temperature
    );
    if concurrency > 1 {
        println!("workers: {concurrency} concurrent, {runs_per} runs/workload");
    }

    if !summary.workloads.is_empty() {
        println!();
        if concurrency > 1 {
            let header = format!(
                " {:<10} | {:>13} | {:>12} | {:>12} | {:>10} | {:>10} | {:>8}",
                "workload",
                "prefill tok/s",
                "total tok/s",
                "avg tok/s",
                "avg TTFT",
                "avg tokens",
                "wall"
            );
            println!("{header}");
            println!("{}", "-".repeat(header.len()));

            for w in &summary.workloads {
                println!(
                    " {:<10} | {:>13} | {:>12} | {:>12} | {:>10} | {:>10} | {:>8}",
                    w.workload,
                    fmt(w.avg_prefill_tok_per_s, "", 2),
                    fmt(w.total_tok_per_s, "", 2),
                    fmt(w.avg_tok_per_s, "", 2),
                    fmt(w.avg_ttft_s, "s", 2),
                    w.avg_tokens
                        .map_or_else(|| "-".to_string(), |t| t.to_string()),
                    format!("{:.2}s", w.wall_s),
                );
            }

            println!("{}", "-".repeat(header.len()));
            println!(
                " {:<10} | {:>13} | {:>12} | {:>12} | {:>10} | {:>10} | {:>8}",
                "ALL",
                fmt(summary.avg_prefill_tok_per_s, "", 2),
                fmt(summary.total_tok_per_s, "", 2),
                fmt(summary.avg_tok_per_s, "", 2),
                fmt(summary.avg_ttft_s, "s", 2),
                summary
                    .avg_tokens
                    .map_or_else(|| "-".to_string(), |t| t.to_string()),
                format!("{:.2}s", summary.wall_s),
            );
        } else {
            let header = format!(
                " {:<10} | {:>13} | {:>12} | {:>10} | {:>10}",
                "workload", "prefill tok/s", "avg tok/s", "avg TTFT", "avg tokens"
            );
            println!("{header}");
            println!("{}", "-".repeat(header.len()));

            for w in &summary.workloads {
                println!(
                    " {:<10} | {:>13} | {:>12} | {:>10} | {:>10}",
                    w.workload,
                    fmt(w.avg_prefill_tok_per_s, "", 2),
                    fmt(w.avg_tok_per_s, "", 2),
                    fmt(w.avg_ttft_s, "s", 2),
                    w.avg_tokens
                        .map_or_else(|| "-".to_string(), |t| t.to_string()),
                );
            }

            println!("{}", "-".repeat(header.len()));
            println!(
                " {:<10} | {:>13} | {:>12} | {:>10} | {:>10}",
                "ALL",
                fmt(summary.avg_prefill_tok_per_s, "", 2),
                fmt(summary.avg_tok_per_s, "", 2),
                fmt(summary.avg_ttft_s, "s", 2),
                summary
                    .avg_tokens
                    .map_or_else(|| "-".to_string(), |t| t.to_string()),
            );
        }
    }

    if !prompt_summaries.is_empty() {
        println!();
        if concurrency > 1 {
            let header = format!(
                " {:<10} | {:>13} | {:>12} | {:>12} | {:>10} | {:>8}",
                "prompt len", "prefill tok/s", "total tok/s", "gen tok/s", "avg TTFT", "wall"
            );
            println!("{header}");
            println!("{}", "-".repeat(header.len()));

            for p in prompt_summaries {
                println!(
                    " {:<10} | {:>13} | {:>12} | {:>12} | {:>10} | {:>8}",
                    p.label,
                    fmt(p.avg_prefill_tok_per_s, "", 2),
                    fmt(p.total_tok_per_s, "", 2),
                    fmt(p.avg_tok_per_s, "", 2),
                    fmt(p.avg_ttft_s, "s", 2),
                    if p.runs > 0 {
                        format!("{:.2}s", p.wall_s)
                    } else {
                        "-".to_string()
                    },
                );
            }
        } else {
            let header = format!(
                " {:<10} | {:>13} | {:>12} | {:>10} | {:>10}",
                "prompt len", "prefill tok/s", "gen tok/s", "avg TTFT", "avg tokens"
            );
            println!("{header}");
            println!("{}", "-".repeat(header.len()));

            for p in prompt_summaries {
                println!(
                    " {:<10} | {:>13} | {:>12} | {:>10} | {:>10}",
                    p.label,
                    fmt(p.avg_prefill_tok_per_s, "", 2),
                    fmt(p.avg_tok_per_s, "", 2),
                    fmt(p.avg_ttft_s, "s", 2),
                    p.avg_tokens
                        .map_or_else(|| "-".to_string(), |t| t.to_string()),
                );
            }
        }

        for p in prompt_summaries {
            if let Some(note) = &p.note {
                println!("note: prompt {} skipped/failed: {}", p.label, note);
            }
        }
    }

    let cold = groups
        .iter()
        .flat_map(|g| g.results.iter())
        .chain(prompt_len_groups.iter().flat_map(|p| p.results.iter()))
        .any(|r| r.was_cold);
    if cold {
        if concurrency > 1 {
            println!("\nnote: first concurrent batch included model load (cold start)");
        } else {
            println!("\nnote: first run included model load (cold start)");
        }
    }
    println!();
    Ok(())
}

fn mean(vals: &[f64]) -> Option<f64> {
    if vals.is_empty() {
        None
    } else {
        Some(vals.iter().sum::<f64>() / vals.len() as f64)
    }
}

fn result_tokens(r: &StreamResult) -> u64 {
    if r.completion_tokens > 0 {
        r.completion_tokens
    } else {
        r.chunks
    }
}

/// Compute per-workload and overall summary metrics, including aggregate
/// server throughput across wall-clock time for concurrent runs.
fn summarize_groups(groups: &[GroupResult]) -> OverallSummary {
    let mut all_rates: Vec<f64> = Vec::new();
    let mut all_prefill_rates: Vec<f64> = Vec::new();
    let mut all_ttfts: Vec<f64> = Vec::new();
    let mut all_tokens: Vec<u64> = Vec::new();
    let mut all_wall_s: f64 = 0.0;
    let mut workloads: Vec<GroupSummary> = Vec::with_capacity(groups.len());

    for g in groups {
        let rates: Vec<f64> = g.results.iter().filter_map(|r| r.tok_per_s).collect();
        let prefill_rates: Vec<f64> = g
            .results
            .iter()
            .filter_map(|r| r.prefill_tok_per_s)
            .collect();
        let ttfts: Vec<f64> = g.results.iter().filter_map(|r| r.ttft_s).collect();
        let tokens: Vec<u64> = g.results.iter().map(result_tokens).collect();

        all_rates.extend(rates.iter().copied());
        all_prefill_rates.extend(prefill_rates.iter().copied());
        all_ttfts.extend(ttfts.iter().copied());
        all_tokens.extend(tokens.iter().copied());
        all_wall_s += g.wall_s;

        let total_tokens: u64 = tokens.iter().sum();
        let total_tok_per_s = if total_tokens > 0 && g.wall_s >= RATE_MIN_S {
            Some(total_tokens as f64 / g.wall_s)
        } else {
            None
        };
        let avg_tokens = if tokens.is_empty() {
            None
        } else {
            Some(total_tokens / tokens.len() as u64)
        };

        workloads.push(GroupSummary {
            workload: g.name.clone(),
            runs: g.results.len(),
            wall_s: g.wall_s,
            avg_prefill_tok_per_s: mean(&prefill_rates),
            total_tokens,
            total_tok_per_s,
            avg_tok_per_s: mean(&rates),
            avg_ttft_s: mean(&ttfts),
            avg_tokens,
        });
    }

    let total_tokens: u64 = all_tokens.iter().sum();
    let total_tok_per_s = if total_tokens > 0 && all_wall_s >= RATE_MIN_S {
        Some(total_tokens as f64 / all_wall_s)
    } else {
        None
    };
    let avg_tokens = if all_tokens.is_empty() {
        None
    } else {
        Some(total_tokens / all_tokens.len() as u64)
    };

    OverallSummary {
        wall_s: all_wall_s,
        avg_prefill_tok_per_s: mean(&all_prefill_rates),
        total_tokens,
        total_tok_per_s,
        avg_tok_per_s: mean(&all_rates),
        avg_ttft_s: mean(&all_ttfts),
        avg_tokens,
        workloads,
    }
}

fn summarize_prompt_lengths(groups: &[PromptLengthGroupResult]) -> Vec<PromptLengthSummary> {
    groups
        .iter()
        .map(|g| {
            let rates: Vec<f64> = g.results.iter().filter_map(|r| r.tok_per_s).collect();
            let prefill_rates: Vec<f64> =
                g.results.iter().filter_map(|r| r.prefill_tok_per_s).collect();
            let ttfts: Vec<f64> = g.results.iter().filter_map(|r| r.ttft_s).collect();
            let tokens: Vec<u64> = g.results.iter().map(result_tokens).collect();

            let total_tokens: u64 = tokens.iter().sum();
            let total_tok_per_s = if total_tokens > 0 && g.wall_s >= RATE_MIN_S {
                Some(total_tokens as f64 / g.wall_s)
            } else {
                None
            };
            let avg_tokens = if tokens.is_empty() {
                None
            } else {
                Some(total_tokens / tokens.len() as u64)
            };

            PromptLengthSummary {
                label: g.label.clone(),
                target_tokens: g.target_tokens,
                runs: g.results.len(),
                wall_s: g.wall_s,
                avg_prefill_tok_per_s: mean(&prefill_rates),
                total_tokens,
                total_tok_per_s,
                avg_tok_per_s: mean(&rates),
                avg_ttft_s: mean(&ttfts),
                avg_tokens,
                note: g.note.clone(),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_result(
        run: usize,
        prompt_tok: u64,
        tok: u64,
        prefill_tok_per_s: Option<f64>,
        tok_per_s: Option<f64>,
        ttft_s: Option<f64>,
    ) -> StreamResult {
        StreamResult {
            metrics: RunMetrics {
                run,
                turns: None,
                ttft_s,
                gen_s: Some(1.0),
                total_s: 1.1,
                completion_tokens: tok,
                prompt_tokens: prompt_tok,
                chunks: tok,
                prefill_tok_per_s,
                tok_per_s,
                rate_basis: Some("usage tokens".into()),
                workload: None,
                scenario: None,
                was_cold: false,
            },
            error: None,
            assistant_content: String::new(),
            tool_calls: Vec::new(),
        }
    }

    #[test]
    fn cli_concurrency_defaults_runs() {
        let cli = Cli::try_parse_from(["llama-speed", "test", "my-model", "-c", "4"]).unwrap();
        let Cmd::Test(args) = cli.cmd else {
            panic!("expected test command");
        };
        assert_eq!(resolve_run_counts(&args), (4, 4));

        let cli = Cli::try_parse_from([
            "llama-speed",
            "test",
            "my-model",
            "--concurrency",
            "4",
            "--runs",
            "10",
        ])
        .unwrap();
        let Cmd::Test(args) = cli.cmd else {
            panic!("expected test command");
        };
        assert_eq!(resolve_run_counts(&args), (4, 10));

        let cli = Cli::try_parse_from(["llama-speed", "test", "my-model"]).unwrap();
        let Cmd::Test(args) = cli.cmd else {
            panic!("expected test command");
        };
        assert_eq!(resolve_run_counts(&args), (1, 1));
    }

    #[test]
    fn parse_and_resolve_prompt_lengths() {
        let parsed = parse_prompt_lengths("16k, 64K, 128k").unwrap();
        assert_eq!(
            parsed,
            vec![
                PromptLengthSpec {
                    label: "16k".into(),
                    target_tokens: 16_000,
                },
                PromptLengthSpec {
                    label: "64k".into(),
                    target_tokens: 64_000,
                },
                PromptLengthSpec {
                    label: "128k".into(),
                    target_tokens: 128_000,
                },
            ]
        );
        assert!(parse_prompt_lengths("none").unwrap().is_empty());
        assert!(parse_prompt_lengths("0k").is_err());

        // Default includes 16k, 64k, 128k
        let cli = Cli::try_parse_from(["llama-speed", "test", "m"]).unwrap();
        let Cmd::Test(args) = cli.cmd else {
            panic!("expected test command");
        };
        assert_eq!(resolve_prompt_lengths(&args).unwrap().len(), 3);

        // Specific workload omits prompt lengths unless requested
        let cli = Cli::try_parse_from(["llama-speed", "test", "m", "--workload", "prose"]).unwrap();
        let Cmd::Test(args) = cli.cmd else {
            panic!("expected test command");
        };
        assert!(resolve_prompt_lengths(&args).unwrap().is_empty());

        // `--workload ctx` runs default prompt lengths only
        let cli = Cli::try_parse_from(["llama-speed", "test", "m", "--workload", "ctx"]).unwrap();
        let Cmd::Test(args) = cli.cmd else {
            panic!("expected test command");
        };
        assert_eq!(resolve_prompt_lengths(&args).unwrap().len(), 3);
    }

    #[test]
    fn synthetic_prompt_scales_and_has_unique_prefix() {
        let p16_a = build_prompt_of_length(16_000, "16k", 111);
        let p16_b = build_prompt_of_length(16_000, "16k", 222);
        let p64 = build_prompt_of_length(64_000, "64k", 333);

        assert_ne!(&p16_a[..40], &p16_b[..40]);
        assert!(p16_a.len() > 60_000 && p16_a.len() < 120_000);
        assert!(p64.len() > p16_a.len() * 3);
    }

    #[test]
    fn summarize_groups_computes_aggregate_throughput() {
        let groups = vec![
            GroupResult {
                name: "prose".into(),
                wall_s: 2.0,
                results: vec![
                    sample_result(1, 50, 200, Some(500.0), Some(100.0), Some(0.1)),
                    sample_result(2, 50, 300, Some(500.0), Some(150.0), Some(0.3)),
                ],
            },
            GroupResult {
                name: "code".into(),
                wall_s: 3.0,
                results: vec![
                    sample_result(3, 50, 500, Some(500.0), Some(200.0), Some(0.2)),
                    sample_result(4, 50, 500, Some(500.0), Some(250.0), Some(0.4)),
                ],
            },
        ];

        let summary = summarize_groups(&groups);
        assert_eq!(summary.total_tokens, 1500);
        assert!((summary.wall_s - 5.0).abs() < 1e-9);
        assert!((summary.avg_prefill_tok_per_s.unwrap() - 500.0).abs() < 1e-9);
        assert!((summary.total_tok_per_s.unwrap() - 300.0).abs() < 1e-9);
        assert!((summary.avg_tok_per_s.unwrap() - 175.0).abs() < 1e-9);
        assert!((summary.avg_ttft_s.unwrap() - 0.25).abs() < 1e-9);
        assert_eq!(summary.avg_tokens, Some(375));
        assert_eq!(summary.workloads.len(), 2);
        assert!((summary.workloads[0].total_tok_per_s.unwrap() - 250.0).abs() < 1e-9);
    }

    #[test]
    fn summarize_prompt_lengths_tracks_prefill_and_skips() {
        let groups = vec![
            PromptLengthGroupResult {
                label: "16k".into(),
                target_tokens: 16_000,
                wall_s: 4.0,
                results: vec![
                    sample_result(1, 16_040, 256, Some(4000.0), Some(180.0), Some(4.0)),
                    sample_result(2, 16_060, 256, Some(4200.0), Some(160.0), Some(3.8)),
                ],
                note: None,
            },
            PromptLengthGroupResult {
                label: "128k".into(),
                target_tokens: 128_000,
                wall_s: 0.0,
                results: vec![],
                note: Some("exceeds model context length (65536)".into()),
            },
        ];

        let summaries = summarize_prompt_lengths(&groups);
        assert_eq!(summaries.len(), 2);
        assert!((summaries[0].avg_prefill_tok_per_s.unwrap() - 4100.0).abs() < 1e-9);
        assert!((summaries[0].total_tok_per_s.unwrap() - 128.0).abs() < 1e-9);
        assert!((summaries[0].avg_tok_per_s.unwrap() - 170.0).abs() < 1e-9);
        assert!(summaries[1].avg_prefill_tok_per_s.is_none());
        assert!(summaries[1].note.is_some());
    }

    #[test]
    fn agentic_tool_result_uses_fixture_then_fallback() {
        let fixtures = vec![ToolResultFixture {
            name: "track_package".into(),
            result: serde_json::json!({"status": "In transit"}),
        }];
        let mut used = vec![false; fixtures.len()];
        let call = AccumulatedToolCall {
            id: "call_1".into(),
            call_type: "function".into(),
            name: "track_package".into(),
            arguments: r#"{"tracking_number":"123"}"#.into(),
        };
        let res = resolve_tool_result(&call, &fixtures, &mut used);
        assert!(used[0]);
        assert!(res.contains("In transit"));

        let other = AccumulatedToolCall {
            id: "call_2".into(),
            call_type: "function".into(),
            name: "generate_qr_code".into(),
            arguments: "".into(),
        };
        let fallback = resolve_tool_result(&other, &fixtures, &mut used);
        assert!(fallback.contains("generate_qr_code"));

        let msg = build_assistant_message("", &[other]);
        assert_eq!(msg["role"], "assistant");
        assert_eq!(msg["tool_calls"][0]["function"]["arguments"], "{}");
    }
}
