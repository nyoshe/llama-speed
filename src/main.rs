use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand};
use futures::StreamExt;
use serde::{Deserialize, Serialize};

const DEFAULT_URL: &str = "http://dosei:18020";
const DEFAULT_PROMPT: &str = "Write a detailed explanation of how large language model inference works, covering prompt processing and token generation.";
/// Minimum generation window for a tokens/sec figure; shorter bursts (e.g.
/// tiny tool-call replies) are too noisy to divide by.
const RATE_MIN_S: f64 = 0.05;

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
    /// Runs per workload; each run picks a random scenario from it
    #[arg(long, default_value_t = 1)]
    runs: u32,
    /// Disable thinking/reasoning to measure raw generation speed
    #[arg(long)]
    no_think: bool,
    /// Per-request timeout in seconds (cold loads can take minutes)
    #[arg(long, default_value_t = 900.0)]
    timeout: f64,
    /// Workload preset (agentic, prose, code) or path to a workload JSON
    /// file; cycles through its scenarios across runs
    #[arg(long)]
    workload: Option<String>,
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
    ttft_s: Option<f64>,
    gen_s: Option<f64>,
    total_s: f64,
    completion_tokens: u64,
    prompt_tokens: u64,
    chunks: u64,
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
    messages: Vec<Message<'a>>,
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
struct Scenario {
    #[serde(default)]
    id: String,
    prompt: String,
    #[serde(default)]
    tools: Option<serde_json::Value>,
    #[serde(default)]
    output_budget: Option<u32>,
}

#[derive(Serialize)]
struct Message<'a> {
    role: &'a str,
    content: &'a str,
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

/// Small xorshift RNG for scenario selection (seeded from the clock).
struct Rng(u64);

impl Rng {
    fn new() -> Self {
        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(1);
        Rng(seed | 1)
    }

    fn index(&mut self, len: usize) -> usize {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x % len as u64) as usize
    }
}

async fn cmd_test(client: &reqwest::Client, base: &str, args: TestArgs) -> Result<()> {
    // Pre-check model exists and note cold/warm state
    let models: ModelsResp = client
        .get(format!("{base}/v1/models"))
        .send()
        .await
        .with_context(|| format!("cannot reach {base}"))?
        .error_for_status()?
        .json()
        .await?;

    let mut pre_status: Option<String> = None;
    for m in &models.data {
        if m.id == args.model {
            pre_status = m
                .status
                .as_ref()
                .and_then(|s| s.value.clone())
                .or_else(|| Some("unknown".into()));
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

    let groups = load_workloads(args.workload.as_deref())?;
    if groups.is_empty() {
        bail!("no workloads found");
    }
    let runs_per = args.runs.max(1) as usize;
    let total = groups.len() * runs_per;
    let mut rng = Rng::new();
    let mut results: Vec<StreamResult> = Vec::new();
    let mut cold = pre_status == "unloaded";
    let mut run_no = 0;

    for group in &groups {
        for _ in 0..runs_per {
            run_no += 1;
            let sc = &group.scenarios[rng.index(group.scenarios.len())];
            if total > 1 {
                eprintln!("[run {}/{}] {} -> {}", run_no, total, group.name, sc.id);
            }
            let mut sr = stream_chat(
                client,
                base,
                &args,
                &sc.prompt,
                sc.output_budget.unwrap_or(args.max_tokens),
                sc.tools.as_ref(),
                run_no,
            )
            .await?;
            sr.metrics.was_cold = cold && run_no == 1;
            sr.metrics.workload = Some(group.name.clone());
            sr.metrics.scenario = Some(sc.id.clone());
            if let Some(err) = sr.error.as_deref() {
                bail!("run {} failed: {}", run_no, err);
            }
            results.push(sr);
            cold = false; // warm from here on
        }
    }

    if args.json {
        let out = if results.len() == 1 {
            serde_json::to_value(&results[0].metrics)?
        } else {
            serde_json::to_value(results.iter().map(|r| &r.metrics).collect::<Vec<_>>())?
        };
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }

    report(base, &args, &results)
}

/// Stream metrics with an extra error slot that is not serialized.
struct StreamResult {
    metrics: RunMetrics,
    error: Option<String>,
}

impl std::ops::Deref for StreamResult {
    type Target = RunMetrics;
    fn deref(&self) -> &RunMetrics {
        &self.metrics
    }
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
    let payload = ChatRequest {
        model: &args.model,
        messages: vec![Message {
            role: "user",
            content: prompt,
        }],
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
                    let has_tool_calls = delta
                        .get("tool_calls")
                        .and_then(|t| t.as_array())
                        .map(|a| !a.is_empty())
                        .unwrap_or(false);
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

    Ok(StreamResult {
        metrics: RunMetrics {
            run,
            ttft_s: ttft,
            gen_s,
            total_s,
            completion_tokens,
            prompt_tokens,
            chunks,
            tok_per_s,
            rate_basis,
            workload: None,
            scenario: None,
            was_cold: false,
        },
        error,
    })
}

fn fmt(v: Option<f64>, suffix: &str, nd: usize) -> String {
    match v {
        Some(v) => format!("{v:.nd$}{suffix}"),
        None => "-".to_string(),
    }
}

fn report(base: &str, args: &TestArgs, results: &[StreamResult]) -> Result<()> {
    println!();
    println!("server:  {base}");
    println!("model:   {}", args.model);
    println!(
        "prompt:  {} max tokens, temp {}",
        args.max_tokens, args.temperature
    );
    println!();

    // Per-workload averages, in first-seen order.
    let mut order: Vec<&str> = Vec::new();
    for r in results {
        let name = r.workload.as_deref().unwrap_or("default");
        if !order.contains(&name) {
            order.push(name);
        }
    }

    let header = format!(
        "{:<10} {:>5} {:>12} {:>10} {:>9}",
        "workload", "runs", "avg tok/s", "avg TTFT", "avg tokens"
    );
    println!("{header}");
    println!("{}", "-".repeat(header.len()));

    let mut all_rates: Vec<f64> = Vec::new();
    let mut all_ttfts: Vec<f64> = Vec::new();
    let mut all_tokens: Vec<u64> = Vec::new();

    for name in &order {
        let rows: Vec<&StreamResult> = results
            .iter()
            .filter(|r| r.workload.as_deref().unwrap_or("default") == *name)
            .collect();
        let (rate, ttft, tokens) = aggregate(&rows, &mut all_rates, &mut all_ttfts, &mut all_tokens);
        println!(
            "{name:<10} {:>5} {:>12} {:>10} {:>9}",
            rows.len(),
            match rate {
                Some(v) => format!("{v:.2}"),
                None => "-".to_string(),
            },
            fmt(ttft, "s", 2),
            tokens.map_or_else(|| "-".to_string(), |t| t.to_string())
        );
    }

    println!("{}", "-".repeat(header.len()));
    let overall = mean(&all_rates);
    println!(
        "{:<10} {:>5} {:>12} {:>10} {:>9}",
        "ALL",
        results.len(),
        match overall {
            Some(v) => format!("{v:.2}"),
            None => "-".to_string(),
        },
        fmt(mean(&all_ttfts), "s", 2),
        if all_tokens.is_empty() {
            "-".to_string()
        } else {
            (all_tokens.iter().sum::<u64>() / all_tokens.len() as u64).to_string()
        }
    );

    let cold = results.iter().any(|r| r.was_cold);
    if cold {
        println!("\nnote: first run included model load (cold start)");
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

/// Average one group's rates/TTFT/tokens and fold them into the overall
/// accumulators.
fn aggregate(
    rows: &[&StreamResult],
    all_rates: &mut Vec<f64>,
    all_ttfts: &mut Vec<f64>,
    all_tokens: &mut Vec<u64>,
) -> (Option<f64>, Option<f64>, Option<u64>) {
    let rates: Vec<f64> = rows.iter().filter_map(|r| r.tok_per_s).collect();
    let ttfts: Vec<f64> = rows.iter().filter_map(|r| r.ttft_s).collect();
    let tokens: Vec<u64> = rows
        .iter()
        .map(|r| {
            if r.completion_tokens > 0 {
                r.completion_tokens
            } else {
                r.chunks
            }
        })
        .collect();
    all_rates.extend(rates.iter().copied());
    all_ttfts.extend(ttfts.iter().copied());
    all_tokens.extend(tokens.iter().copied());
    (
        mean(&rates),
        mean(&ttfts),
        if tokens.is_empty() {
            None
        } else {
            Some(tokens.iter().sum::<u64>() / tokens.len() as u64)
        },
    )
}
