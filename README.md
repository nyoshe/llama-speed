# llama-speed

CLI tool to measure token generation speed on a llama-swap server.
Defaults to dosei (`http://dosei:18020`); override with `--url` or
`LLAMA_SWAP_URL`.

## Usage

```sh
./build.sh

# list models and their load status
./llama-speed list

# test a model (cold loads can take a while; first run includes model load)
./llama-speed test "Qwen4-35B-A3B KF4"

# 3 runs, report average speed
./llama-speed test "Qwen4-35B-A3B KF4" --runs 3

# 4 concurrent requests per workload (defaults --runs to 4)
./llama-speed test "Qwen4-35B-A3B KF4" --concurrency 4

# 12 runs per workload with 4 requests in flight at a time
./llama-speed test "Qwen4-35B-A3B KF4" -c 4 --runs 12

# benchmark only the long-context prompt lengths (16k, 64k, 128k)
./llama-speed test "Qwen4-35B-A3B KF4" --workload ctx

# custom prompt lengths, or skip prompt-length benchmarks
./llama-speed test "Qwen4-35B-A3B KF4" --prompt-lengths 8k,32k,64k
./llama-speed test "Qwen4-35B-A3B KF4" --prompt-lengths none

# skip reasoning tokens for raw generation speed (reasoning models)
./llama-speed test Edge0-145B --no-think

# machine-readable output
./llama-speed test "Qwen4-35B-A3B KF4" --json
```


## Workloads

Realistic prompt presets live in `workloads/`, extracted from the
[Backboard-Inference-Benchmark](https://github.com/Backboard-io/Backboard-Inference-Benchmark)
workload sets (CC BY-SA 4.0; sources: Databricks Dolly 15k, OpenAssistant
oasst2, LongBench, QuALITY, HumanEval, MBPP, Glaive function-calling v2 —
see `workloads/NOTICE.md`):

| preset    | what it contains                                        |
|-----------|---------------------------------------------------------|
| `agentic` | 8 multi-turn tool-calling scenarios (default 4 turns, feeds back tool results + follow-ups) |
| `prose`   | 10 long-form prose prompts (essays, explainers, analyses, fiction; 500+ output tokens) |
| `code`    | HumanEval / MBPP code generation (thinking on)         |

```sh
# default: one random scenario from each bundled workload
./llama-speed test "Qwen4-35B-A3B KF4"

# 3 random scenarios per workload (agentic + prose + code = 9 runs)
./llama-speed test "Qwen4-35B-A3B KF4" --runs 3

# single workload, or any workload JSON file
./llama-speed test "Qwen4-35B-A3B KF4" --workload agentic --runs 5
./llama-speed test "Qwen4-35B-A3B KF4" --workload ./my-set.json
```

Each run picks a random scenario from its workload, sends its
`output_budget` as `max_tokens`, and includes the row's `tools` with
`tool_choice: auto` when present.

With **no** `--workload`, every bundled preset runs: one random scenario
from each (`--runs N` gives N per preset). The scenario id is shown per run.
## Metrics

| metric        | meaning                                                        |
|---------------|----------------------------------------------------------------|
| TTFT          | time to first streamed token (includes model load when cold)   |
| prefill tok/s | prompt prefill speed (`prompt tokens / TTFT`)                  |
| gen tok/s     | completion tokens / generation time (from SSE usage stats, or chunk count as fallback) |
| total tok/s   | aggregate server throughput across concurrent runs (`total tokens / wall time`) |
| wall          | wall-clock duration for a workload group (shown when `--concurrency > 1`) |
| total         | full request duration                                          |


The report aggregates runs into per-workload averages plus a prompt-length
scaling table (`16k`, `64k`, `128k` by default, with unique per-run prefixes
to avoid false KV prefix cache hits; lengths exceeding the model's reported
`context_length` are skipped automatically):

```
 workload   | prefill tok/s |    avg tok/s |   avg TTFT | avg tokens
--------------------------------------------------------------------
 agentic    |       2840.50 |       257.52 |      0.15s |        960
 prose      |        980.25 |       209.48 |      0.14s |       4096
 code       |       1420.10 |       312.90 |      0.15s |       5821
--------------------------------------------------------------------
 ALL        |       1746.95 |       259.97 |      0.15s |       3625

 prompt len | prefill tok/s |    gen tok/s |   avg TTFT | avg tokens
--------------------------------------------------------------------
 16k        |       4215.30 |       182.40 |      3.81s |        256
 64k        |       3104.85 |       112.15 |     20.65s |        256
 128k       |       2280.10 |        74.80 |     56.23s |        256
```

With `--concurrency > 1`, each workload and prompt length runs up to `N`
requests in flight and both tables add aggregate `total tok/s` and `wall`
columns (and `--json` emits a summary object containing per-workload
aggregates, `prompt_lengths`, and `runs`).

A `tok/s` of `-` means the generation window was too short (<50 ms, e.g.
tiny tool-call replies) to measure meaningfully; such runs still count
for TTFT and token totals.
The tool checks `/v1/models` before testing, so it knows whether the model
was unloaded and flags the cold start in the report.

## Options

- `--url <URL>` — llama-swap base URL (default `http://dosei:18020`)
- `--prompt <TEXT>` — custom test prompt
- `--max-tokens <N>` — completion length (default 256)
- `--temperature <F>` — sampling temperature (default 0.7)
- `--runs <N>` — runs per workload (defaults to `--concurrency`); each picks a random scenario
- `-c`, `--concurrency <N>` — concurrent requests in flight per workload (default 1)
- `--workload <NAME>` — single preset (`agentic`, `prose`, `code`, `ctx` for prompt lengths only) or JSON file
- `--prompt-lengths <LIST>` — comma-separated prompt lengths (default `16k,64k,128k`; `none` to skip)
- `--agentic-turns <N>` — turns per agentic tool-calling run (default 4)
- `--no-think` — disable thinking via `chat_template_kwargs` for reasoning models
- `--timeout <S>` — per-request timeout in seconds (default 900)
- `--json` — JSON output