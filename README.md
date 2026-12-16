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
./llama-speed test "Qwen4-35B-A3B KF4" --repeat 3

# skip reasoning tokens for raw generation speed (reasoning models)
./llama-speed test Edge0-145B --no-think

# machine-readable output
./llama-speed test "Qwen4-35B-A3B KF4" --json
```

## Metrics

| metric        | meaning                                                        |
|---------------|----------------------------------------------------------------|
| TTFT          | time to first streamed token (includes model load when cold)   |
| gen tok/s     | completion tokens / generation time (from SSE usage stats, or chunk count as fallback) |
| total         | full request duration                                          |

The tool checks `/v1/models` before testing, so it knows whether the model
was unloaded and flags the cold start in the report.

## Options

- `--url <URL>` — llama-swap base URL (default `http://dosei:18020`)
- `--prompt <TEXT>` — custom test prompt
- `--max-tokens <N>` — completion length (default 256)
- `--temperature <F>` — sampling temperature (default 0.7)
- `--repeat <N>` — number of runs; averages are printed
- `--no-think` — disable thinking via `chat_template_kwargs` for reasoning models
- `--timeout <S>` — per-request timeout in seconds (default 900)
- `--json` — JSON output