# 04 - Workload and serving pilot

## Method

The existing localhost vLLM 0.32.0 server served Qwen/Qwen2.5-1.5B-Instruct on the RTX 5060. Model and tokenizer revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306, BF16, context 2048, GPU memory utilization 0.80, automatic KV dtype and prefix caching enabled. See [Day 2](02-serving.md) and [Day 3](03-warm-baseline.md). No tuning or dependency upgrades.

The installed CLI generates seeded random synthetic prompts with zero length range and zero fixed prefix. Short uses 256 input tokens and long uses 1024. Both use temperature 0 and ignore EOS to request 64 output tokens. The actual lengths were 256/64 and 1024/64 respectively in every successful request. Seed 42, Poisson arrivals (burstiness 1), no client concurrency cap. Random prompts vary but can share prefixes. Repeated seeds on a warm server can increase cache hits and affect latency. This workload does not represent natural chat traffic.

The runner is repeatable from the repository root. Use a new result path for each run.

```bash
python3 scripts/bench_serving.py short 0.5 30 42 runs/day04/replay-short.json
python3 scripts/bench_serving.py long 0.5 30 42 runs/day04/replay-long.json
```

The driver scripts/day04.py warms the existing server with three excluded streams, records an idle metrics snapshot, and samples GPU memory, queue depth and KV usage during each CLI invocation. Its pilot mode runs both rates when the low-rate runs are clean. The separate three-request smoke test passed. Raw results, commands, logs, metrics and samples are under ignored runs/day04/. The runner prints and records its resolved command. Summaries can be reproduced with scripts/summarize_day04.py.

## Pilot results

Each row contains 30 measured requests, 30 successes and 0 failures. Values are exploratory. Latency columns are p50 / p95 in milliseconds. Completion and token rates use the CLI benchmark duration.

| Profile | Offered req/s | Client start rate* | Completed/s | Output tok/s | TTFT | TPOT | E2E | SLO goodput/s |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- | ---: |
| Short | 0.5 | 0.493 | 0.495 | 31.69 | 34.52 / 171.14 | 8.79 / 10.21 | 594.25 / 745.54 | 0.495 |
| Long | 0.5 | 0.493 | 0.495 | 31.66 | 75.53 / 221.93 | 8.83 / 10.37 | 663.81 / 808.09 | 0.495 |
| Short | 1 | 0.986 | 0.981 | 62.80 | 23.61 / 29.88 | 8.73 / 9.57 | 570.89 / 671.69 | 0.981 |
| Long | 1 | 0.986 | 0.981 | 62.79 | 25.88 / 31.64 | 8.80 / 9.79 | 578.84 / 643.96 | 0.981 |

*Client start rate is (number of recorded starts - 1) / (last start - first start), using CLI start_times. It measures client request attempts immediately before HTTP submission, not server receipt or wire-level timing. No rate is inferred from completions. The seeded arrival intervals are identical across matching runs.

Sampled peak device memory was 6557 MiB for short at 0.5 and 6599 MiB for the other runs. Sampled waiting queue peak was zero in all runs. Peak sampled KV usage was 0.64%, 2.16%, 0.89%, and 2.13% respectively. Sampling roughly every 0.5 s can miss transient peaks and includes CLI startup. GPU memory includes reserved cache. Server metrics are available at /metrics. See the [metrics reference](https://docs.vllm.ai/en/stable/usage/metrics/). CLI flags were checked against the installed version and the [CLI reference](https://docs.vllm.ai/en/stable/cli/bench/serve/).

## Day 5 targets

Use case: interactive text generation. Freeze the same limits for both profiles before the sweep. These are initial user-experience targets informed by the pilot, not validated production guarantees.

A request passes when it succeeds, TTFT is at most 300 ms and TPOT is at most 15 ms. TPOT is (E2E - TTFT) / (output tokens - 1). Missing TPOT or an output of fewer than two tokens is a miss for this test. Goodput is the number of passing requests divided by CLI benchmark duration in seconds. The pilot had 30/30 passing in each row. ITL remains a separate diagnostic.

A run passes if at least 95% of all attempted requests pass and the failure/timeout rate is at most 1%. Failures and timeouts count as latency-test misses as well. Thirty requests per run cannot validate a 1% failure budget. Use larger samples in the sweep and report uncertainty. Keep these thresholds fixed during tuning comparisons.

## Day 5 sweep plan

Hold model, cache policy, decoding, prompt generation, seed and warm-up fixed. Increase finite offered rates from well below capacity in bounded steps. Stop on timeouts, repeated errors or sustained queue growth and instability. Repeat key passing and failing rates three times per profile. Record actual client starts, completions, token throughput, latency percentiles, failures and server metrics. Plot p95 TTFT and SLO goodput against offered rate. Report the highest tested passing rate and first failing rate with repeat variation.

The small sample makes p95 noisy. The lower latency at 1 req/s may reflect cache reuse and run order. No maximum capacity was measured. Prefix hits and warm cache effects should be tracked in the sweep.

## Public update draft

We will test the serving limit by increasing the offered request rate while tracking latency targets, successful throughput and errors for fixed short and long workloads.
