# 07 - Prefix caching under load

## Prediction recorded before measurement

A warm shared prefix should remove repeated prefill work and may lower TTFT. It still takes 64 generated tokens per request. TPOT may change indirectly as the work competing for GPU time changes. Unique prefixes should show little benefit from caching. A verified hit ratio is necessary to interpret the shared prefix comparison.

Day 6 found mean prefill of about 88-90 ms at 1 request/s and 104-106 ms at 4 requests/s for the long workload. Mean decode rose from about 605-609 ms to 835-840 ms. CUDA profiling did not establish a kernel cause. See [Day 6](06-bottleneck-profile.md).

The four cells are A shared with cache off, B shared with cache on, C unique with cache off, and D unique with cache on. Compare B with A and D with C within each seed. The planned rate is 4 requests/s, the first confirmed miss for the Day 5 long profile.

## Design

Each request has 1,024 explicit input token IDs and up to 64 output tokens with EOS ignored and temperature 0. The shared prefix is 768 tokens and the suffix is 256 tokens. The unique profile replaces the first 768 tokens and retains each matched suffix. The first block differs for every unique request. The generator saves the exact prompts and arrival offsets for seeds 42, 43 and 44. A fixed seed produces exponential interarrival intervals at rate 4/s. Requests are sent without a client concurrency limit.

The server uses the pinned Day 6 model and tokenizer revision, BF16, context 2048 and GPU memory utilization 0.80. Each cell starts a fresh localhost server, sends three excluded functional warm-ups and a separate excluded prime. Shared cells prime the shared prefix with a distinct suffix. Unique cells prime an unrelated prompt of equal length. No cache salt is sent in any cell. Disk caches remain in place. The resolved cache block size is checked against the prefix length.

The frozen request targets are TTFT <= 300 ms and TPOT <= 15 ms. TPOT is (E2E - TTFT)/(output tokens - 1). Missing timing, fewer than two output tokens, errors and timeouts count as misses. A run passes with at least 95% of attempts meeting both targets and at most 1% failures. Goodput is passing requests divided by the elapsed client measurement window, including the final drain and excluding warm-up and priming.

## Results

A is shared with cache off, B shared with cache on, C unique with cache off and D unique with cache on. Each row contains 100 measured requests. Latency percentiles use successful responses with valid timing. Miss counts can overlap. Cache hit ratios count tokens. A zero query delta makes the ratio unavailable.

| Cell / seed | Starts/s | Completed/s | p50 / p95 TTFT ms | p50 / p95 TPOT ms | Prefill mean ms | Passes | Failures | Goodput/s | Hit ratio | TTFT misses | TPOT misses |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| A / 42 | 3.99 | 3.92 | 100.44 / 231.85 | 12.53 / 18.50 | 105.24 | 81/100 | 0 | 3.173 | N/A | 0 | 19 |
| B / 42 | 3.99 | 3.93 | 43.15 / 58.49 | 9.51 / 10.48 | 35.49 | 100/100 | 0 | 3.933 | 75.00% | 0 | 0 |
| C / 42 | 3.99 | 3.92 | 99.80 / 233.67 | 12.51 / 18.44 | 103.95 | 81/100 | 0 | 3.173 | N/A | 0 | 19 |
| D / 42 | 3.99 | 3.92 | 100.29 / 233.80 | 12.51 / 18.42 | 104.62 | 81/100 | 0 | 3.173 | 0.00% | 0 | 19 |
| A / 43 | 4.08 | 4.01 | 99.68 / 275.04 | 12.45 / 17.49 | 112.82 | 78/100 | 0 | 3.127 | N/A | 3 | 19 |
| B / 43 | 4.08 | 4.02 | 41.69 / 62.15 | 9.35 / 10.57 | 36.72 | 100/100 | 0 | 4.018 | 75.00% | 0 | 0 |
| C / 43 | 4.08 | 4.01 | 99.71 / 277.51 | 12.43 / 17.46 | 112.81 | 78/100 | 0 | 3.127 | N/A | 3 | 19 |
| D / 43 | 4.08 | 4.01 | 99.19 / 277.39 | 12.44 / 17.47 | 112.69 | 78/100 | 0 | 3.127 | 0.00% | 3 | 19 |
| A / 44 | 3.85 | 3.79 | 99.15 / 228.35 | 12.26 / 22.20 | 101.17 | 79/100 | 0 | 2.994 | N/A | 0 | 21 |
| B / 44 | 3.85 | 3.80 | 42.05 / 62.41 | 9.36 / 10.54 | 36.56 | 100/100 | 0 | 3.803 | 75.00% | 0 | 0 |
| C / 44 | 3.85 | 3.79 | 99.01 / 233.41 | 12.27 / 22.20 | 100.27 | 79/100 | 0 | 2.995 | N/A | 0 | 21 |
| D / 44 | 3.85 | 3.79 | 99.39 / 235.12 | 12.22 / 22.21 | 101.14 | 79/100 | 0 | 2.995 | 0.00% | 0 | 21 |

![p95 TTFT and TPOT by cell](07-prefix-latency.svg)

## Paired changes

Changes below are cache ON minus cache OFF within the same seed and profile. Negative latency changes indicate improvement. Each plotted point represents one seed.

| Profile / seed | Change p95 TTFT ms | Change p95 TPOT ms | Change pass percentage points | Change goodput/s |
|---|---:|---:|---:|---:|
| Shared / 42 | -173.36 | -8.02 | +19.0 | +0.761 |
| Unique / 42 | +0.13 | -0.01 | +0.0 | -0.000 |
| Shared / 43 | -212.89 | -6.92 | +22.0 | +0.890 |
| Unique / 43 | -0.12 | +0.00 | +0.0 | +0.000 |
| Shared / 44 | -165.95 | -11.66 | +21.0 | +0.808 |
| Unique / 44 | +1.71 | +0.00 | +0.0 | +0.000 |

## Interpretation

- **Shared**: mean of the three p95 TTFT values moved from 245.1 to 61.0 ms. Mean p95 TPOT moved from 19.40 to 10.53 ms. Combined passing requests went from 238/300 to 300/300. Mean goodput moved from 3.098 to 3.918 requests/s.
- **Unique**: mean of the three p95 TTFT values moved from 248.2 to 248.8 ms. Mean p95 TPOT moved from 19.37 to 19.37 ms. Combined passing requests went from 238/300 to 238/300. Mean goodput moved from 3.098 to 3.098 requests/s.

These averages summarize per-run percentiles and are not pooled percentiles. Use the paired changes and individual miss counts to assess variation and the remaining target. The shared ON arm has a deliberately primed prefix. Cold starts and workloads with fewer repeated tokens can behave differently. These finite windows do not establish sustained capacity or a GPU kernel bottleneck.

## Day 8 handoff

Use the unchanged long unique profile at 4 requests/s with cache on as the scheduling baseline. Inspect the TPOT and TTFT miss counts above before selecting the single scheduling knob. Keep prompts, arrival manifests, cache policy and targets fixed across the future comparison. No scheduling changes were made here.

## Public note draft

On an RTX 5060 at 4 requests/s with 1,024 input and 64 output tokens, warm shared-prefix caching changed mean run p95 TTFT from 245.1 to 61.0 ms and p95 TPOT from 19.40 to 10.53 ms. The unique-prefix control changed p95 TTFT from 248.2 to 248.8 ms. See the chart and replay steps in this report.

## Replay

Use the existing project venv and cached model. Port 8000 must be free. The driver refuses to overwrite existing cell directories. For replay, set DAY07_RUN_DIR to a new directory inside the repository and DAY07_REPORT_DIR to a new output directory. The original manifests and per-request timings are stored under ignored runs/day07/.

```bash
export DAY07_RUN_DIR="$PWD/runs/day07-replay"
export DAY07_REPORT_DIR="$PWD/runs/day07-replay/report"
source ~/inference_benchmarks/venv/bin/activate
export HF_HOME="$HOME/models"
export PYTHONPATH="$(python3 scripts/cached.py)"
python3 scripts/day07_prefix.py manifests
python3 scripts/day07_prefix.py smoke
python3 scripts/day07_prefix.py run
python3 scripts/day07_report.py
```

The sanitized CSV contains per-cell aggregate measurements. Exact prompts, request timings, server commands and raw metrics remain local.


## Measurement checks and interpretation

The resolved cache configuration reported a 16-token block in every cell. The shared prefix spans 48 full blocks. In B, each run recorded 76,800 hits out of 102,400 queried tokens, giving a 75% token hit ratio. D recorded 0 out of 102,400. A and C had zero queried tokens, so their hit ratios are unavailable. The four smoke cells also verified 1024 input and 64 output tokens per response. The full runner checked these lengths for every response.

Prefix caching stores attention state for completed prompt blocks. A block's cache key depends on its tokens and preceding prefix. Matching the first 768 tokens allows the server to reuse their state and process the remaining suffix. Changing the first block prevents reuse of later blocks even when a suffix is identical. The unique control tests whether enabling the feature alone changes latency.

Across the shared runs, 59 requests missed TPOT and 3 missed TTFT with caching off. With caching on, neither target had a miss. In the unique control, both arms recorded 59 TPOT misses and 3 TTFT misses. Thus the shared improvement included the combined pass rate and goodput. The improvement in TPOT is consistent with less competing prefill work, but this experiment does not isolate the GPU mechanism. Prefill mean was about 106.4 ms for shared OFF and 36.3 ms for shared ON, averaged across the three runs.

The client starts the timer immediately before its streaming HTTP request. TTFT ends at the first nonempty text chunk. E2E ends at the completion marker. TPOT uses the remaining elapsed time divided by output tokens minus one. Streaming may group tokens or delay text decoding, which limits precision. The run timer starts before scheduling the first request and ends after the last stream completes. Client start rates use the interval between first and last actual starts. Planned arrivals are identical across arms within each seed. The largest relative start-offset deviation across the 12 runs was under 2 ms.

The server's mean prefill duration uses the delta in histogram sum divided by the delta in count. The raw snapshots and per-request records allow inspection of the comparison. The paired p95 differences describe changes in run percentiles. They cannot identify the time spent in an individual internal phase.

## Server command

Each cell uses the existing vLLM executable with the following settings. Substitute the cache flag for the cell. The exact resolved command is saved in each cell's config.json.

```bash
~/inference_benchmarks/venv/bin/vllm serve Qwen/Qwen2.5-1.5B-Instruct \
  --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 \
  --tokenizer-revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 \
  --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --max-model-len 2048 --gpu-memory-utilization 0.80 \
  --enable-prefix-caching
```

A and C use `--no-enable-prefix-caching`. B and D use `--enable-prefix-caching`. The driver starts and stops each server. The three functional warm-ups and the separate priming request finish before the initial metrics snapshot. Each cell restarts the server to prevent measured prompts from warming the next cell.

The experiment uses synthetic token IDs, a deliberately warm shared prefix and a short measurement window of about 25-26 seconds per cell. The result applies to this workload and rate. It does not measure cold shared prefixes, natural chat traffic or sustained capacity. The Day 8 baseline is D at 4 requests/s. TPOT remained the main source of misses, with 19, 19 and 21 misses across seeds. TTFT missed three times in seed 43. Keep the D manifests and cache policy fixed when testing one scheduler setting.

The sanitized [CSV](07-prefix-summary.csv) contains aggregate results. The [chart](07-prefix-latency.svg) shows individual seed percentiles. The [vLLM prefix caching guide](https://docs.vllm.ai/en/v0.32.0/examples/features/automatic_prefix_caching/) describes the feature.
