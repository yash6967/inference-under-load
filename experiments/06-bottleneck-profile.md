# 06 - Diagnosing the slowdown

## Question and conclusion

When first-token latency rises under load, where is the extra time spent?

For the long synthetic workload, increasing offered load from 1 to 4 requests/s raised mean client TTFT from 100-104 ms to 122-130 ms. The server's mean prefill duration rose from 88-90 ms to 104-106 ms. Recorded initial queue time stayed around 0.01 ms and the sampled waiting gauge stayed at zero. This points toward increased time in the prefill phase as a contributor to the first-token slowdown. It does not identify the GPU operation responsible.

Decode also slowed substantially, from about 605-609 ms to 835-840 ms per request. Decode occurs after the first token, so this helps explain the TPOT misses seen on Day 5 and does not directly account for the initial TTFT increase. The trace captured worker CPU activity, but CUDA activity was missing after CUPTI initialization failed. A GPU kernel bottleneck remains unverified.

## Why these runs

Day 5's long profile passed at 2 requests/s and failed at 4 requests/s. We chose 1 request/s as a clearly low load reference and 4 requests/s as the stable, confirmed miss. Both used 1,024 input tokens and 64 forced output tokens. Comparing the same profile keeps prompt length from changing the interpretation.

The Day 5 targets remain TTFT <= 300 ms, TPOT <= 15 ms, at least 95% of attempts meeting both, and at most 1% failures or timeouts. Missing timing and fewer than two output tokens are misses. TPOT is (E2E - TTFT)/(output tokens - 1). Goodput is passing requests divided by CLI benchmark duration. All 100 attempts in each unprofiled window completed successfully.

## Setup and reasons

The server used vLLM 0.32.0, Qwen/Qwen2.5-1.5B-Instruct revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 for model and tokenizer, BF16, context 2048, GPU memory utilization 0.80 and prefix caching enabled. The client used temperature 0, ignored EOS, and generated seeded random prompts with finite Poisson arrivals and no concurrency cap. These settings preserve the Day 5 workload.

Each cell starts an owned server on 127.0.0.1:8000 after checking the port is free. The driver waits for health and checks the model ID, then sends three excluded streaming warm-ups with a fixed natural-language prompt distinct from the random measured set. Restarting clears live prefix state while leaving disk caches intact. Seeds 42 and 43 were matched across rates, with the rate order reversed in the second pair to reduce order effects. Each window contains 100 attempts. The smoke test used three attempts to verify that client JSON, metrics snapshots and samples were saved.

The driver saves /metrics immediately after warm-up and after the client finishes and the server drains. It samples running and waiting requests, KV occupancy, prefix counters, GPU 0 utilization and device memory about once per second. The sampling thread also records wall clock timestamps. Client elapsed times and start times retain the CLI's monotonic clock. The sampler starts before the CLI process and includes its initialization. Samples can miss brief peaks. GPU utilization and memory are device-wide. The preflight nvidia-smi check showed no running GPU processes, subject to WSL visibility limits.

The driver stops its own client and server on timeout, server exit or a sampled waiting queue sustained for more than 15 seconds. Abort evidence is retained. No scheduler settings, cache policy or dependencies were changed.

## Unprofiled comparison

Each row is one matched window. Times in the next table are means in milliseconds except client p95. Server values use histogram sum and count deltas for that window. Each histogram had 100 observations. Client p95 is the CLI's successful-request percentile. Pass counts use all attempts.

| Rate / seed | Client mean TTFT | Client p95 TTFT | Server mean TTFT | Queue mean | Prefill mean | Decode mean | SLO passes | Goodput/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1/s s42 | 100.30 | 153.55 | 97.633 | 0.011 | 87.665 | 608.918 | 100/100 | 0.993 |
| 1/s s43 | 104.04 | 162.26 | 101.319 | 0.012 | 90.158 | 604.789 | 99/100 | 0.984 |
| 4/s s42 | 130.07 | 219.62 | 127.855 | 0.007 | 106.222 | 839.709 | 71/100 | 2.752 |
| 4/s s43 | 122.14 | 192.62 | 119.953 | 0.006 | 104.221 | 835.418 | 77/100 | 3.001 |

| Rate / seed | Client starts/s | Completed/s | Output tokens/s | p95 TPOT ms | Waiting peak | KV peak % | GPU mean % | VRAM peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1/s s42 | 0.995 | 0.993 | 63.57 | 11.29 | 0 | 4.24 | 46.7 | 6586 |
| 1/s s43 | 0.991 | 0.994 | 63.59 | 11.14 | 0 | 3.19 | 46.8 | 6586 |
| 4/s s42 | 3.980 | 3.876 | 248.06 | 18.88 | 0 | 11.56 | 70.7 | 6726 |
| 4/s s43 | 3.964 | 3.897 | 249.41 | 20.16 | 0 | 11.61 | 69.2 | 6726 |

All windows had zero request failures, zero sampled waiting requests, zero recorded preemptions and zero prefix hits out of 102,400 queried tokens. Actual prompt/output lengths were 1024/64. GPU means are sample averages over the sampler window, including CLI startup. Start rates use (number of recorded starts - 1)/(last start - first start). Completion rates use CLI duration and include drain. The recorded start rates were close to the configured rates.

### How the histogram calculation works

For a histogram such as request_prefill_time_seconds, subtract the before _sum and _count from the after values on the same server. Divide delta sum by delta count to obtain seconds per observation, then multiply by 1000 for milliseconds. For bucket estimates, subtract matched cumulative bucket counters before interpolating. The analysis script stores these estimates in analysis.json. Bucket resolution limits percentile accuracy. It treats missing or decreasing counters as unavailable.

The server TTFT, prefill, queue and decode metrics have their own event boundaries. Their aggregate percentiles cannot be subtracted to assign time to a particular request. Even mean comparisons can differ because of metric definitions and observation populations. The client and server mean TTFT moved together, so a large client-only delay is less plausible in these windows. The remaining difference cannot be assigned precisely to network or frontend time without correlated request traces.

### Explanations tested

- Waiting. Recorded initial queue time remained near zero, and no waiting requests appeared in the samples. This weakens a sustained queue explanation for these runs. Short waits between samples and scheduling delays during execution remain possible.
- Execution. Mean prefill increased by roughly 14-19 ms across the paired windows. Mean decode increased by roughly 226-235 ms. The prefill metric describes elapsed phase time and can include scheduling or interference. It does not measure isolated GPU kernel time.
- Cache pressure. Peak sampled KV usage increased from about 3-4% to about 12%, with zero preemptions and zero prefix hits. Severe cache exhaustion is unsupported by these observations. Device memory includes reserved cache and runtime allocations.
- Client or frontend. Client starts followed the requested rates closely. Server TTFT rose alongside client TTFT, making a purely client-side explanation less likely. No request-level frontend trace was collected.

## Instrumented trace attempt

The installed vLLM profiler configuration was checked and PyTorch profiling was enabled only for separate windows. Each used 12 long requests, seed 42, at 1 or 4 requests/s after warm-up. The benchmark CLI started and stopped profiling. Stack capture was disabled to limit overhead. Exact server and client arguments are in each trace directory's config.json.

Both traces contain worker CPU annotations, including execute_context_1(1024)_generation_0(0). At low load its mean CPU annotation span was 14.26 ms across 8 events and at 4 requests/s it was 18.25 ms across 2 events. These small, instrumented samples describe CPU annotation spans. They cannot establish GPU execution time. The server log reported CUPTI_ERROR_UNKNOWN (999) and CUDA profiler activities missing. The trace inspection found zero kernel events in both files. GPU gaps, kernel duration and bandwidth limits remain unverified. The unprofiled windows are the source of the SLO results.

## Replay and evidence

Run from the repository root in the existing WSL environment. Port 8000 must be free. Use a new ignored directory for a replay so existing evidence remains intact.

```bash
export DAY06_RUN_DIR="$PWD/runs/day06-replay"
python3 scripts/day06_measure.py smoke
python3 scripts/day06_measure.py pair
python3 scripts/day06_analyze.py
python3 scripts/day06_trace.py
python3 scripts/day06_trace_analyze.py
```

The driver uses the pinned server command from scripts/day05_sweep.py and the existing scripts/bench_serving.py runner. Each cell saves config.json, client.command.json, client.json, before.prom, after.prom, samples.jsonl and logs. The analysis writes analysis.json and the trace inspection writes trace-summary.json. Full traces and raw logs remain under the ignored run directory. The trace step is optional for the unprofiled diagnosis and requires working profiler support. The driver stops processes it launched.

## Limits and next test

Two repeats provide evidence of the same direction of change, with limited precision. The high-rate windows lasted about 26 seconds, compared with about 101 seconds at low load. Sampling may miss peaks, and the overhead of scraping metrics and nvidia-smi was not measured independently. The short profiler windows may perturb scheduling. No GPU kernel conclusion follows from the CPU-only trace.

A useful next test is to obtain a working CUDA trace of the same pair and compare model execution spans, GPU kernel activity and gaps with scheduler events. Check profiler support for this WSL driver before interpreting kernel timing. A plausible alternative is that frontend or scheduler overhead contributes to the prefill phase increase. Correlated request and engine events would help separate these effects.

## Day 7 plan

Compare shared and unique prefixes with prefix caching on and off in a separate experiment. Hold total input tokens, output policy, arrival rate and model settings fixed. Define the warm-up and cache state for each cell, use fresh starts, and measure prefix hit/query deltas alongside TTFT and goodput. Repeat cells with matched seeds. This will test how much reusable prefix work changes prefill cost. The cache comparison has not been run here.

## References

- [Day 5 sweep](05-saturation-sweep.md)
- [Day 4 targets](04-workload-pilot.md)
- [vLLM 0.32.0 metrics](https://docs.vllm.ai/en/v0.32.0/usage/metrics/)
- [vLLM 0.32.0 serving CLI](https://docs.vllm.ai/en/v0.32.0/cli/bench/serve/)
