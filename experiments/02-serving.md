# 02 · First streaming response

**Planned.** The original Python scripts never started an HTTP server. Only CLI help was checked on Day 1. Use the same vLLM environment in both shells. Resolve environment issues before collecting data.

## Milestone 1 · One stream on localhost

```bash
vllm serve Qwen/Qwen2.5-1.5B-Instruct --host 127.0.0.1 --port 8000 \
  --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 \
  --dtype bfloat16 --max-model-len 2048 --gpu-memory-utilization 0.80
```

From another shell, wait for health, then check for incremental events and a final [DONE].

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsSN http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-1.5B-Instruct","prompt":"Explain the mechanics of paged attention in high performance systems.","temperature":0,"max_tokens":64,"stream":true}'
curl -fsS http://127.0.0.1:8000/metrics | grep -E '^vllm:(num_requests_(running|waiting)|kv_cache_usage_perc|time_to_first_token_seconds|e2e_request_latency_seconds)'
```

## Milestone 2 · Instrumentation check

Use the [benchmark CLI](https://docs.vllm.ai/en/stable/benchmarking/cli/) against the running server. The synthetic prompt below has a different workload from the archived text. One sample only checks wiring.

```bash
mkdir -p runs
vllm bench serve --backend vllm --model Qwen/Qwen2.5-1.5B-Instruct \
  --base-url http://127.0.0.1:8000 --endpoint /v1/completions \
  --dataset-name random --random-input-len 13 --random-output-len 64 \
  --num-prompts 1 --max-concurrency 1 --seed 42 \
  --percentile-metrics ttft,itl,e2el --save-result --result-dir runs
```

## Milestone 3 · Design the load experiment

Before a sweep, define a workload, latency threshold, error budget, warm-up, duration, repeat count and sample size. Hold model, dtype, prompt distribution and caching policy fixed. Vary offered requests/s, recording achieved requests/s, successful output tokens/s, failures, p50/p95 TTFT, inter-token latency and total latency. Keep client concurrency high enough to avoid throttling the intended arrival rate.

Sample [server metrics](https://docs.vllm.ai/en/stable/usage/metrics/) during each window. Match queue depth and KV occupancy to latency changes. Use histogram bucket deltas for the same window. KV occupancy is a fraction of cache capacity, distinct from total GPU memory. Report the highest tested rate meeting the target and the first rate that misses it.
