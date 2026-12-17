# 02 · First streaming response

**Done.** Verified localhost streaming and restart on 2026-12-17.

## Milestone 1 · Preflight and startup

Git was clean on main. The RTX 5060 showed 24 MiB used before startup. The existing venv and cached overrides worked after setting PYTHONPATH.

~~~bash
cd ~/inference-under-load
source ~/inference_benchmarks/venv/bin/activate
export PYTHONPATH="$(python scripts/cached.py)"
export HF_HOME="$HOME/models"
vllm serve Qwen/Qwen2.5-1.5B-Instruct \
  --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 \
  --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --max-model-len 2048 --gpu-memory-utilization 0.80
~~~

Startup completed. Health returned HTTP 200 and model metadata showed context length 2048. BF16 was requested. Resolved dtype logs, startup duration and warnings were not recorded.

## Milestone 2 · Streaming

From a second WSL terminal

~~~bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsSN http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-1.5B-Instruct","prompt":"Explain GPU memory in one sentence.","max_tokens":32,"temperature":0,"stream":true,"stream_options":{"include_usage":true}}'
~~~

Both initial streams and the post-restart stream ended with [DONE] and reported 8 prompt tokens and 32 completion tokens.

## Milestone 3 · Instrumentation

~~~bash
curl -fsS http://127.0.0.1:8000/metrics > /tmp/day2-before.prom
# Send one streaming request.
curl -fsS http://127.0.0.1:8000/metrics > /tmp/day2-after.prom
~~~

Counters increased from 8 to 16 prompt tokens and from 32 to 64 generation tokens.

~~~bash
mkdir -p runs
vllm bench serve --backend vllm --base-url http://127.0.0.1:8000 \
  --model Qwen/Qwen2.5-1.5B-Instruct --dataset-name random \
  --num-prompts 1 --random-input-len 32 --random-output-len 32 \
  --save-result --result-dir runs
~~~

Smoke test passed with 1 success, 0 failures and 32 generated tokens. JSON saved under ignored runs/. One sample only checks connectivity. Latency percentiles are not representative. Do not compare this directly with offline throughput.

## Milestone 4 · Restart

Stopped the server with Ctrl+C. Restarted in a fresh terminal, verified health and streaming, then stopped cleanly.

## Day 3 · Notes

Measure startup time separately from warm request latency. Record GPU memory and KV cache occupancy separately. KV occupancy measures used cache capacity. Load sweeps remain out of scope for Day 2.

Before a sweep, define a workload, latency threshold, error budget, warm-up, duration, repeat count and sample size. Hold model, dtype, prompt distribution and caching policy fixed. Vary offered requests/s, recording achieved requests/s, successful output tokens/s, failures, p50/p95 TTFT, inter-token latency and total latency. Keep client concurrency high enough to avoid throttling the intended arrival rate.

Sample [server metrics](https://docs.vllm.ai/en/stable/usage/metrics/) during each window. Match queue depth and KV occupancy to latency changes. Use histogram bucket deltas for the same window. KV occupancy is a fraction of cache capacity, distinct from total GPU memory. Report the highest tested rate meeting the target and the first rate that misses it.
