# 03 · Warm HTTP baseline

Measured on 2026-12-17 in Ubuntu WSL2, one client at a time. Git was clean at entry. GPU 0 was an RTX 5060 with 8,151 MiB reported total. Five stopped-server samples were all 24 MiB. No other GPU job was visible in nvidia-smi. Device readings include any other device activity.

## Setup and replay

The server used the Day 2 command, vLLM 0.32.0, the existing sibling venv and cached dependency overrides. Model and tokenizer revision were `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. The served ID was `Qwen/Qwen2.5-1.5B-Instruct` at `http://127.0.0.1:8000`. Weight dtype was BF16, context limit 2,048, and GPU memory utilization 0.80. The engine logged `kv_cache_dtype=auto` and BF16 model dtype. The installed vLLM cache configuration defines auto as using the model dtype, so KV is BF16 (2 bytes). Prefix caching and chunked prefill were enabled.

Run from the repository root in WSL with port 8000 free. The output directory must be new. The script starts and stops its own server and samplers. It leaves raw files in the ignored directory.

~~~bash
source ~/inference_benchmarks/venv/bin/activate
export PYTHONPATH="$(python scripts/cached.py)"
export HF_HOME="$HOME/models"
python3 scripts/day03.py runs/day03-replay
~~~

The exact server invocation was

~~~bash
vllm serve Qwen/Qwen2.5-1.5B-Instruct \
  --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 \
  --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --max-model-len 2048 --gpu-memory-utilization 0.80
~~~

The driver records each exact benchmark command in `*-command.json`. It uses the installed `vllm bench serve` random dataset, seed 0, length range ratio 0, temperature 0, output cap 64, and max concurrency 1. The default offered rate is infinite, with the client semaphore limiting active requests to one. CLI reported maximum concurrent requests can include requests waiting on that semaphore. Random prompts vary by index; the generator can produce overlapping prefixes. Each set uses the same server and its existing prefix cache.

## Startup

From process invocation to first successful /health: **36.89 s**, polling with a 0.2 s sleep between failed attempts. This includes API and engine initialization. The log reported weight loading 1.17 s, model loading 5.58 s, and engine initialization including profiling, cache creation and warmup 10.96 s. These intervals have different boundaries and should not be added to the health timer. Healthy idle device memory was **6,555 MiB**. This was one restart with existing disk and compilation caches; no caches were cleared.

## Warm requests

Three 256-token warm-ups completed without failure and were excluded from the measured rows. Each measured set ran sequentially. All outputs reached 64 tokens here. The cap can yield shorter outputs on other runs.

| Set | Actual input / output tokens per request | Warm-ups | Success / fail | Median TTFT ms | Median E2E ms | Median TPOT ms | Idle / peak MiB | Raw files |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| Short | 256 / 64 | 3 | 12 / 0 | 26.02 | 579.46 | 8.78 | 6555 / 6555 | short.json, short-gpu.csv, short.log |
| Long | 1024 / 64 | 0 additional | 12 / 0 | 66.04 | 621.80 | 8.82 | 6555 / 6597 | long.json, long-gpu.csv, long.log |

Files are under `runs/day03/`, including `warm.json`, `startup.json`, `stopped.csv`, `idle.csv`, `server.log` and metrics snapshots. GPU sampling requested 100 ms and covered each benchmark CLI invocation, including its startup. Samples can miss brief peaks. The CLI defines TPOT per request as (E2E minus TTFT) divided by output tokens minus one. Median ITL was 8.77 ms short and 8.83 ms long. Prefix-cache counter deltas were 0/768 hit/queried tokens during warm-up, 720/3072 short, and 3072/12288 long. Idle KV usage gauge was 0 at each snapshot. Periodic server log samples reached 1.0% during the long run. This gauge measures fraction of cache capacity in use. Neither snapshot nor periodic logs establish the true in-flight peak.

## Logical KV estimate

The pinned snapshot config has 28 layers, 2 KV heads, hidden size 1536 and 12 attention heads. Head dimension is 1536 / 12 = 128. With BF16, K and V require 2 × 28 × 2 × 128 × 2 = 28,672 bytes, or 28 KiB per cached token per sequence.

| Cached tokens | Logical KV per sequence |
| ---: | ---: |
| 256 | 7 MiB |
| 1024 | 28 MiB |
| 2048 | 56 MiB |
| 320 (short prompt + output) | 8.75 MiB |
| 1088 (long prompt + output) | 29.75 MiB |

The last two are upper estimates at the end of generation using prompt plus returned tokens. The final returned token need not itself be cached yet. Four sequences at 2,048 cached tokens would contain about 224 MiB of logical BF16 KV data before block rounding or prefix sharing. This is a paper calculation and makes no capacity claim.

Prefill processes the input and fills the cache. Decode generates tokens using the cached attention state. The longer prompt had higher TTFT while device memory stayed near idle. This comparison includes HTTP, scheduling, prefix hits and processing, so it cannot isolate prefill time. The engine logged a 2.69 GiB available KV budget and 100,800 cache tokens. vLLM reserves a cache pool in advance. Weights, reserved blocks, block rounding, runtime workspace and CUDA graphs also contribute to device memory. The 42 MiB difference in sampled peaks cannot identify live KV bytes.

## Finding and limits

The longer workload raised median TTFT by about 40 ms with similar output lengths. This is a small sanity check and cannot establish p95 or capacity. Prefix reuse occurred and may affect the comparison. Startup and Day 1 offline tokens/s are separate measurements. FlashInfer sampling was unavailable and the engine fell back to its supported sampler. No concurrency sweep or tuning was performed.

## Day 4

Build the fixed short/long workload harness and run the pilot. Decide the latency target after the pilot and before tuning. Today’s baseline does not establish that target.

## Public note draft

An offline tokens/s number measures generation throughput within its timer. HTTP time to first token includes the path to the first streamed token. In this warm, single-client run, median TTFT was 26 ms for 256 input tokens and 66 ms for 1,024. Both sets returned 64 tokens per request. Prefix reuse occurred, and 12 requests per set are only a sanity check.
