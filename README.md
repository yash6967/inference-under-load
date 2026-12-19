# Inference Under Load on an 8 GB GPU

**At what request rate does my RTX 5060 miss its latency target, and what changes that limit?**

Day 1 establishes how fast one local request completes on Qwen2.5-1.5B-Instruct. Day 2 verified HTTP streaming, metrics and restart on localhost. Day 3 measured warm sequential HTTP requests and GPU memory. Day 4 defined the workloads and latency targets. Day 5 measured the serving boundary at two prompt lengths. Day 6 investigated the slowdown, and Day 7 tested prefix caching.

## One prompt, three engines

| December 17 run | Seconds | Output tokens/s | Measurement detail |
| --- | ---: | ---: | --- |
| vLLM | 0.6260 | 102.24 | 64 returned tokens |
| vLLM with device sampling | 0.6410 | 99.84 | 6,291 MiB peak across the full run |
| vLLM packaged replay | 0.6332 | 101.08 | 64 returned, 6,291 MiB sampled peak |
| Transformers | 1.1486 | 55.72 | CUDA events after warm-up, 64 assumed |
| SGLang | 4.5875 | 13.95 | First call, 64 counted from metadata |

Each row represents one call. Warm-up, precision and timer boundaries differ. First-call costs may include compilation. These observations do not rank the engines or isolate monitoring overhead.

[Baseline methodology](experiments/01-baseline.md) describes today's measurements. [All observations](results/observations.csv) include separate experiments with other models and failed configurations.

## Warm HTTP baseline

On the RTX 5060, vLLM startup to /health took 36.89 s. Healthy-idle memory was 6,555 MiB.

| Input tokens | Output tokens | Median TTFT | Median E2E | Peak VRAM |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 64 | 26.02 ms | 579.46 ms | 6,555 MiB |
| 1,024 | 64 | 66.04 ms | 621.80 ms | 6,597 MiB |

Each set completed 12 requests after three initial warm-ups. Prefix reuse occurred. These small samples do not establish capacity or a latency target. Logical BF16 KV storage is 28 KiB per cached token per sequence. The device reading also includes the reserved cache pool and runtime allocations.

[Day 3 measurements and replay](experiments/03-warm-baseline.md) include the KV calculation and limitations. Use `scripts/day03.py` with the existing WSL environment as described there. Raw artifacts stay under ignored `runs/`.

## Serving limit on the RTX 5060

The Day 5 sweep used vLLM 0.32.0 and Qwen2.5-1.5B-Instruct in BF16. Both synthetic workloads generated 64 tokens per request with prefix caching enabled.

| Profile | Input tokens | Highest confirmed pass | First confirmed fail |
| --- | ---: | ---: | ---: |
| Short | 256 | 16 req/s | 32 req/s |
| Long | 1,024 | 2 req/s | 4 req/s |

A run passed when at least 95% of attempts met TTFT <= 300 ms and TPOT <= 15 ms, with at most 1% failures. Each confirmed rate used three runs of 100 requests. All confirmation requests completed, but many missed the latency targets at the failing rates. Short at 16 req/s reached exactly 95% in one repeat. The exact boundary between tested rates remains unknown, and the short runs at 32 req/s do not establish sustained capacity.

[Day 4 pilot](experiments/04-workload-pilot.md) and [Day 5 sweep](experiments/05-saturation-sweep.md) describe the method, results and replay. See the [TTFT chart](experiments/05-ttft.svg) and [goodput chart](experiments/05-goodput.svg). Raw evidence remains under ignored `runs/day05/`.

## Prefix caching under load

At 4 requests/s with 1,024 input and 64 output tokens, the warm shared prefix produced a 75% token cache hit ratio. The unique-prefix control recorded zero hits.

| Profile | Cache | Mean run p95 TTFT | Mean run p95 TPOT | SLO passes |
| --- | --- | ---: | ---: | ---: |
| Shared | Off | 245.1 ms | 19.40 ms | 238/300 |
| Shared | On | 61.0 ms | 10.53 ms | 300/300 |
| Unique | Off | 248.2 ms | 19.37 ms | 238/300 |
| Unique | On | 248.8 ms | 19.37 ms | 238/300 |

Each cell used three matched runs of 100 synthetic requests. Shared-prefix goodput rose from 3.098 to 3.918 requests/s. The shared prefix was primed before measurement. These short runs do not establish sustained capacity.

[Day 6 diagnosis](experiments/06-bottleneck-profile.md) explains the prefill and decode changes and the CUDA profiling limitation. [Day 7 report](experiments/07-prefix-cache.md) includes the protocol, paired changes, replay instructions and limitations. See the [latency chart](experiments/07-prefix-latency.svg) and [sanitized results](experiments/07-prefix-summary.csv). Raw prompts and logs stay under ignored `runs/day07/`.

Day 8 will use the unique-prefix cache-on workload to investigate the remaining TPOT misses with one scheduling change.

## Reproduce the method

Start with the [environment and model preparation](environment.md). From this directory, use an existing compatible Python environment and a populated model cache. Run one command at a time.

```bash
export HF_HOME="$HOME/models"
export PYTHON=python3
./scripts/run.sh vllm
./scripts/run.sh hf
```

For the original WSL setup use the [local replay instructions](environment.md#local-replay) instead. The runner checks the Qwen revision and samples GPU 0 every 50 ms. It saves private logs under an ignored runs directory. Read the final benchmark block rather than the progress bar. Compare returned tokens divided by elapsed seconds, allowing for rounding. The runner adds instrumentation to the archived methods. Exact speeds vary.

The packaged vLLM runner passed locally with the existing cache overrides. Run `python3 scripts/verify.py` to check the CSV, links and script syntax without loading a model.

## Other hardware checks

- **llama.cpp** on the smaller 494M-parameter Q4_K_M file processed 13 synthetic prompt tokens at 469.31 tokens/s and decoded 64 at 255.92 tokens/s. These are separate microbenchmarks, each with one repetition.
- **Llama 3.1 8B** on Transformers NF4 reported 30.57 tokens/s. vLLM AWQ reached 36.86 at 84% memory utilization. At 80% it had no space for cache blocks. At 90% the startup check required more free memory than was available. These observations apply to this configuration.

## Sprint milestones

1. Document the [single-request method](experiments/01-baseline.md). Done.
2. Record the [environment](environment.md), tool inventory and limits. Done.
3. Package scripts, review the data and create a local commit. Public release and independent reproduction are pending.
4. Day 2 [streaming and serving checks](experiments/02-serving.md). Done. Three streams returned 32 completion tokens and [DONE]. A one-request smoke test passed, and server counters matched the repeat stream.

5. Day 3 [warm latency and GPU memory](experiments/03-warm-baseline.md). Done. Day 4 [workload pilot](experiments/04-workload-pilot.md) defined the fixed profiles and targets. Done.
6. Day 5 [saturation sweep](experiments/05-saturation-sweep.md) confirmed the tested passing and failing rates. Done.
7. Day 6 [bottleneck diagnosis](experiments/06-bottleneck-profile.md) compared low and near-boundary load. Done.
8. Day 7 [prefix caching experiment](experiments/07-prefix-cache.md) compared shared and unique prefixes with caching on and off. Done.
9. Day 8 will investigate scheduling with the unique-prefix baseline.
