# 05 - Saturation sweep

## Result

The boundaries below apply to the tested synthetic workloads on the RTX 5060. Each confirmed rate has three runs of 100 attempts with seeds 42, 43 and 44. The exact boundary between tested rates remains unknown.

- **Short**: highest confirmed pass 16 req/s; first confirmed fail above it 32 req/s.
  - 4 req/s: pass counts 100/100, 100/100, 100/100 in seed order.
  - 8 req/s: pass counts 100/100, 100/100, 100/100 in seed order.
  - 16 req/s: pass counts 100/100, 95/100, 100/100 in seed order.
  - 32 req/s: pass counts 18/100, 16/100, 17/100 in seed order.
- **Long**: highest confirmed pass 2 req/s; first confirmed fail above it 4 req/s.
  - 2 req/s: pass counts 99/100, 99/100, 99/100 in seed order.
  - 4 req/s: pass counts 71/100, 77/100, 82/100 in seed order.

## Setup and cache protocol

vLLM 0.32.0, Qwen/Qwen2.5-1.5B-Instruct, revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306, BF16, context 2048, GPU memory utilization 0.80, prefix caching enabled. Short and long synthetic prompts contain 256 and 1024 input tokens respectively. Outputs are forced to 64 tokens, temperature 0, finite Poisson arrivals, and no client concurrency cap.

The driver starts a fresh server for each cell and sends three excluded warm-up streams. Live prefix cache state is reset through restart. Disk caches remain in place. Warm-up prompts differ from the synthetic measured prompts. Prefix hit and query deltas are recorded after warm-up and after the run.

## Results

Latency values are p50 / p95 in milliseconds. Starts/s measures client attempts using (number of starts - 1)/(last start - first start). It does not measure server receipt. Goodput and completion rates use CLI duration. KV is a fraction of cache capacity.

| Run | Offered/s | Starts/s | Completed/s | Output tok/s | Passing/attempts | Failures | TTFT | TPOT | E2E | Goodput/s | VRAM MiB | Queue peak | KV peak | Prefix hits/queries |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---|
| scout-long-r1-s42 | 1.0 | 0.986 | 0.978 | 62.60 | 30/30 | 0 | 95.05 / 184.78 | 9.19 / 11.12 | 711.46 / 798.51 | 0.978 | 6586 | 0 | 0.0419 | 0/30720 |
| confirm-long-r2-s42 | 2.0 | 1.990 | 1.970 | 126.10 | 99/100 | 0 | 98.28 / 164.54 | 9.95 / 13.43 | 731.40 / 942.53 | 1.951 | 6726 | 0 | 0.0632 | 0/102400 |
| confirm-long-r2-s43 | 2.0 | 1.982 | 1.974 | 126.35 | 99/100 | 0 | 98.97 / 164.23 | 9.93 / 13.58 | 726.50 / 954.13 | 1.955 | 6726 | 0 | 0.0735 | 0/102400 |
| confirm-long-r2-s44 | 2.0 | 2.016 | 1.975 | 126.37 | 99/100 | 0 | 98.15 / 157.73 | 10.00 / 14.57 | 752.72 / 1001.46 | 1.955 | 6586 | 0 | 0.0635 | 0/102400 |
| scout-long-r2-s42 | 2.0 | 1.972 | 1.909 | 122.20 | 30/30 | 0 | 100.21 / 157.24 | 10.05 / 12.37 | 761.46 / 879.76 | 1.909 | 6586 | 0 | 0.0318 | 0/30720 |
| confirm-long-r4-s42 | 4.0 | 3.981 | 3.877 | 248.10 | 71/100 | 0 | 101.87 / 219.58 | 12.52 / 18.84 | 946.86 / 1348.80 | 2.752 | 6726 | 0 | 0.1264 | 0/102400 |
| confirm-long-r4-s43 | 4.0 | 3.964 | 3.896 | 249.36 | 77/100 | 0 | 102.02 / 193.70 | 12.45 / 20.15 | 901.55 / 1372.46 | 3.000 | 6726 | 0 | 0.1167 | 0/102400 |
| confirm-long-r4-s44 | 4.0 | 4.032 | 3.897 | 249.42 | 82/100 | 0 | 102.67 / 237.75 | 12.55 / 17.68 | 944.84 / 1297.95 | 3.196 | 6726 | 0 | 0.0833 | 0/102400 |
| scout-long-r4-s42 | 4.0 | 3.943 | 3.644 | 233.20 | 22/30 | 0 | 103.97 / 174.68 | 12.99 / 19.68 | 927.46 / 1368.21 | 2.672 | 6586 | 0 | 0.0835 | 0/30720 |
| scout-short-r1-s42 | 1.0 | 0.986 | 0.981 | 62.77 | 30/30 | 0 | 37.72 / 116.98 | 8.85 / 9.54 | 592.25 / 738.93 | 0.981 | 6234 | 0 | 0.0127 | 0/7680 |
| scout-short-r2-s42 | 2.0 | 1.972 | 1.924 | 123.15 | 30/30 | 0 | 39.07 / 49.61 | 8.86 / 9.38 | 599.63 / 628.50 | 1.924 | 6532 | 0 | 0.0059 | 0/7680 |
| confirm-short-r4-s42 | 4.0 | 3.981 | 3.906 | 249.98 | 100/100 | 0 | 41.07 / 57.69 | 9.13 / 9.91 | 618.18 / 668.01 | 3.906 | 6570 | 0 | 0.0214 | 0/25600 |
| confirm-short-r4-s43 | 4.0 | 3.964 | 3.909 | 250.15 | 100/100 | 0 | 40.45 / 56.60 | 9.11 / 9.93 | 614.65 / 669.22 | 3.909 | 6570 | 0 | 0.0178 | 0/25600 |
| confirm-short-r4-s44 | 4.0 | 4.032 | 3.908 | 250.09 | 100/100 | 0 | 40.66 / 56.12 | 9.12 / 9.98 | 618.87 / 668.86 | 3.908 | 6532 | 0 | 0.0233 | 0/25600 |
| scout-short-r4-s42 | 4.0 | 3.944 | 3.704 | 237.05 | 30/30 | 0 | 42.55 / 58.63 | 9.16 / 9.65 | 627.24 / 659.64 | 3.704 | 6570 | 0 | 0.0086 | 0/7680 |
| confirm-short-r8-s42 | 8.0 | 7.961 | 7.624 | 487.93 | 100/100 | 0 | 43.22 / 69.45 | 10.00 / 11.18 | 678.83 / 768.72 | 7.624 | 6570 | 0 | 0.0287 | 0/25600 |
| confirm-short-r8-s43 | 8.0 | 7.929 | 7.639 | 488.89 | 100/100 | 0 | 42.99 / 62.01 | 9.99 / 11.41 | 672.82 / 758.49 | 7.639 | 6570 | 0 | 0.0267 | 0/25600 |
| confirm-short-r8-s44 | 8.0 | 8.064 | 7.641 | 489.02 | 100/100 | 0 | 42.66 / 71.79 | 9.86 / 11.00 | 669.11 / 747.98 | 7.641 | 6570 | 0 | 0.0206 | 0/25600 |
| scout-short-r8-s42 | 8.0 | 7.886 | 6.886 | 440.72 | 30/30 | 0 | 44.98 / 70.78 | 10.04 / 11.29 | 673.89 / 765.21 | 6.886 | 6570 | 0 | 0.0233 | 0/7680 |
| confirm-short-r16-s42 | 16.0 | 15.924 | 14.529 | 929.88 | 100/100 | 0 | 55.59 / 82.21 | 11.98 / 13.89 | 819.64 / 964.31 | 14.529 | 6570 | 0 | 0.0538 | 0/25600 |
| confirm-short-r16-s43 | 16.0 | 15.857 | 14.602 | 934.56 | 95/100 | 0 | 48.53 / 115.49 | 11.69 / 14.96 | 795.37 / 1002.96 | 13.872 | 6586 | 0 | 0.0602 | 0/25600 |
| confirm-short-r16-s44 | 16.0 | 16.130 | 14.589 | 933.68 | 100/100 | 0 | 56.54 / 125.38 | 12.12 / 13.66 | 828.76 / 938.10 | 14.589 | 6574 | 0 | 0.0473 | 0/25600 |
| scout-short-r16-s42 | 16.0 | 15.773 | 11.993 | 767.53 | 30/30 | 0 | 54.00 / 89.08 | 11.34 / 13.44 | 768.63 / 906.54 | 11.993 | 6570 | 0 | 0.0425 | 0/7680 |
| confirm-short-r32-s42 | 32.0 | 31.847 | 25.941 | 1660.25 | 18/100 | 0 | 101.37 / 152.66 | 22.80 / 25.54 | 1562.11 / 1720.87 | 4.669 | 6632 | 0 | 0.1478 | 0/25600 |
| confirm-short-r32-s43 | 32.0 | 31.712 | 26.139 | 1672.89 | 16/100 | 0 | 114.90 / 222.95 | 22.67 / 26.69 | 1581.44 / 1777.79 | 4.182 | 6634 | 0 | 0.1562 | 0/25600 |
| confirm-short-r32-s44 | 32.0 | 32.254 | 26.118 | 1671.55 | 17/100 | 0 | 100.91 / 167.77 | 21.32 / 27.40 | 1521.78 / 1809.74 | 4.440 | 6634 | 0 | 0.1511 | 0/25600 |
| scout-short-r32-s42 | 32.0 | 31.574 | 18.207 | 1165.25 | 21/30 | 0 | 108.50 / 135.24 | 13.57 / 17.28 | 947.34 / 1146.79 | 12.745 | 6586 | 0 | 0.0691 | 0/7680 |

## Charts

![p95 TTFT](05-ttft.svg)

![SLO goodput](05-goodput.svg)

## Scoring

A request passes if it succeeds with TTFT <= 300 ms and TPOT <= 15 ms. TPOT is (E2E - TTFT)/(output tokens - 1). Missing timing and fewer than two output tokens are misses. A run passes if at least 95% of attempts pass and at most 1% fail or time out. Goodput counts passing requests divided by CLI duration.

## Interpretation and limits

Successful HTTP responses can still miss the latency targets. Compare TPOT and TTFT in the confirmation rows to identify the limiting target. Prefix cache hits were zero where the recorded deltas show zero. Sampled queue and GPU values can miss brief peaks. These are short, finite runs. In particular, short at 32 req/s has a short measurement window, so sustained behavior requires a longer test. Zero failures in 300 attempts per confirmed rate gives an approximate one-sided 95% upper bound near 1% only under independent trials. Correlated failures weaken that inference. Results do not establish production reliability or a universal GPU capacity.

## Replay

From the repository root, with port 8000 free and the documented environment available:

```bash
python3 scripts/day05_sweep.py scout
python3 scripts/day05_sweep.py confirm
```

Existing score files are reused. For additional scout cells the driver exposes run_cell. The short 16 and 32 req/s scouts were run explicitly:

```bash
python3 -c 'from scripts.day05_sweep import run_cell; run_cell("scout", "short", 16, 42, 30)'
python3 -c 'from scripts.day05_sweep import run_cell; run_cell("scout", "short", 32, 42, 30)'
```

Raw commands, logs, samples and scores are under ignored runs/day05/. The report generator reads those scores. Use a fresh output location or review existing report files before regenerating.

## Day 6 handoff

Profile long at 1 and 4 req/s and short at 4 and 32 req/s. Hypothesis: concurrent decoding slows each request's token generation near the limit. Compare GPU activity, decode iteration time, scheduling delay and prefill time in traces. Queue depth alone cannot establish a GPU bottleneck.

## Public update draft

On my RTX 5060, the short workload passed at 16 requests/s and missed its latency targets at 32 requests/s. The long workload passed at 2 requests/s and missed at 4 requests/s. The workload, charts and replay instructions describe the tested conditions.
