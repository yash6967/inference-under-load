#!/usr/bin/env python3
"""Create a sanitized report from completed Day 7 cells."""
import os
import csv
import json
from pathlib import Path
from html import escape
from statistics import mean

ROOT=Path(__file__).resolve().parents[1]
D=Path(os.environ.get("DAY07_RUN_DIR", ROOT/"runs/day07")).resolve()
E=Path(os.environ.get("DAY07_REPORT_DIR", ROOT/"experiments")).resolve()
rows=[]
for seed in (42,43,44):
    for arm in "ABCD":
        folder=D/f"run-{arm}-s{seed}"
        if (folder/"abort.json").exists():
            raise SystemExit("Aborted cell: "+folder.name)
        s=json.loads((folder/"score.json").read_text())
        if s["attempts"]!=100 or s["failures"]:
            raise SystemExit("Review incomplete or failed cell: "+folder.name)
        rows.append(s)

def svg():
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="880" height="460" viewBox="0 0 880 460">',
           '<rect width="880" height="460" fill="white"/>',
           '<g font-family="sans-serif" font-size="13" fill="#222">']
    colors={42:"#1769aa",43:"#c65e16",44:"#228044"}
    for panel,(metric,limit,title) in enumerate((("ttft",300,"p95 TTFT (ms)"),("tpot",15,"p95 TPOT (ms)"))):
        left=65+panel*435
        width=350
        ymax=max(limit,*(r[metric][1] for r in rows))*1.15
        def y(v): return 360-v/ymax*280
        parts.append(f'<text x="{left}" y="32" font-size="19">{title}</text>')
        for i in range(6):
            v=ymax*i/5
            parts.append(f'<path d="M{left} {y(v)} h{width}" stroke="#ddd"/>')
            parts.append(f'<text x="{left-7}" y="{y(v)+4}" text-anchor="end">{v:.1f}</text>')
        parts.append(f'<path d="M{left} 80 V360 h{width}" stroke="#222" fill="none"/>')
        parts.append(f'<path d="M{left} {y(limit)} h{width}" stroke="#b22" stroke-dasharray="5 4"/>')
        parts.append(f'<text x="{left+width}" y="{y(limit)-5}" text-anchor="end" fill="#b22">Target {limit} ms</text>')
        for i,arm in enumerate("ABCD"):
            x=left+45+i*85
            parts.append(f'<text x="{x}" y="385" text-anchor="middle">{arm}</text>')
            for r in rows:
                if r["arm"]==arm:
                    xx=x+(r["seed"]-43)*10
                    parts.append(f'<circle cx="{xx}" cy="{y(r[metric][1])}" r="5" fill="{colors[r["seed"]]}"><title>{arm} seed {r["seed"]}: {r[metric][1]:.2f} ms</title></circle>')
    for i,seed in enumerate((42,43,44)):
        x=280+i*110
        parts.append(f'<circle cx="{x}" cy="427" r="5" fill="{colors[seed]}"/><text x="{x+10}" y="432">Seed {seed}</text>')
    parts.append('</g></svg>')
    return "".join(parts)

def fmt(v, n=2):
    return "N/A" if v is None else f"{v:.{n}f}"
def pair(v):
    return " / ".join(fmt(x) for x in v)
table=["| Cell / seed | Starts/s | Completed/s | p50 / p95 TTFT ms | p50 / p95 TPOT ms | Prefill mean ms | Passes | Failures | Goodput/s | Hit ratio | TTFT misses | TPOT misses |",
       "|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|"]
for r in rows:
    ratio=None if r["hit_ratio"] is None else r["hit_ratio"]*100
    table.append(f'| {r["arm"]} / {r["seed"]} | {fmt(r["start_rate"])} | {fmt(r["completion_rate"])} | {pair(r["ttft"])} | {pair(r["tpot"])} | {fmt(r["prefill_mean_ms"])} | {r["passes"]}/{r["attempts"]} | {r["failures"]} | {fmt(r["goodput"],3)} | {fmt(ratio)}% | {r["ttft_misses"]} | {r["tpot_misses"]} |' if ratio is not None else
                 f'| {r["arm"]} / {r["seed"]} | {fmt(r["start_rate"])} | {fmt(r["completion_rate"])} | {pair(r["ttft"])} | {pair(r["tpot"])} | {fmt(r["prefill_mean_ms"])} | {r["passes"]}/{r["attempts"]} | {r["failures"]} | {fmt(r["goodput"],3)} | N/A | {r["ttft_misses"]} | {r["tpot_misses"]} |')
paired=["| Profile / seed | Change p95 TTFT ms | Change p95 TPOT ms | Change pass percentage points | Change goodput/s |",
        "|---|---:|---:|---:|---:|"]
for seed in (42,43,44):
    by={r["arm"]:r for r in rows if r["seed"]==seed}
    for off,on,name in (("A","B","Shared"),("C","D","Unique")):
        a,b=by[off],by[on]
        paired.append(f'| {name} / {seed} | {b["ttft"][1]-a["ttft"][1]:+.2f} | {b["tpot"][1]-a["tpot"][1]:+.2f} | {b["pass_pct"]-a["pass_pct"]:+.1f} | {b["goodput"]-a["goodput"]:+.3f} |')
lines=["","## Results","",
       "A is shared with cache off, B shared with cache on, C unique with cache off and D unique with cache on. "
       "Each row contains 100 measured requests. Latency percentiles use successful responses with valid timing. "
       "Miss counts can overlap. Cache hit ratios count tokens. A zero query delta makes the ratio unavailable.",""]+table+[
       "","![p95 TTFT and TPOT by cell](07-prefix-latency.svg)","",
       "## Paired changes","",
       "Changes below are cache ON minus cache OFF within the same seed and profile. Negative latency changes indicate improvement. "
       "Each plotted point represents one seed.",""]+paired
lines += ["","## Interpretation",""]
for off,on,label in (("A","B","Shared"),("C","D","Unique")):
    a=[r for r in rows if r["arm"]==off]
    b=[r for r in rows if r["arm"]==on]
    def avg(rs,key,index=None):
        return mean(r[key][index] if index is not None else r[key] for r in rs)
    lines.append(f'- **{label}**: mean of the three p95 TTFT values moved from {avg(a,"ttft",1):.1f} to {avg(b,"ttft",1):.1f} ms. '
                 f'Mean p95 TPOT moved from {avg(a,"tpot",1):.2f} to {avg(b,"tpot",1):.2f} ms. '
                 f'Combined passing requests went from {sum(r["passes"] for r in a)}/300 to {sum(r["passes"] for r in b)}/300. '
                 f'Mean goodput moved from {avg(a,"goodput"):.3f} to {avg(b,"goodput"):.3f} requests/s.')
lines += ["","These averages summarize per-run percentiles and are not pooled percentiles. "
          "Use the paired changes and individual miss counts to assess variation and the remaining target. "
          "The shared ON arm has a deliberately primed prefix. Cold starts and workloads with fewer repeated tokens can behave differently. "
          "These finite windows do not establish sustained capacity or a GPU kernel bottleneck.",
          "","## Day 8 handoff","",
          "Use the unchanged long unique profile at 4 requests/s with cache on as the scheduling baseline. "
          "Inspect the TPOT and TTFT miss counts above before selecting the single scheduling knob. "
          "Keep prompts, arrival manifests, cache policy and targets fixed across the future comparison. No scheduling changes were made here.",
          "","## Public note draft",""]
byarm={arm:[r for r in rows if r["arm"]==arm] for arm in "ABCD"}
def avp(arm,key): return mean(r[key][1] for r in byarm[arm])
lines += [f"On an RTX 5060 at 4 requests/s with 1,024 input and 64 output tokens, warm shared-prefix caching changed mean run p95 TTFT from {avp('A','ttft'):.1f} to {avp('B','ttft'):.1f} ms and p95 TPOT from {avp('A','tpot'):.2f} to {avp('B','tpot'):.2f} ms. The unique-prefix control changed p95 TTFT from {avp('C','ttft'):.1f} to {avp('D','ttft'):.1f} ms. See the chart and replay steps in this report.",
          "","## Replay","",
          "Use the existing project venv and cached model. Port 8000 must be free. The driver refuses to overwrite existing cell directories. "
          "For replay, set DAY07_RUN_DIR to a new directory inside the repository and DAY07_REPORT_DIR to a new output directory. "
          "The original manifests and per-request timings are stored under ignored runs/day07/.",
          "","\u0060\u0060\u0060bash",
          "export DAY07_RUN_DIR=\"$PWD/runs/day07-replay\"",
          "export DAY07_REPORT_DIR=\"$PWD/runs/day07-replay/report\"",
          "source ~/inference_benchmarks/venv/bin/activate",
          "export HF_HOME=\"$HOME/models\"",
          "export PYTHONPATH=\"$(python3 scripts/cached.py)\"",
          "python3 scripts/day07_prefix.py manifests",
          "python3 scripts/day07_prefix.py smoke",
          "python3 scripts/day07_prefix.py run",
          "python3 scripts/day07_report.py",
          "\u0060\u0060\u0060",
          "","The sanitized CSV contains per-cell aggregate measurements. Exact prompts, request timings, server commands and raw metrics remain local."]
if D == (ROOT/"runs/day07").resolve():
    lines.append("""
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
""")
else:
    lines.append("Replay measurements are stored in the selected run directory. Inspect per-request misses and cache counters before interpreting the paired changes.")
report=E/"07-prefix-cache.md"
E.mkdir(parents=True, exist_ok=True)
if not report.exists():
    prediction=(ROOT/"experiments/07-prefix-cache.md").read_text().split("\n## Results",1)[0]
    with report.open("x") as f: f.write(prediction)
original=report.read_text()
if "## Results" in original:
    raise SystemExit("Results already in report; inspect before replacing.")
with report.open("a") as f:
    f.write("\n".join(lines)+"\n")
with (E/"07-prefix-latency.svg").open("x") as f:
    f.write(svg())
fields=["arm","seed","attempts","successes","failures","passes","pass_pct","duration","start_rate",
        "completion_rate","output_tps","ttft_p50","ttft_p95","tpot_p50","tpot_p95","prefill_mean_ms",
        "goodput","prefix_hits","prefix_queries","hit_ratio","ttft_misses","tpot_misses","missing_timing"]
with (E/"07-prefix-summary.csv").open("x",newline="") as f:
    w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore",lineterminator="\n")
    w.writeheader()
    for r in rows:
        rr=dict(r)
        rr.update(ttft_p50=r["ttft"][0],ttft_p95=r["ttft"][1],
                  tpot_p50=r["tpot"][0],tpot_p95=r["tpot"][1])
        w.writerow(rr)
print("Wrote report, chart and sanitized CSV")
