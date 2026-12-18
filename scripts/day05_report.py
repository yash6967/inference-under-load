import json
from pathlib import Path
from html import escape
from collections import defaultdict

root = Path(__file__).resolve().parents[1]
data = root / "runs/day05"
out = root / "experiments"
rows = [json.loads(p.read_text()) for p in sorted(data.glob("*.score.json"))]
if not rows:
    raise SystemExit("No scores found")
rows.sort(key=lambda r: (r["profile"], r["rate"], r["phase"], r["seed"]))
names = ["05-saturation-sweep.md", "05-ttft.svg", "05-goodput.svg"]
if any((out / n).exists() for n in names):
    raise SystemExit("Report or chart already exists. Inspect it before replacing.")
def chart(field, title, unit, threshold=None):
    points = []
    for r in rows:
        y = r[field][1] if field == "ttft" else r[field]
        if y is not None:
            points.append((r, y))
    if not points:
        return ""
    xmax = max(r["rate"] for r, y in points) * 1.08
    ymax = max([y for r, y in points] + [threshold or 0]) * 1.15 or 1
    def x(v): return 85 + 650 * v / xmax
    def y(v): return 370 - 300 * v / ymax
    s = ['<svg xmlns="http://www.w3.org/2000/svg" width="800" height="460" viewBox="0 0 800 460">',
         '<rect width="800" height="460" fill="white"/>',
         '<g font-family="sans-serif" font-size="13" fill="#222">',
         '<text x="85" y="32" font-size="22">' + escape(title) + '</text>']
    for i in range(6):
        v = ymax * i / 5
        s += [f'<path d="M85 {y(v)} H735" stroke="#ddd"/>',
              f'<text x="77" y="{y(v)+4}" text-anchor="end">{v:.1f}</text>']
    for v in sorted(set(r["rate"] for r, _ in points)):
        s.append(f'<text x="{x(v)}" y="390" text-anchor="middle">{v:g}</text>')
    s += ['<path d="M85 70 V370 H735" stroke="#222" fill="none"/>',
          '<text x="410" y="415" text-anchor="middle">Offered requests/s</text>',
          f'<text transform="translate(20 220) rotate(-90)" text-anchor="middle">{escape(unit)}</text>']
    if threshold:
        s.append(f'<path d="M85 {y(threshold)} H735" stroke="#b22" stroke-dasharray="6 4"/>')
        s.append(f'<text x="735" y="{y(threshold)-6}" text-anchor="end" fill="#b22">300 ms target</text>')
    for r, v in points:
        color = "#1769aa" if r["profile"] == "short" else "#c65e16"
        fill = color if r["phase"] == "confirm" else "white"
        s.append(f'<circle cx="{x(r["rate"])}" cy="{y(v)}" r="5" fill="{fill}" stroke="{color}" stroke-width="2"><title>{escape(r["tag"])}: {v:.2f}</title></circle>')
    s += ['<text x="85" y="444" fill="#1769aa">Blue: short</text>',
          '<text x="215" y="444" fill="#c65e16">Orange: long</text>',
          '<text x="365" y="444">Hollow: scout / filled: confirmation</text>', '</g></svg>']
    return "".join(s)
def fmt(v, digits=2):
    return "NA" if v is None else f"{v:.{digits}f}"
def pair(v):
    return " / ".join(fmt(x) for x in v)
lines = [
"# 05 - Saturation sweep", "",
"## Result", "",
"The boundaries below apply to the tested synthetic workloads on the RTX 5060. "
"Each confirmed rate has three runs of 100 attempts with seeds 42, 43 and 44. "
"The exact boundary between tested rates remains unknown.", ""
]
for profile in ("short", "long"):
    groups = defaultdict(list)
    for r in rows:
        if r["profile"] == profile and r["phase"] == "confirm":
            groups[r["rate"]].append(r)
    def complete(rr):
        return len(rr) == 3 and {r["seed"] for r in rr} == {42, 43, 44}
    passing = [k for k, rr in groups.items() if complete(rr) and all(r["pass"] for r in rr)]
    failing = [k for k, rr in groups.items() if complete(rr) and all(not r["pass"] for r in rr)]
    high = max(passing) if passing else None
    above = [k for k in failing if high is not None and k > high]
    lines.append(f'- **{profile.title()}**: highest confirmed pass {high if high is not None else "none"} req/s; first confirmed fail above it {min(above) if above else "none"} req/s.')
    for k, rr in sorted(groups.items()):
        ordered = sorted(rr, key=lambda r: r["seed"])
        lines.append(f'  - {k:g} req/s: pass counts ' + ", ".join(f'{r["passes"]}/{r["attempts"]}' for r in ordered) + " in seed order.")
    for k, rr in sorted(groups.items()):
        if not complete(rr) or len({r["pass"] for r in rr}) > 1:
            lines.append(f"  - {k:g} req/s has mixed or incomplete confirmation.")
lines += [
"", "## Setup and cache protocol", "",
"vLLM 0.32.0, Qwen/Qwen2.5-1.5B-Instruct, revision "
"989aa7980e4cf806f80c7fef2b1adb7bc71aa306, BF16, context 2048, "
"GPU memory utilization 0.80, prefix caching enabled. "
"Short and long synthetic prompts contain 256 and 1024 input tokens respectively. "
"Outputs are forced to 64 tokens, temperature 0, finite Poisson arrivals, "
"and no client concurrency cap.", "",
"The driver starts a fresh server for each cell and sends three excluded warm-up streams. "
"Live prefix cache state is reset through restart. Disk caches remain in place. "
"Warm-up prompts differ from the synthetic measured prompts. "
"Prefix hit and query deltas are recorded after warm-up and after the run.", "",
"## Results", "",
"Latency values are p50 / p95 in milliseconds. Starts/s measures client attempts using "
"(number of starts - 1)/(last start - first start). It does not measure server receipt. "
"Goodput and completion rates use CLI duration. KV is a fraction of cache capacity.", "",
"| Run | Offered/s | Starts/s | Completed/s | Output tok/s | Passing/attempts | Failures | TTFT | TPOT | E2E | Goodput/s | VRAM MiB | Queue peak | KV peak | Prefix hits/queries |",
"|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---|"
]
for r in rows:
    lines.append("| " + " | ".join([
        r["tag"], fmt(r["rate"], 1), fmt(r["start_rate"], 3),
        fmt(r["completion_rate"], 3), fmt(r["output_tps"]),
        f'{r["passes"]}/{r["attempts"]}', str(r["failures"]),
        pair(r["ttft"]), pair(r["tpot"]), pair(r["e2e"]),
        fmt(r["goodput"], 3), fmt(r["gpu_peak_mib"], 0),
        fmt(r["waiting_peak"], 0), fmt(r["kv_peak"], 4),
        f'{r["prefix_hit_delta"]:g}/{r["prefix_query_delta"]:g}'
    ]) + " |")
lines += [
"", "## Charts", "",
"![p95 TTFT](05-ttft.svg)", "",
"![SLO goodput](05-goodput.svg)", "",
"## Scoring", "",
"A request passes if it succeeds with TTFT <= 300 ms and TPOT <= 15 ms. "
"TPOT is (E2E - TTFT)/(output tokens - 1). Missing timing and fewer than two output tokens "
"are misses. A run passes if at least 95% of attempts pass and at most 1% fail or time out. "
"Goodput counts passing requests divided by CLI duration.", "",
"## Interpretation and limits", "",
"Successful HTTP responses can still miss the latency targets. "
"Compare TPOT and TTFT in the confirmation rows to identify the limiting target. "
"Prefix cache hits were zero where the recorded deltas show zero. "
"Sampled queue and GPU values can miss brief peaks. "
"These are short, finite runs. In particular, short at 32 req/s has a short measurement "
"window, so sustained behavior requires a longer test. "
"Zero failures in 300 attempts per confirmed rate gives an approximate one-sided "
"95% upper bound near 1% only under independent trials. Correlated failures weaken that inference. "
"Results do not establish production reliability or a universal GPU capacity.", "",
"## Replay", "",
"From the repository root, with port 8000 free and the documented environment available:", "",
"```bash", "python3 scripts/day05_sweep.py scout",
"python3 scripts/day05_sweep.py confirm", "```", "",
"Existing score files are reused. For additional scout cells the driver exposes run_cell. "
"The short 16 and 32 req/s scouts were run explicitly:", "",
"```bash",
"python3 -c 'from scripts.day05_sweep import run_cell; run_cell(\"scout\", \"short\", 16, 42, 30)'",
"python3 -c 'from scripts.day05_sweep import run_cell; run_cell(\"scout\", \"short\", 32, 42, 30)'",
"```", "",
"Raw commands, logs, samples and scores are under ignored runs/day05/. "
"The report generator reads those scores. Use a fresh output location or review existing "
"report files before regenerating.", "",
"## Day 6 handoff", "",
"Profile long at 1 and 4 req/s and short at 4 and 32 req/s. "
"Hypothesis: concurrent decoding slows each request's token generation near the limit. "
"Compare GPU activity, decode iteration time, scheduling delay and prefill time in traces. "
"Queue depth alone cannot establish a GPU bottleneck.", "",
"## Public update draft", "",
"On my RTX 5060, the short workload passed at 16 requests/s and missed its latency targets "
"at 32 requests/s. The long workload passed at 2 requests/s and missed at 4 requests/s. "
"The workload, charts and replay instructions describe the tested conditions."
]
aborts = sorted(data.glob("*.abort.json"))
if aborts:
    lines += ["", "## Aborted runs", ""]
    for p in aborts:
        lines.append(f'- {p.name}: {json.loads(p.read_text()).get("reason", "unknown")}')
out.mkdir(exist_ok=True)
for name, content in zip(names, ["\n".join(lines) + "\n", chart("ttft", "p95 TTFT vs offered rate", "TTFT (ms)", 300), chart("goodput", "SLO goodput vs offered rate", "Goodput (requests/s)")]):
    with (out / name).open("x") as f:
        f.write(content)
print("Generated", ", ".join(names), "from", len(rows), "scores")
