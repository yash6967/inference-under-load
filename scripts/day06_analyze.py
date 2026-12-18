#!/usr/bin/env python3
"""Summarize matched windows using counter deltas."""
import os
import json
import math
import re
from pathlib import Path
D = Path(os.environ.get("DAY06_RUN_DIR", Path(__file__).resolve().parents[1] / "runs/day06")).resolve()
HISTS = ["request_queue_time_seconds", "request_prefill_time_seconds",
         "request_decode_time_seconds", "time_to_first_token_seconds"]
def parse(path):
    out = {}
    for line in path.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        try:
            key, value = line.rsplit(" ", 1)
            out[key] = float(value)
        except ValueError:
            continue
    return out

def delta(a, b, name):
    keys = [k for k in b if k == name or k.startswith(name + "{")]
    if not keys or any(k not in a for k in keys):
        return None
    d = sum(b[k] - a[k] for k in keys)
    return d if d >= -1e-8 else None

def histogram(a, b, name):
    base = "vllm:" + name
    total = delta(a, b, base + "_sum")
    count = delta(a, b, base + "_count")
    if total is None or count is None or count <= 0:
        return None
    buckets = {}
    for k in b:
        if not k.startswith(base + "_bucket{") or k not in a:
            continue
        match = re.search('le="([^"]+)"', k)
        if match:
            bound = float(match.group(1))
            diff = b[k] - a[k]
            if diff >= 0:
                buckets[bound] = buckets.get(bound, 0) + diff
    target = count * .95
    lo = prev = 0
    p95 = None
    for hi, cumulative in sorted(buckets.items()):
        if cumulative >= target:
            if math.isfinite(hi) and cumulative > prev:
                p95 = (lo + (hi-lo)*(target-prev)/(cumulative-prev))*1000
            break
        lo, prev = hi, cumulative
    return {"count": count, "sum_seconds": total,
            "mean_ms": total/count*1000, "p95_bucket_estimate_ms": p95}

rows = []
for folder in sorted(D.glob("long-r*-s*")):
    if not (folder / "score.json").exists():
        continue
    a, b = parse(folder / "before.prom"), parse(folder / "after.prom")
    client = json.loads((folder / "client.json").read_text())
    score = json.loads((folder / "score.json").read_text())
    cfg = json.loads((folder / "config.json").read_text())
    samples = [json.loads(l) for l in (folder / "samples.jsonl").read_text().splitlines()]
    def stats(key):
        metric = {"waiting": "vllm:num_requests_waiting", "running": "vllm:num_requests_running", "kv": "vllm:kv_cache_usage_perc"}.get(key)
        values = [s.get("metrics", {}).get(metric) if metric else s.get(key) for s in samples]
        v = [v for v in values if v is not None]
        return {"n": len(v), "mean": sum(v)/len(v), "peak": max(v)} if v else None
    row = {"tag": folder.name, "rate": cfg["rate"], "seed": cfg["seed"],
           "score": score, "client_mean_ttft_ms": client.get("mean_ttft_ms"),
           "input_lens": sorted(set(client.get("input_lens", []))),
           "output_lens": sorted(set(client.get("output_lens", []))),
           "histograms": {h: histogram(a,b,h) for h in HISTS},
           "prefix_hits": delta(a,b,"vllm:prefix_cache_hits_total"),
           "prefix_queries": delta(a,b,"vllm:prefix_cache_queries_total"),
           "preemptions": delta(a,b,"vllm:num_preemptions_total"),
           "waiting": stats("waiting"), "running": stats("running"), "kv": stats("kv"),
           "gpu_util_pct": stats("gpu_util_pct"), "gpu_mib": stats("gpu_mib"),
           "sample_errors": sum("error" in s for s in samples)}
    rows.append(row)
(D / "analysis.json").write_text(json.dumps(rows, indent=2))
for r in rows:
    print(r["tag"], json.dumps({
        "client_p95": r["score"]["ttft"][1],
        "means_ms": {k: round(v["mean_ms"], 3) if v else None for k,v in r["histograms"].items()},
        "counts": {k: v["count"] if v else None for k,v in r["histograms"].items()},
        "gpu": r["gpu_util_pct"], "waiting": r["waiting"],
        "kv": r["kv"], "preemptions": r["preemptions"],
        "prefix": [r["prefix_hits"],r["prefix_queries"]]}), flush=True)
