#!/usr/bin/env python3
import json
import os
import signal
import socket
import subprocess as sp
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "runs/day05"
D.mkdir(parents=True, exist_ok=True)

URL = "http://127.0.0.1:8000"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REV = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
VLLM = str(Path.home() / "inference_benchmarks/venv/bin/vllm")

ENV = os.environ.copy()
ENV["HF_HOME"] = str(Path.home() / "models")
ENV["HF_HUB_OFFLINE"] = "1"
ENV["PYTHONPATH"] = sp.check_output(
    ["python3", str(ROOT / "scripts/cached.py")], text=True
).strip()

SERVER = [
    VLLM, "serve", MODEL,
    "--revision", REV,
    "--host", "127.0.0.1",
    "--port", "8000",
    "--dtype", "bfloat16",
    "--max-model-len", "2048",
    "--gpu-memory-utilization", "0.80",
]

def get(path):
    with urllib.request.urlopen(URL + path, timeout=5) as r:
        return r.read()

def stop_process(p):
    if p is None or p.poll() is not None:
        return
    os.killpg(p.pid, signal.SIGTERM)
    try:
        p.wait(timeout=20)
    except sp.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()

def warm():
    payload = json.dumps({
        "model": MODEL,
        "prompt": "Explain GPU memory in one sentence.",
        "max_tokens": 32,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True}
    }).encode()
    for _ in range(3):
        req = urllib.request.Request(
            URL + "/v1/completions",
            data=payload,
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=60) as r:
            if b"[DONE]" not in r.read():
                raise RuntimeError("Warm-up stream incomplete")

def metric_values(raw):
    values = {}
    for line in raw.decode().splitlines():
        if line.startswith("#") or " " not in line:
            continue
        name, value = line.rsplit(" ", 1)
        name = name.split("{")[0]
        try:
            values[name] = values.get(name, 0) + float(value)
        except ValueError:
            pass
    return values

def score(data):
    n = data["num_prompts"]
    errors = data.get("errors", [])
    ttft = data.get("ttfts", [])
    latency = data.get("latencies", [])
    lengths = data.get("output_lens", [])
    passes = 0
    for err, t, e, length in zip(errors, ttft, latency, lengths):
        if err or length < 2 or t <= 0 or e < t:
            continue
        tpot_ms = (e - t) * 1000 / (length - 1)
        if t * 1000 <= 300 and tpot_ms <= 15:
            passes += 1
    failures = data["failed"]
    starts = [x for x in data.get("start_times", []) if x > 0]
    start_rate = None
    if len(starts) > 1 and max(starts) > min(starts):
        start_rate = (len(starts) - 1) / (max(starts) - min(starts))
    return {
        "attempts": n,
        "successes": data["completed"],
        "failures": failures,
        "passes": passes,
        "pass_pct": 100 * passes / n,
        "goodput": passes / data["duration"],
        "start_rate": start_rate,
        "completion_rate": data["request_throughput"],
        "output_tps": data["output_throughput"],
        "duration": data["duration"],
        "ttft": [data.get("p50_ttft_ms"), data.get("p95_ttft_ms")],
        "tpot": [data.get("p50_tpot_ms"), data.get("p95_tpot_ms")],
        "e2e": [data.get("p50_e2el_ms"), data.get("p95_e2el_ms")],
        "pass": passes / n >= .95 and failures / n <= .01
    }

def run_cell(phase, profile, rate, seed, count):
    tag = f"{phase}-{profile}-r{rate}-s{seed}"
    base = D / tag
    result = base.with_suffix(base.suffix + ".json")
    scorefile = Path(str(base) + ".score.json")

    if scorefile.exists():
        print("Reusing", tag, flush=True)
        return json.loads(scorefile.read_text())

    if result.exists() or Path(str(base) + ".abort.json").exists():
        raise RuntimeError("Incomplete prior run; inspect " + tag)

    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 8000))

    server = client = None
    stop = threading.Event()
    samples = []
    thread = None

    print("Starting", tag, flush=True)
    with Path(str(base) + ".server.log").open("w") as serverlog:
        try:
            server = sp.Popen(
                SERVER, env=ENV, stdout=serverlog, stderr=sp.STDOUT,
                start_new_session=True
            )
            deadline = time.monotonic() + 240
            while True:
                if server.poll() is not None:
                    raise RuntimeError("Server exited during startup")
                try:
                    get("/health")
                    break
                except Exception:
                    if time.monotonic() > deadline:
                        raise RuntimeError("Server readiness timeout")
                    time.sleep(1)

            models = json.loads(get("/v1/models"))
            if models["data"][0]["id"] != MODEL:
                raise RuntimeError("Unexpected model")

            warm()
            before = get("/metrics")
            Path(str(base) + ".before.prom").write_bytes(before)

            def sample():
                while not stop.is_set():
                    try:
                        m = metric_values(get("/metrics"))
                        gpu = int(sp.check_output([
                            "nvidia-smi", "-i", "0",
                            "--query-gpu=memory.used",
                            "--format=csv,noheader,nounits"
                        ], text=True, timeout=5).strip())
                        samples.append({
                            "time": time.time(),
                            "gpu_mib": gpu,
                            "waiting": m.get("vllm:num_requests_waiting"),
                            "kv": m.get("vllm:kv_cache_usage_perc")
                        })
                    except Exception as e:
                        samples.append({"error": str(e)})
                    stop.wait(1)

            thread = threading.Thread(target=sample)
            thread.start()

            cmd = [
                "python3", str(ROOT / "scripts/bench_serving.py"),
                profile, str(rate), str(count), str(seed), str(result)
            ]
            Path(str(base) + ".launch.json").write_text(json.dumps({
                "server": SERVER, "runner": cmd,
                "phase": phase, "profile": profile,
                "rate": rate, "seed": seed, "count": count
            }, indent=2))

            with Path(str(base) + ".driver.log").open("w") as log:
                client = sp.Popen(
                    cmd, cwd=ROOT, env=ENV,
                    stdout=log, stderr=sp.STDOUT,
                    start_new_session=True
                )
                deadline = time.monotonic() + max(180, count / rate * 4 + 120)
                queue_since = None

                while client.poll() is None:
                    if server.poll() is not None:
                        raise RuntimeError("Server exited during measurement")
                    if time.monotonic() > deadline:
                        raise RuntimeError("Benchmark timeout")
                    waiting = samples[-1].get("waiting") if samples else None
                    if waiting and waiting > 0:
                        if queue_since is None:
                            queue_since = time.monotonic()
                        elif time.monotonic() - queue_since > 15:
                            raise RuntimeError("Sustained waiting queue")
                    else:
                        queue_since = None
                    time.sleep(1)

                if client.returncode:
                    raise RuntimeError("Benchmark exited with error")

            stop.set()
            thread.join()
            after = get("/metrics")
            Path(str(base) + ".after.prom").write_bytes(after)

            a, b = metric_values(before), metric_values(after)
            data = json.loads(result.read_text())
            s = score(data)

            def peak(key):
                vals = [x[key] for x in samples if x.get(key) is not None]
                return max(vals) if vals else None

            s.update({
                "tag": tag, "phase": phase, "profile": profile,
                "rate": rate, "seed": seed,
                "gpu_peak_mib": peak("gpu_mib"),
                "waiting_peak": peak("waiting"),
                "kv_peak": peak("kv"),
                "prefix_hit_delta": b.get("vllm:prefix_cache_hits_total", 0)
                    - a.get("vllm:prefix_cache_hits_total", 0),
                "prefix_query_delta": b.get("vllm:prefix_cache_queries_total", 0)
                    - a.get("vllm:prefix_cache_queries_total", 0),
            })
            scorefile.write_text(json.dumps(s, indent=2))
            print(json.dumps(s), flush=True)
            return s

        except Exception as e:
            Path(str(base) + ".abort.json").write_text(
                json.dumps({"reason": str(e), "passing": False}, indent=2)
            )
            print("ABORT:", tag, str(e), flush=True)
            raise
        finally:
            stop_process(client)
            stop.set()
            if thread:
                thread.join()
            Path(str(base) + ".samples.json").write_text(
                json.dumps(samples, indent=2)
            )
            stop_process(server)

def scout():
    for profile in ("short", "long"):
        last_pass = None
        for rate in (1, 2, 4, 8):
            s = run_cell("scout", profile, rate, 42, 30)
            if not s["pass"]:
                if last_pass is None:
                    run_cell("scout", profile, .5, 42, 30)
                break
            last_pass = rate

def confirm():
    scores = [
        json.loads(p.read_text()) for p in D.glob("scout-*.score.json")
    ]
    for profile in ("short", "long"):
        rows = [s for s in scores if s["profile"] == profile]
        passes = sorted(s["rate"] for s in rows if s["pass"])
        misses = sorted(s["rate"] for s in rows if not s["pass"])

        if not passes:
            print(profile, "has no passing scout. Review lower rates.")
            continue

        low = max(passes)
        higher_misses = [r for r in misses if r > low]
        if higher_misses:
            rates = [low, min(higher_misses)]
        else:
            rates = sorted(set(passes))[-2:]
            print(profile, "no failing rate bracketed in scouts.")

        print("Confirmation rates:", profile, rates, flush=True)
        for i, seed in enumerate((42, 43, 44)):
            order = rates if i % 2 == 0 else list(reversed(rates))
            for rate in order:
                s = run_cell("confirm", profile, rate, seed, 100)
                if s["failures"] >= 3:
                    print("Repeated failures. Stop and review.", flush=True)
                    return

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("scout", "confirm"):
        sys.exit("Usage: day05_sweep.py scout|confirm")
    if sys.argv[1] == "scout":
        scout()
    else:
        confirm()

