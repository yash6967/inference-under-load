#!/usr/bin/env python3
"""Matched Day 6 windows on an owned localhost server."""
import json
import os
import socket
import subprocess as sp
import sys
import threading
import time
import urllib.request
from pathlib import Path
from day05_sweep import SERVER, ENV, get, warm, stop_process, metric_values, MODEL

ROOT = Path(__file__).resolve().parents[1]
D = Path(os.environ.get("DAY06_RUN_DIR", ROOT / "runs/day06")).resolve()
D.mkdir(parents=True, exist_ok=True)
GAUGES = ("vllm:num_requests_running", "vllm:num_requests_waiting",
          "vllm:kv_cache_usage_perc", "vllm:num_preemptions_total",
          "vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total")

def run(tag, rate, count, seed):
    folder = D / tag
    folder.mkdir(exist_ok=False)
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 8000))
    server = client = thread = None
    stop = threading.Event()
    cfg = {"server": SERVER, "profile": "long", "rate": rate,
           "count": count, "seed": seed, "warmups": 3}
    cmd = [sys.executable, str(ROOT / "scripts/bench_serving.py"),
           "long", str(rate), str(count), str(seed), str(folder / "client.json")]
    cfg["runner"] = cmd
    (folder / "config.json").write_text(json.dumps(cfg, indent=2))
    print("Starting", tag, flush=True)
    with (folder / "server.log").open("w") as log:
        try:
            server = sp.Popen(SERVER, env=ENV, stdout=log, stderr=sp.STDOUT,
                              start_new_session=True)
            deadline = time.monotonic() + 240
            while True:
                if server.poll() is not None:
                    raise RuntimeError("Server exited")
                try:
                    get("/health")
                    break
                except Exception:
                    if time.monotonic() > deadline:
                        raise RuntimeError("Readiness timeout")
                    time.sleep(1)
            models = json.loads(get("/v1/models"))
            if models["data"][0]["id"] != MODEL:
                raise RuntimeError("Unexpected model")
            warm()
            def sample():
                with (folder / "samples.jsonl").open("w") as f:
                    while not stop.is_set():
                        item = {"wall_time": time.time()}
                        try:
                            raw = get("/metrics")
                            values = metric_values(raw)
                            item["metrics"] = {k: values.get(k) for k in GAUGES}
                            gpu = sp.check_output([
                                "nvidia-smi", "-i", "0",
                                "--query-gpu=utilization.gpu,memory.used",
                                "--format=csv,noheader,nounits"
                            ], text=True, timeout=5).strip().split(",")
                            item["gpu_util_pct"] = float(gpu[0])
                            item["gpu_mib"] = float(gpu[1])
                        except Exception as e:
                            item["error"] = str(e)
                        f.write(json.dumps(item) + "\n")
                        f.flush()
                        stop.wait(1)
            thread = threading.Thread(target=sample)
            thread.start()
            before = get("/metrics")
            (folder / "before.prom").write_bytes(before)
            (folder / "window.json").write_text(json.dumps({"start_wall": time.time()}))
            with (folder / "client.log").open("w") as clog:
                client = sp.Popen(cmd, cwd=ROOT, env=ENV, stdout=clog,
                                  stderr=sp.STDOUT, start_new_session=True)
                deadline = time.monotonic() + max(180, count / rate * 4 + 120)
                queue_since = None
                while client.poll() is None:
                    if server.poll() is not None:
                        raise RuntimeError("Server exited during run")
                    if time.monotonic() > deadline:
                        raise RuntimeError("Client timeout")
                    try:
                        vals = metric_values(get("/metrics"))
                        waiting = vals.get("vllm:num_requests_waiting")
                    except Exception:
                        waiting = None
                    if waiting and waiting > 0:
                        queue_since = queue_since or time.monotonic()
                        if time.monotonic() - queue_since > 15:
                            raise RuntimeError("Sustained waiting queue")
                    else:
                        queue_since = None
                    time.sleep(1)
                if client.returncode:
                    raise RuntimeError("Benchmark failed")
            deadline = time.monotonic() + 30
            while True:
                after = get("/metrics")
                values = metric_values(after)
                if values.get("vllm:num_requests_running", 0) == 0 and values.get("vllm:num_requests_waiting", 0) == 0:
                    break
                if time.monotonic() > deadline:
                    raise RuntimeError("Drain timeout")
                time.sleep(1)
            (folder / "after.prom").write_bytes(after)
            (folder / "end.json").write_text(json.dumps({"end_wall": time.time()}))
            result = json.loads((folder / "client.json").read_text())
            from day05_sweep import score
            summary = score(result)
            (folder / "score.json").write_text(json.dumps(summary, indent=2))
            print(tag, json.dumps(summary), flush=True)
        except BaseException as e:
            (folder / "abort.json").write_text(json.dumps({"reason": str(e)}, indent=2))
            raise
        finally:
            stop_process(client)
            stop.set()
            if thread:
                thread.join()
            stop_process(server)

if __name__ == "__main__":
    if sys.argv[1] == "smoke":
        run("smoke", 1, 3, 42)
    elif sys.argv[1] == "pair":
        for seed, rates in ((42, (1, 4)), (43, (4, 1))):
            for rate in rates:
                run(f"long-r{rate}-s{seed}", rate, 100, seed)
    else:
        raise SystemExit("Usage: day06_measure.py smoke|pair")
