#!/usr/bin/env python3
"""Matched token-ID prefix cache experiment. Run with the project venv."""
import argparse
import asyncio
import json
import math
import os
import random
import re
import signal
import subprocess as sp
import sys
import time
from pathlib import Path

import aiohttp
from day05_sweep import SERVER, ENV, MODEL, REV, get, warm, stop_process

ROOT = Path(__file__).resolve().parents[1]
D = Path(os.environ.get("DAY07_RUN_DIR", ROOT / "runs/day07")).resolve()
URL = "http://127.0.0.1:8000"

def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2)

def manifests():
    from transformers import AutoTokenizer
    tokpath = Path.home() / ("models/hub/models--Qwen--Qwen2.5-1.5B-Instruct/"
                              "snapshots/" + REV)
    tok = AutoTokenizer.from_pretrained(str(tokpath), local_files_only=True)
    special = set(tok.all_special_ids)
    pool = sorted(i for i in set(tok.get_vocab().values())
                  if 1000 <= i < 50000 and i not in special)
    folder = D / "manifests"
    folder.mkdir(parents=True, exist_ok=True)
    for seed in (42, 43, 44):
        dest = folder / (str(seed) + ".json")
        if dest.exists():
            raise RuntimeError("Manifest exists: " + str(dest))
        rng = random.Random(seed)
        heads = rng.sample(pool, 102)
        shared = [heads[0]] + rng.choices(pool, k=767)
        requests = []
        arrival = 0.0
        for i in range(100):
            if i:
                arrival += rng.expovariate(4)
            suffix = rng.choices(pool, k=256)
            unique = [heads[i+1]] + rng.choices(pool, k=767)
            requests.append({"id": i, "offset": arrival,
                             "shared": shared + suffix, "unique": unique + suffix})
        prime_suffix = rng.choices(pool, k=256)
        unrelated = [heads[101]] + rng.choices(pool, k=1023)
        for r in requests:
            assert len(r["shared"]) == len(r["unique"]) == 1024
            assert r["shared"][768:] == r["unique"][768:]
        save(dest, {"seed": seed, "rate": 4, "revision": REV,
                    "shared_prime": shared + prime_suffix,
                    "unique_prime": unrelated, "requests": requests})

def parse_metrics(raw):
    out = {}
    for line in raw.decode().splitlines():
        if not line or line.startswith("#"):
            continue
        try:
            k, v = line.rsplit(" ", 1)
            out[k] = float(v)
        except ValueError:
            pass
    return out

def delta(a, b, name):
    keys = [k for k in b if k == name or k.startswith(name + "{")]
    if not keys or any(k not in a or b[k] < a[k] for k in keys):
        return None
    return sum(b[k] - a[k] for k in keys)

def percentile(values, q):
    if not values:
        return None
    v = sorted(values)
    x = (len(v)-1)*q
    lo = int(x)
    return v[lo] + (v[min(lo+1,len(v)-1)]-v[lo])*(x-lo)

def summarize(rows, duration):
    good = [r for r in rows if not r.get("error")]
    def valid(r):
        return (r.get("ttft_ms") is not None and r.get("tpot_ms") is not None
                and r.get("output_tokens", 0) >= 2)
    passes = [r for r in good if valid(r) and r["ttft_ms"] <= 300 and r["tpot_ms"] <= 15]
    def percent(key):
        v = [r[key] for r in good if r.get(key) is not None]
        return [percentile(v,.5), percentile(v,.95)]
    starts = sorted(r["start_mono"] for r in rows if r.get("start_mono") is not None)
    return {"attempts": len(rows), "successes": len(good), "failures": len(rows)-len(good),
            "passes": len(passes), "pass_pct": len(passes)*100/len(rows),
            "duration": duration, "goodput": len(passes)/duration,
            "completion_rate": len(good)/duration,
            "output_tps": sum(r.get("output_tokens",0) for r in good)/duration,
            "start_rate": (len(starts)-1)/(starts[-1]-starts[0]) if len(starts)>1 else None,
            "ttft": percent("ttft_ms"), "tpot": percent("tpot_ms"), "e2e": percent("e2e_ms"),
            "ttft_misses": sum(valid(r) and r["ttft_ms"]>300 for r in good),
            "tpot_misses": sum(valid(r) and r["tpot_ms"]>15 for r in good),
            "missing_timing": sum(not valid(r) for r in good),
            "run_pass": len(passes)/len(rows)>=.95 and (len(rows)-len(good))/len(rows)<=.01}

async def request(session, ids, index, offset, origin):
    await asyncio.sleep(max(0, origin+offset-time.perf_counter()))
    start = time.perf_counter()
    row = {"id": index, "planned_offset": offset, "start_mono": start,
           "start_wall": time.time(), "ttft_ms": None, "tpot_ms": None}
    first = None
    usage = None
    done = False
    try:
        payload = {"model": MODEL, "prompt": ids, "max_tokens": 64,
                   "temperature": 0, "ignore_eos": True, "stream": True,
                   "stream_options": {"include_usage": True}, "add_special_tokens": False}
        async with session.post(URL+"/v1/completions", json=payload) as resp:
            if resp.status != 200:
                raise RuntimeError("HTTP " + str(resp.status) + ": " + (await resp.text())[:300])
            async for line in resp.content:
                line = line.decode().strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    done = True
                    break
                event = json.loads(data)
                if event.get("error"):
                    raise RuntimeError(str(event["error"])[:300])
                if event.get("usage"):
                    usage = event["usage"]
                if first is None and any(c.get("text") for c in event.get("choices", [])):
                    first = time.perf_counter()
        end = time.perf_counter()
        if not done or not usage:
            raise RuntimeError("Incomplete stream or missing usage")
        row["input_tokens"] = usage.get("prompt_tokens", 0)
        row["output_tokens"] = usage.get("completion_tokens", 0)
        if row["input_tokens"] != 1024 or row["output_tokens"] != 64:
            raise RuntimeError("Unexpected token counts")
        row["e2e_ms"] = (end-start)*1000
        if first is not None:
            row["ttft_ms"] = (first-start)*1000
            row["tpot_ms"] = (end-first)*1000/(row["output_tokens"]-1)
    except Exception as e:
        row["error"] = type(e).__name__ + ": " + str(e)
    return row

async def window(folder, manifest, profile, count, server):
    timeout = aiohttp.ClientTimeout(total=120)
    connector = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        async with session.get(URL+"/metrics") as resp:
            resp.raise_for_status()
            before = await resp.read()
        (folder/"before.prom").write_bytes(before)
        stop = asyncio.Event()
        rows = []
        samples = []
        async def sample():
            since = None
            while not stop.is_set():
                if server.poll() is not None:
                    raise RuntimeError("Server exited")
                try:
                    async with session.get(URL+"/metrics") as resp:
                        resp.raise_for_status()
                        m = parse_metrics(await resp.read())
                    vals = {}
                    for k, v in m.items():
                        name = k.split("{")[0]
                        if name in ("vllm:num_requests_waiting", "vllm:num_requests_running",
                                    "vllm:kv_cache_usage_perc"):
                            vals[name] = vals.get(name,0)+v
                    samples.append({"wall": time.time(), **vals})
                    if vals.get("vllm:num_requests_waiting",0)>0:
                        since = since or time.monotonic()
                        if time.monotonic()-since > 15:
                            raise RuntimeError("Sustained waiting queue")
                    else:
                        since = None
                except RuntimeError:
                    raise
                except Exception as e:
                    samples.append({"wall": time.time(), "error": str(e)})
                try:
                    await asyncio.wait_for(stop.wait(), timeout=1)
                except asyncio.TimeoutError:
                    pass
        origin = time.perf_counter()
        async def one(r):
            result = await request(session, r[profile], r["id"], r["offset"], origin)
            rows.append(result)
            if sum(bool(x.get("error")) for x in rows) >= 3:
                raise RuntimeError("Repeated request errors")
        tasks = [asyncio.create_task(one(r)) for r in manifest["requests"][:count]]
        monitor = asyncio.create_task(sample())
        group = asyncio.gather(*tasks)
        try:
            done, _ = await asyncio.wait([group, monitor], return_when=asyncio.FIRST_COMPLETED)
            if monitor in done:
                await monitor
                raise RuntimeError("Sampler stopped unexpectedly")
            await group
            duration = time.perf_counter()-origin
            deadline = time.monotonic()+30
            while True:
                async with session.get(URL+"/metrics") as resp:
                    resp.raise_for_status()
                    after = await resp.read()
                m = parse_metrics(after)
                active = [v for k,v in m.items() if k.startswith(("vllm:num_requests_running{","vllm:num_requests_waiting{"))]
                if active and not any(active):
                    break
                if time.monotonic()>deadline:
                    raise RuntimeError("Drain timeout or missing gauges")
                await asyncio.sleep(1)
            (folder/"after.prom").write_bytes(after)
            return rows, duration, before, after
        finally:
            stop.set()
            for t in tasks:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if not monitor.done():
                await monitor
            else:
                monitor.exception()
            (folder/"requests.json").write_text(json.dumps(sorted(rows,key=lambda r:r["id"]),indent=2))
            (folder/"samples.json").write_text(json.dumps(samples,indent=2))

def cell(seed, arm, smoke=False):
    profile = "shared" if arm in "AB" else "unique"
    enabled = arm in "BD"
    manifest_path = D/"manifests"/(str(seed)+".json")
    manifest = json.loads(manifest_path.read_text())
    folder = D / (("smoke-" if smoke else "run-") + arm + "-s" + str(seed))
    folder.mkdir(parents=True, exist_ok=False)
    import socket
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        sock.bind(("127.0.0.1",8000))
    server_cmd = SERVER + ["--tokenizer-revision", REV,
                           "--enable-prefix-caching" if enabled else "--no-enable-prefix-caching"]
    cfg = {"seed": seed, "arm": arm, "profile": profile, "cache": enabled,
           "server": server_cmd, "manifest": str(manifest_path.relative_to(ROOT)),
           "count": 4 if smoke else 100, "rate": 4}
    save(folder/"config.json",cfg)
    server = None
    print("Starting", folder.name, flush=True)
    with (folder/"server.log").open("w") as log:
        try:
            server = sp.Popen(server_cmd, env=ENV, stdout=log, stderr=sp.STDOUT, start_new_session=True)
            deadline = time.monotonic()+240
            while True:
                if server.poll() is not None:
                    raise RuntimeError("Server exited")
                try:
                    get("/health")
                    break
                except Exception:
                    if time.monotonic()>deadline:
                        raise RuntimeError("Startup timeout")
                    time.sleep(1)
            models=json.loads(get("/v1/models"))
            if models["data"][0]["id"] != MODEL:
                raise RuntimeError("Unexpected model")
            warm()
            info = get("/metrics").decode()
            config_lines = [l for l in info.splitlines() if l.startswith("vllm:cache_config_info{")]
            if not config_lines:
                raise RuntimeError("Missing cache config info")
            match = re.search('effective_attention_block_size="([0-9]+)"',config_lines[0])
            if not match or 768 % int(match.group(1)):
                raise RuntimeError("Prefix does not align with effective cache block")
            block=int(match.group(1))
            if len({tuple(r["unique"][:block]) for r in manifest["requests"]}) != 100:
                raise RuntimeError("Unique first blocks overlap")
            prime = manifest["shared_prime" if profile=="shared" else "unique_prime"]
            payload=json.dumps({"model":MODEL,"prompt":prime,"max_tokens":64,
                "temperature":0,"ignore_eos":True,"add_special_tokens":False}).encode()
            import urllib.request
            req=urllib.request.Request(URL+"/v1/completions",data=payload,headers={"Content-Type":"application/json"})
            with urllib.request.urlopen(req,timeout=120) as resp:
                usage=json.load(resp)["usage"]
            if usage["prompt_tokens"] != 1024:
                raise RuntimeError("Prime token length mismatch")
            rows, duration, before, after=asyncio.run(window(folder,manifest,profile,cfg["count"],server))
            s=summarize(rows,duration)
            a,b=parse_metrics(before),parse_metrics(after)
            hits=delta(a,b,"vllm:prefix_cache_hits_total")
            queries=delta(a,b,"vllm:prefix_cache_queries_total")
            pre_sum=delta(a,b,"vllm:request_prefill_time_seconds_sum")
            pre_count=delta(a,b,"vllm:request_prefill_time_seconds_count")
            s.update({"arm":arm,"seed":seed,"smoke":smoke,"block":block,
                      "prefix_hits":hits,"prefix_queries":queries,
                      "hit_ratio":hits/queries if hits is not None and queries and queries>0 else None,
                      "prefill_mean_ms":1000*pre_sum/pre_count if pre_sum is not None and pre_count else None})
            save(folder/"score.json",s)
            print(folder.name,json.dumps(s),flush=True)
            if s["failures"] or s["successes"] != cfg["count"]:
                raise RuntimeError("Request failure; review cell")
            if enabled and profile=="shared" and (hits is None or hits < cfg["count"]*700):
                raise RuntimeError("Shared cache reuse not verified")
            if enabled and profile=="unique" and hits is not None and hits > cfg["count"]*block:
                raise RuntimeError("Unexpected unique prefix hits")
        except BaseException as e:
            (folder/"abort.json").write_text(json.dumps({"reason":str(e)},indent=2))
            raise
        finally:
            stop_process(server)

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["manifests","smoke","run"])
    args=parser.parse_args()
    if args.mode=="manifests":
        manifests()
    elif args.mode=="smoke":
        for arm in "ABCD":
            cell(42,arm,True)
    else:
        for seed,order in ((42,"ABCD"),(43,"DCBA"),(44,"ABCD")):
            for arm in order:
                cell(seed,arm)
