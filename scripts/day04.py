#!/usr/bin/env python3
import json, time, subprocess as sp, urllib.request, threading, sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
d=root/"runs/day04"
d.mkdir(parents=True,exist_ok=True)
url="http://127.0.0.1:8000"
def get(path):
    with urllib.request.urlopen(url+path,timeout=5) as r: return r.read()
def warm():
    data=json.dumps({"model":"Qwen/Qwen2.5-1.5B-Instruct","prompt":"Explain GPU memory in one sentence.","max_tokens":32,"temperature":0,"stream":True,"stream_options":{"include_usage":True}}).encode()
    with urllib.request.urlopen(urllib.request.Request(url+"/v1/completions",data=data,headers={"Content-Type":"application/json"}),timeout=60) as r:
        body=r.read()
    if b"[DONE]" not in body: raise RuntimeError("Warmup incomplete")
for i in range(3): warm()
(d/"idle.prom").write_bytes(get("/metrics"))
(d/"models.json").write_bytes(get("/v1/models"))
def run(name,profile,rate,count):
    stop=threading.Event()
    def sample():
        with (d/(name+"-samples.jsonl")).open("w") as f:
            while not stop.is_set():
                item={"time":time.time()}
                try:
                    item["metrics"]=[x for x in get("/metrics").decode().splitlines() if not x.startswith("#") and any(k in x for k in ("num_requests_running","num_requests_waiting","kv_cache_usage","gpu_cache_usage","prefix_cache"))]
                    item["gpu_mib"]=int(sp.check_output(["nvidia-smi","-i","0","--query-gpu=memory.used","--format=csv,noheader,nounits"],text=True).strip())
                except Exception as e: item["error"]=str(e)
                f.write(json.dumps(item)+"\n"); f.flush()
                stop.wait(.5)
    t=threading.Thread(target=sample); t.start()
    try:
        with (d/(name+"-driver.log")).open("w") as f:
            sp.run([sys.executable,str(root/"scripts/bench_serving.py"),profile,str(rate),str(count),"42",str(d/(name+".json"))],stdout=f,stderr=sp.STDOUT,check=True,cwd=root)
    finally:
        stop.set(); t.join()
        (d/(name+"-after.prom")).write_bytes(get("/metrics"))
    obj=json.loads((d/(name+".json")).read_text())
    print(name, {k:v for k,v in obj.items() if not isinstance(v,(list,dict))},flush=True)
    return obj
if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="pilot":
        a=run("short-0.5","short",.5,30)
        b=run("long-0.5","long",.5,30)
        if all(x.get("failed",1)==0 and x.get("completed",0)==30 and x.get("p95_ttft_ms",99999)<1000 for x in (a,b)):
            run("short-1","short",1,30)
            run("long-1","long",1,30)
        else: print("Higher rate skipped: failures or high TTFT.")
    else: run("smoke","short",.5,3)
