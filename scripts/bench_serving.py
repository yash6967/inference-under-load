#!/usr/bin/env python3
import os, sys, subprocess, json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
if len(sys.argv)!=6:
    sys.exit("Usage: bench_serving.py short|long rate count seed result.json")
profile,rate,count,seed,result=sys.argv[1:]
length={"short":256,"long":1024}[profile]
if not 0<float(rate)<float("inf") or int(count)<1: sys.exit("Finite positive rate and count required")
dest=Path(result).resolve()
dest.parent.mkdir(parents=True,exist_ok=True)
if dest.exists(): sys.exit("Result exists: "+str(dest))
env=os.environ.copy()
env["PYTHONPATH"]=subprocess.check_output(["python3",str(root/"scripts/cached.py")],text=True).strip()
env["HF_HOME"]=str(Path.home()/"models")
env["HF_HUB_OFFLINE"]="1"
v=str(Path.home()/"inference_benchmarks/venv/bin/vllm")
tok=str(Path.home()/"models/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306")
cmd=[v,"bench","serve","--backend","vllm","--base-url","http://127.0.0.1:8000","--model","Qwen/Qwen2.5-1.5B-Instruct","--tokenizer",tok,"--dataset-name","random","--random-input-len",str(length),"--random-output-len","64","--random-range-ratio","0","--random-prefix-len","0","--temperature","0","--ignore-eos","--request-rate",rate,"--burstiness","1","--num-prompts",count,"--seed",seed,"--percentile-metrics","ttft,tpot,itl,e2el","--metric-percentiles","50,95","--save-result","--save-detailed","--result-dir",str(dest.parent),"--result-filename",dest.name]
print(json.dumps(cmd),flush=True)
dest.with_suffix(".command.json").write_text(json.dumps(cmd,indent=2))
with dest.with_suffix(".log").open("w") as log:
    p=subprocess.Popen(cmd,env=env,cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    for line in p.stdout:
        log.write(line)
        print(line,end="",flush=True)
    sys.exit(p.wait())
