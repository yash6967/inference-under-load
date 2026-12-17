import json
from pathlib import Path
d=Path(__file__).resolve().parents[1]/"runs/day04"
for name in ["short-0.5","long-0.5","short-1","long-1"]:
    x=json.loads((d/(name+".json")).read_text())
    samples=[json.loads(l) for l in (d/(name+"-samples.jsonl")).read_text().splitlines()]
    starts=[v for v in x["start_times"] if v>0]
    rate=(len(starts)-1)/(max(starts)-min(starts)) if len(starts)>1 else None
    good=sum(not err and t*1000<=300 and n>1 and (e-t)*1000/(n-1)<=15 for err,t,e,n in zip(x["errors"],x["ttfts"],x["latencies"],x["output_lens"]))
    def peak(key):
        vals=[float(line.rsplit(" ",1)[1]) for s in samples for line in s.get("metrics",[]) if line.startswith("vllm:"+key+"{")]
        return max(vals) if vals else None
    print(name, json.dumps({"duration":x["duration"],"submission_rate_interval":rate,"good":good,"goodput":good/x["duration"],"gpu_peak_mib":max(s.get("gpu_mib",0) for s in samples),"queue_peak":peak("num_requests_waiting"),"kv_peak":peak("kv_cache_usage_perc"),"input_range":[min(x["input_lens"]),max(x["input_lens"])],"output_range":[min(x["output_lens"]),max(x["output_lens"])]}))
