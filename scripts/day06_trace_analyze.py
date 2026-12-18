import os
import gzip,json,collections
from pathlib import Path
D=Path(os.environ.get("DAY06_RUN_DIR", "runs/day06")).resolve()
out=[]
for p in sorted(D.glob("trace*/torch/*.trace.json.gz")):
    with gzip.open(p,"rt") as f: obj=json.load(f)
    events=obj.get("traceEvents",[])
    cats=collections.Counter(e.get("cat","") for e in events)
    kernels=[e for e in events if e.get("cat")=="kernel" and e.get("ph")=="X"]
    top=collections.Counter()
    for e in kernels: top[e.get("name","")]+=e.get("dur",0)
    annotations=collections.defaultdict(list)
    for e in events:
        if e.get("cat")=="user_annotation" and e.get("ph")=="X":
            annotations[e.get("name","")].append(e.get("dur",0)/1000)
    spans=sorted(annotations.items(),key=lambda kv:sum(kv[1]),reverse=True)[:8]
    annotation_summary=[{"name":k[:120],"count":len(v),"mean_ms":sum(v)/len(v),"total_ms":sum(v)} for k,v in spans]
    row={"annotations":annotation_summary, "trace":str(p.relative_to(D)),"events":len(events),"categories":dict(cats.most_common(12)),
         "kernel_count":len(kernels),"kernel_total_ms":sum(e.get("dur",0) for e in kernels)/1000,
         "top_kernels":[[k[:120],v/1000] for k,v in top.most_common(5)]}
    out.append(row)
(D/"trace-summary.json").write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
