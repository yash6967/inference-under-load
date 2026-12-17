import os, time, subprocess as sp, urllib.request, signal, json, sys, socket
from pathlib import Path
with socket.socket() as port_check:
    port_check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    port_check.bind(('127.0.0.1', 8000))
D=Path(sys.argv[1])
D.mkdir(parents=True, exist_ok=False)
V=str(Path.home()/'inference_benchmarks/venv/bin/vllm')
M='Qwen/Qwen2.5-1.5B-Instruct'
url='http://127.0.0.1:8000'
def get(path):
    with urllib.request.urlopen(url+path, timeout=2) as r: return r.read()
def sample(name):
    f=(D/name).open('wb')
    p=sp.Popen(['nvidia-smi','--query-gpu=timestamp,index,memory.used,memory.total','--format=csv,noheader,nounits','-i','0','-lms','100'],stdout=f)
    return p,f
def stop(p,f):
    p.terminate(); p.wait(); f.close()
def metrics(name):
    (D/name).write_bytes(get('/metrics'))
p=None
try:
    for i in range(5):
        with (D/'stopped.csv').open('ab') as f:
            sp.run(['nvidia-smi','--query-gpu=timestamp,index,memory.used,memory.total','--format=csv,noheader,nounits','-i','0'],stdout=f,check=True)
        time.sleep(.3)
    args=[V,'serve',M,'--revision','989aa7980e4cf806f80c7fef2b1adb7bc71aa306','--host','127.0.0.1','--port','8000','--dtype','bfloat16','--max-model-len','2048','--gpu-memory-utilization','0.80']
    (D/'launch.json').write_text(json.dumps(args))
    log=(D/'server.log').open('wb')
    t=time.monotonic()
    p=sp.Popen(args,stdout=log,stderr=sp.STDOUT,start_new_session=True)
    while True:
        if p.poll() is not None: raise RuntimeError('server exited '+str(p.returncode))
        try:
            get('/health'); break
        except Exception:
            if time.monotonic()-t>240: raise
            time.sleep(.2)
    elapsed=time.monotonic()-t
    (D/'startup.json').write_text(json.dumps({'health_seconds':elapsed,'poll_sleep_seconds':.2}))
    (D/'models.json').write_bytes(get('/v1/models'))
    sp.run(['nvidia-smi','--query-gpu=timestamp,index,memory.used,memory.total','--format=csv,noheader,nounits','-i','0'],stdout=(D/'idle.csv').open('wb'))
    metrics('before.prom')
    for name,n,length in [('warm',3,256),('short',12,256),('long',12,1024)]:
        cmd=[V,'bench','serve','--backend','vllm','--base-url',url,'--model',M,'--dataset-name','random','--num-prompts',str(n),'--random-input-len',str(length),'--random-output-len','64','--random-range-ratio','0','--max-concurrency','1','--seed','0','--temperature','0','--percentile-metrics','ttft,tpot,itl,e2el','--metric-percentiles','50','--save-result','--save-detailed','--result-dir',str(D),'--result-filename',name+'.json']
        (D/(name+'-command.json')).write_text(json.dumps(cmd))
        s,f=sample(name+'-gpu.csv')
        try:
            with (D/(name+'.log')).open('wb') as out:
                sp.run(cmd,stdout=out,stderr=sp.STDOUT,check=True)
        finally: stop(s,f)
        metrics(name+'.prom')
finally:
    if p and p.poll() is None:
        os.killpg(p.pid,signal.SIGTERM)
        try: p.wait(timeout=20)
        except sp.TimeoutExpired:
            os.killpg(p.pid,signal.SIGKILL); p.wait()
