# 01 · Single-request baseline

The December 17 runs use Qwen/Qwen2.5-1.5B-Instruct. See [observations](../results/observations.csv) for measured results.

```bash
export HF_HOME="$HOME/models"
python3 bench_vllm_qwen.py
```

> Explain the mechanics of paged attention in high performance systems.

The [script](../scripts/bench_vllm_qwen.py) creates the engine before timing. It uses one GPU, a 2,048-token context, memory utilization 0.80, temperature zero and a 64-token cap.

```python
start_time = time.perf_counter()
outputs = llm.generate([prompt], sampling_params)
torch.cuda.synchronize()
total_time = time.perf_counter() - start_time
generated_tokens = len(outputs[0].outputs[0].token_ids)
tps = generated_tokens / total_time
```

The interval covers the synchronous call including prompt handling, prefill, decode and final synchronization. It excludes model loading and HTTP. No explicit warm-up appears in this script. The caller's allocator can miss worker allocations.


## GPU memory

Three December vLLM calls returned 64 tokens. The second call and the packaged replay included monitoring. The following sample count refers to the second call. Across startup, generation and shutdown, 729 samples at a requested 50 ms interval peaked at 6,291 MiB against 24 MiB idle. Sampling includes unrelated device use and can miss brief peaks. The 2.92 GiB Transformers figure is a process allocator peak. Compare like counters in future runs.

Next, measure client time to first token, inter-token gaps and end-to-end latency separately from engine queueing. Define the latency target and acceptable error rate before choosing a sustainable request rate.
