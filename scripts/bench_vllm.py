import os
os.environ["VLLM_ENGINE_READY_TIMEOUT_S"] = "120"

import time
import torch
from vllm import LLM, SamplingParams

MODEL_ID = "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4"

def benchmark_vllm(prompt: str, max_new_tokens: int = 64):
    print(f"Initializing vLLM v1 engine in eager mode for {MODEL_ID}...")

    llm = LLM(
        model=MODEL_ID,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.80,
        max_model_len=2048,
        enforce_eager=True,  # Bypasses heavy CUDA graph memory overhead
        trust_remote_code=True
    )

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=max_new_tokens
    )

    print("Running vLLM benchmark generation...")
    torch.cuda.reset_peak_memory_stats()

    start_time = time.perf_counter()
    outputs = llm.generate([prompt], sampling_params)
    torch.cuda.synchronize()
    total_time = time.perf_counter() - start_time

    generated_tokens = len(outputs[0].outputs[0].token_ids)
    tps = generated_tokens / total_time
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)

    print(f"\n==========================================")
    print(f"       vLLM v1 AWQ BENCHMARK METRICS      ")
    print(f"==========================================")
    print(f" Generated Tokens     : {generated_tokens}")
    print(f" Total Generation Time: {total_time:.4f} seconds")
    print(f" Throughput (TPS)     : {tps:.2f} tokens/sec")
    print(f" Peak VRAM            : {peak_vram:.2f} GB")
    print(f"==========================================")

if __name__ == "__main__":
    test_prompt = "Explain the mechanics of paged attention in high performance systems."
    benchmark_vllm(test_prompt)
