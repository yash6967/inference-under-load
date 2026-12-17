import os
import time
import torch
import sglang as sgl

MODEL_ID = os.environ.get("QWEN_SNAPSHOT", "Qwen/Qwen2.5-1.5B-Instruct")

def measure_sglang_benchmark(prompt: str, max_new_tokens: int = 64):
    print(f"Initializing SGLang Engine for {MODEL_ID}...")

    # Initialize SGLang runtime engine
    engine = sgl.Engine(
        model_path=MODEL_ID,
        tp_size=1,
        mem_fraction_static=0.80
    )

    sampling_params = {
        "temperature": 0.0,
        "max_new_tokens": max_new_tokens
    }

    print("Running SGLang benchmark generation...")
    torch.cuda.reset_peak_memory_stats()

    start_time = time.perf_counter()

    # SGLang synchronous generate call
    response = engine.generate(prompt, sampling_params)

    torch.cuda.synchronize()
    total_time = time.perf_counter() - start_time

    # Extract text and generated token count
    generated_text = response["text"]
    # SGLang returns token counts in metadata or we can approximate via tokenizer if needed,
    # but let's check response metadata structure or count via output length
    generated_tokens = int(response['meta_info']['completion_tokens'])
    tps = generated_tokens / total_time
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)

    print(f"\n==========================================")
    print(f"    QWEN 2.5 1.5B SGLANG BENCHMARK METRICS")
    print(f"==========================================")
    print(f" Generated Tokens     : {generated_tokens}")
    print(f" Total Generation Time: {total_time:.4f} seconds")
    print(f" Throughput (TPS)     : {tps:.2f} tokens/sec")
    print(f" Peak VRAM            : {peak_vram:.2f} GB")
    print(f"==========================================")

    # Shutdown engine cleanly
    engine.shutdown()

if __name__ == "__main__":
    test_prompt = "Explain the mechanics of paged attention in high performance systems."
    measure_sglang_benchmark(test_prompt)
