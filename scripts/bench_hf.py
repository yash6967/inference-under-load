import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"

def measure_rigorous_baseline(prompt: str, max_new_tokens: int = 64):
    print(f"Loading tokenizer locally...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4"
    )

    print("Loading model for rigorous benchmarking...")
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=quantization_config,
        device_map="auto",
        local_files_only=True
    )

    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    prompt_len = inputs.input_ids.shape[1]

    # 1. Warmup (crucial to clear PyTorch/CUDA JIT compilation overhead)
    print("Warming up GPU kernels...")
    for _ in range(2):
        _ = model.generate(**inputs, max_new_tokens=16, use_cache=True)
    torch.cuda.synchronize()

    # 2. Precise CUDA Event Timing for Generation
    print("Running precise CUDA-event benchmark...")
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    torch.cuda.synchronize()
    start_event.record()

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id
        )

    end_event.record()
    torch.cuda.synchronize()

    # Elapsed time in milliseconds converted to seconds
    elapsed_time_ms = start_event.elapsed_time(end_event)
    total_time = elapsed_time_ms / 1000.0

    generated_tokens = max_new_tokens  # Fixed generation length
    tps = generated_tokens / total_time
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)

    print(f"\n==========================================")
    print(f"       RIGOROUS HF BASELINE METRICS       ")
    print(f"==========================================")
    print(f" Prompt Tokens        : {prompt_len}")
    print(f" Generated Tokens     : {generated_tokens}")
    print(f" Pure Generation Time : {total_time:.4f} seconds")
    print(f" Throughput (TPS)     : {tps:.2f} tokens/sec")
    print(f" Peak VRAM            : {peak_vram:.2f} GB")
    print(f"==========================================")

if __name__ == "__main__":
    test_prompt = "Explain the mechanics of paged attention in high performance systems."
    measure_rigorous_baseline(test_prompt)
