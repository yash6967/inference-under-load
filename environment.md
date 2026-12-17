# Environment and replay

## 2026-12-17

| Component | Observation |
| --- | --- |
| Host visible to WSL2 | Intel Core i7-14700, 15 GiB guest memory |
| Guest | Ubuntu 26.04.1 LTS, kernel 6.18.58.1-microsoft-standard-WSL2 |
| GPU 0 | NVIDIA RTX 5060, 8,151 MiB, compute capability 12.0 |
| Driver | 610.88, CUDA UMD 13.3 |
| Toolchains | nvcc 12.4.131 on default PATH, 13.4.92 available separately |
| Existing venv | Python 3.11.17, PyTorch 2.14.1+cu130, Transformers 5.19.0, vLLM 0.32.0 |
| Qwen | Qwen/Qwen2.5-1.5B-Instruct at 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 |
| Precision | vLLM log confirms BF16, Transformers requests FP16, SGLang resolved dtype unverified |
| SGLang | Separate venv_sglang, Python 3.12.15, SGLang 0.5.22 |

The [inventory](results/inventory.txt) has [12 dependency conflicts](results/conflicts.txt). Treat it as forensic evidence only. Two verified cache archives supplied openai 3.33.0 and humming-kernels 0.1.17 at runtime. They solved missing NamespaceTool and humming.tune.process_input imports. The installed vLLM requires Torch 2.13.0. An independent clean install has not been verified.

## Independent replay

Use a CUDA-capable Linux or WSL2 environment with nvidia-smi, Bash, Python 3.11 and a compatible vLLM stack. The following is an **untested setup recipe** for a fresh environment. Let the resolver select compatible dependencies. Record the resolved versions. Do not install the inventory as requirements.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install 'vllm==0.32.0'
python -m pip check
python -c 'import torch, vllm; print(torch.cuda.get_device_name(), torch.__version__, vllm.__version__)'
export HF_HOME="$HOME/models"
hf download Qwen/Qwen2.5-1.5B-Instruct --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306
./scripts/run.sh vllm
```

For the Transformers comparison use a separate compatible interpreter with CUDA PyTorch, Transformers 5.19.0 and Accelerate 1.15.0. Set PYTHON to that interpreter and run ./scripts/run.sh hf. The runner points the Qwen scripts at the pinned snapshot. The original runs resolved the same local cache by model ID.

## Local replay

Run from the new repository root. These paths assume the existing benchmark folder is a sibling. Use a separate shell for each environment or keep the subshells below.

```bash
export HF_HOME="$HOME/models"
old="$HOME/inference_benchmarks"
export PYTHON="$old/venv/bin/python"
( export PYTHONPATH="$(python3 scripts/cached.py)"; ./scripts/run.sh vllm )
./scripts/run.sh hf
(
  export PYTHON="$old/venv_sglang/bin/python"
  export CUDA_HOME=/usr/local/cuda-13.4 MAX_JOBS=2
  export PATH="$old/venv_sglang/bin:$CUDA_HOME/bin:/usr/local/bin:/usr/bin:/bin"
  ./scripts/run.sh sg
)
```

The cache helper prints archive paths only after matching SHA-256. If the cache expires, switch to a compatible environment. SGLang needed a newer compiler than the default and ninja on PATH. The copy fixes len(integer) by reading completion_tokens as an integer. It retains the original 0.80 static memory fraction. Ignore zero caller VRAM readings from worker-based engines.

## Separate experiments

- llama.cpp CUDA build eb182d85c0e304a69ecc0be0c5e12884691c116a. With llama-bench on PATH, set GGUF to the absolute path of qwen2.5-0.5b-instruct-q4_k_m.gguf. Run ./scripts/run.sh llama. It verifies the file checksum before using -p 13 -n 64 -ngl 99 -r 1 -o json. The original download source is unknown.
- hf8 uses meta-llama/Llama-3.1-8B-Instruct, cached revision 0e9e39f249a16976918f6564b8830bc894c89659, bitsandbytes 0.50.2 and NF4. Obtain gated weights with your own authorized account. Use ./scripts/run.sh hf8.
- awq8, awq84 and awq90 use hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 at db1f81ad4b8c7e39777509fac66c652eb0a52f91. Use the vLLM subshell above with the corresponding argument. Eager mode, context 2,048. The two 8B IDs use cached main, so verify the revision before comparing. At 0.80 the KV budget was −0.05 GiB, at 0.84 it was 0.27 GiB, and at 0.90 only 6.85 GiB was free against 7.16 GiB requested.
- The original test_qwen.py is interactive and lacks a timer. llama-cli, llama-server and llama-batched-bench were present. The 7B AWQ cache had no matching top-level benchmark. No server or batched test was run.
