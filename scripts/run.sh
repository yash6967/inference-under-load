#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
engine=${1:?Choose hf, vllm, sg, llama, hf8, awq8, awq84 or awq90}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME=${HF_HOME:-$HOME/models}
py=${PYTHON:-python3}
case "$engine" in
  hf|vllm|sg)
    QWEN_SNAPSHOT=$("$py" - <<'PY'
from huggingface_hub import snapshot_download
from pathlib import Path
p = Path(snapshot_download("Qwen/Qwen2.5-1.5B-Instruct",revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306",local_files_only=True))
if p.name != "989aa7980e4cf806f80c7fef2b1adb7bc71aa306" or not (p/"model.safetensors").is_file():
    raise SystemExit("Check cached revision and model weights in HF_HOME")
print(p)
PY
    )
    export QWEN_SNAPSHOT
    case "$engine" in
      hf) script=bench_hf_qwen.py ;;
      vllm) script=bench_vllm_qwen.py ;;
      sg) script=bench_sglang_qwen.py ;;
    esac ;;
  hf8) script=bench_hf.py ;;
  awq8) script=bench_vllm.py ;;
  awq84) script=awq84.py ;;
  awq90) script=awq90.py ;;
  llama)
    model=${GGUF:?Set GGUF to an absolute file path}
    echo "6eb923e7d26e9cea28811e1a8e852009b21242fb157b26149d3b188f3a8c8653  $model" | sha256sum -c - >&2
    exec llama-bench -m "$model" -p 13 -n 64 -ngl 99 -r 1 -o json ;;
  *) exit 2 ;;
esac
if [[ ${CHECK_ONLY:-0} == 1 ]]; then echo "Ready: $script"; exit 0; fi
mkdir -p runs
out=$(mktemp -d "runs/$engine.XXXXXX")
echo "Local output in $out"
nvidia-smi -i 0 --query-gpu=timestamp,memory.used --format=csv,noheader,nounits -lms 50 > "$out/gpu.csv" &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
sleep 1
kill -0 "$pid"
"$py" -u "scripts/$script" 2>&1 | tee "$out/output.log"
sleep 1
awk -F, 'NR==1{idle=$2+0} $2+0>peak{peak=$2+0} END{if(!peak)exit 1;print "GPU MiB idle",idle,"peak",peak}' "$out/gpu.csv"
