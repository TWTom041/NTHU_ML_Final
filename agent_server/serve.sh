#!/usr/bin/env bash
# Serve the SAM3 Agent MLLM with vLLM on the GPU(s) of the current Slurm allocation.
#   PORT=8001 TP=1 agent_server/serve.sh
# Paths: everything goes under $ML_ROOT (environment: agent-venv, models: hf) unless AGENT_VENV or
# HF_HOME say otherwise. Without ML_ROOT, scripts/env.sh sets the paths of our cluster.
# V100: fp16 only (no bf16). Prefix caching on: the agent re-sends a ~66 KB system prompt
# every round.
# No Inductor compilation (it needs a working nvcc); CUDA graphs for decode only.
# COMPILATION_CONFIG overrides it, e.g. Qwen3.5-family models need '"custom_ops": ["-gemma_rms_norm"]'
# added: GemmaRMSNorm's CUDA path calls torch.compile itself.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
[[ -n "${ML_ROOT:-}" ]] || source "$here/../scripts/env.sh"
export HF_HOME="${HF_HOME:-$ML_ROOT/hf}"
cd "$here"
default_compilation='{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}'
compilation_config="${COMPILATION_CONFIG:-$default_compilation}"
read -r -a extra_args <<< "${EXTRA_ARGS:-}"  # e.g. EXTRA_ARGS="--max-num-seqs 8"
exec env UV_PROJECT_ENVIRONMENT="${AGENT_VENV:-$ML_ROOT/agent-venv}" uv run vllm serve "${MODEL:-Qwen/Qwen3-VL-8B-Thinking}" \
  --revision "${MODEL_REVISION:-92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b}" \
  --dtype float16 \
  --tensor-parallel-size "${TP:-1}" \
  --max-model-len "${MAX_LEN:-32768}" \
  --gpu-memory-utilization "${GPU_UTIL:-0.85}" \
  --enable-prefix-caching \
  --limit-mm-per-prompt '{"image": 3}' \
  --compilation-config "$compilation_config" \
  --port "${PORT:-8001}" "${extra_args[@]}"
