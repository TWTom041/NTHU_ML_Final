#!/usr/bin/env bash
# Serve the SAM3 Agent MLLM with vLLM on the GPU(s) of the current Slurm allocation.
#   PORT=8001 TP=1 agent_server/serve.sh
# V100: fp16 only (no bf16). Prefix caching on: the agent re-sends a ~66 KB system prompt
# every round (SPEC §1 latency definition requires the fastest setup that runs).
# No Inductor compilation (it fails on art2: no usable nvcc); CUDA graphs for decode only.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/../scripts/env.sh"
cd "$here"
# Revision = the snapshot used for every Agent result in experiments/LOG.md.
exec env UV_PROJECT_ENVIRONMENT="$AGENT_VENV" uv run vllm serve "${MODEL:-Qwen/Qwen3-VL-8B-Thinking}" \
  --revision "${MODEL_REVISION:-92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b}" \
  --dtype float16 \
  --tensor-parallel-size "${TP:-1}" \
  --max-model-len "${MAX_LEN:-32768}" \
  --gpu-memory-utilization "${GPU_UTIL:-0.85}" \
  --enable-prefix-caching \
  --limit-mm-per-prompt '{"image": 3}' \
  --compilation-config '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --port "${PORT:-8001}"
