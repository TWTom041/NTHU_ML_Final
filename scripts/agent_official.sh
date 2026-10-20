#!/usr/bin/env bash
# SAM3 Agent on ONE GPU (one scripts/gpu_slot slot): vLLM (agent_server/serve.sh) and SAM3 +
# the official agent loop share the V100. Arguments go to spatial_sam3.evaluation.agent_official.
# Resumable per expression; rerun the same command after a yield/timeout.
#   scripts/agent_official.sh eval --concurrency 4
#   scripts/agent_official.sh latency
# GPU_UTIL: vLLM's share of the GPU (default 0.76: KV cache >= the 32k max length, ~7 GB left
# for SAM3). vLLM starts first, so its memory check sees an empty GPU.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
if [[ "${1:-}" != "--inside" ]]; then
  [[ $# -ge 1 ]] || { sed -n '2,8p' "$0" >&2; exit 2; }
  CPUS="${CPUS:-8}" MEM="${MEM:-64G}" TIME="${TIME:-1440}" exec "$repo/scripts/gpu_slot" "$repo/scripts/agent_official.sh" --inside "$@"
fi
shift
log="$ML_ROOT/vllm_$SLURM_JOB_ID.log"
GPU_UTIL="${GPU_UTIL:-0.76}" "$repo/agent_server/serve.sh" > "$log" 2>&1 &
server=$!
trap 'kill $server 2>/dev/null || true' EXIT
for _ in $(seq 1 180); do
  curl -sf localhost:8001/health >/dev/null && break
  kill -0 $server 2>/dev/null || { echo "vLLM server died, see $log" >&2; exit 1; }
  sleep 5
done
curl -sf localhost:8001/health >/dev/null || { echo "vLLM server not healthy after 15 min, see $log" >&2; exit 1; }
grep -m1 "Available KV cache memory" "$log" >&2 || true
uv run python -W ignore -m spatial_sam3.evaluation.agent_official "$@"
