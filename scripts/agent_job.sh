#!/usr/bin/env bash
# SAM3 Agent evaluation on art2 with 2 GPUs: vLLM (agent_server) on the first, SAM3 and the
# agent loop on the second. Arguments go to spatial_sam3.experiments.agent_dev.
#   TIME=240 scripts/agent_job.sh --per-cell 4 --concurrency 4 --tag pilot
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
args=$(printf '%q ' "$@")
exec srun -p gpu -w art2 -n 1 --gres=gpu:2 -c "${CPUS:-16}" --mem="${MEM:-96G}" -t "${TIME:-240}" bash -c "
set -euo pipefail
source '$repo/scripts/env.sh'
cd '$repo'
[[ '${YIELD:-0}' == 1 ]] && scripts/yield_watch.sh \$SLURM_JOB_ID &
IFS=, read -r gpu_server gpu_client <<< \"\$CUDA_VISIBLE_DEVICES\"
log=\$ML_ROOT/vllm_\$SLURM_JOB_ID.log
CUDA_VISIBLE_DEVICES=\$gpu_server agent_server/serve.sh > \$log 2>&1 &
server=\$!
trap 'kill \$server 2>/dev/null || true' EXIT
for _ in \$(seq 1 180); do
  curl -sf localhost:8001/health >/dev/null && break
  kill -0 \$server 2>/dev/null || { echo 'vLLM server died, see '\$log; exit 1; }
  sleep 5
done
curl -sf localhost:8001/health >/dev/null || { echo 'vLLM server not healthy after 15 min'; exit 1; }
CUDA_VISIBLE_DEVICES=\$gpu_client uv run python -W ignore -m spatial_sam3.experiments.agent_dev $args
"
