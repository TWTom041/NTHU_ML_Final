#!/usr/bin/env bash
# Run a command in the reranker/ uv environment (on art2, via scripts/art2 or scripts/gpu_slot):
#   CPUS=8 MEM=32G TIME=60 scripts/gpu_slot reranker/run.sh python reranker/lv_score.py --variant dim
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
exec env UV_PROJECT_ENVIRONMENT="$ML_ROOT/lv-venv" uv run --project "$here" "$@"
