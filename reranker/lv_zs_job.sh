#!/usr/bin/env bash
# LV-zs stages 2-3 in one GPU job (stage 1, spatial_sam3.experiments.lv_candidates, must have run):
# score both variants on the 300-expression subset, choose one (higher subset gIoU), score all dev
# expressions with it, write results/lv_zs_dev.{json,md}. Resumable: re-run after a yield.
#   CPUS=8 MEM=32G TIME=120 scripts/gpu_slot reranker/lv_zs_job.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
for v in dim outline; do
  "$here/run.sh" python -W ignore "$here/lv_score.py" --variant "$v" --subset
done
chosen=$(uv run python -m spatial_sam3.experiments.lv_zs_dev --choose)
echo "chosen variant: $chosen"
"$here/run.sh" python -W ignore "$here/lv_score.py" --variant "$chosen"
uv run python -m spatial_sam3.experiments.lv_zs_dev
