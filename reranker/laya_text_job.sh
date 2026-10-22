#!/usr/bin/env bash
# Laya-text-ft (SPEC M5 ablation) end to end in one GPU job; stage 1 (lv_candidates, dev and --split train)
# must have run, and LV-zs / LV-ft dev scores must exist (lv_zs_job.sh, lv_ft_job.sh). Resumable.
# Default: the reported run (state format v2). The first attempt was RUN=text-100m FORMAT=v1.
#   CPUS=8 MEM=48G TIME=180 scripts/gpu_slot reranker/laya_text_job.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
RUN=${RUN:-text-v2-100m}
FORMAT=${FORMAT:-v2}
MINUTES=${MINUTES:-100}
"$here/run.sh" python -W ignore "$here/laya_text_train.py" --run "$RUN" --minutes "$MINUTES" --state-format "$FORMAT"
"$here/run.sh" python -W ignore "$here/laya_text_score.py"              # zero-shot text Laya (state v1)
"$here/run.sh" python -W ignore "$here/laya_text_score.py" --run "$RUN"
uv run python -m spatial_sam3.experiments.laya_text_dev --run "$RUN"
