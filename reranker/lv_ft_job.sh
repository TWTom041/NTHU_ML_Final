#!/usr/bin/env bash
# LV-ft end to end in one GPU job (stage 1 for dev and `--split train` must have run):
#  1. short runs (SHORT_MIN minutes) for both renderings; keep `dim` unless `outline` is better on
#     both held-out synth-pool ranking metrics (pairwise AUC and selection accuracy); both are also
#     scored on the 300-expression dev subset for the report
#  2. full run (FULL_MIN minutes, decision head in fp32) with the chosen rendering, scored on all dev
#     expressions
#  3. results/lv_ft_dev_<run>.{json,md}
# Every step is resumable / skip-if-done: re-run after a yield.
#   CPUS=8 MEM=48G TIME=200 scripts/gpu_slot reranker/lv_ft_job.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
SHORT_MIN=${SHORT_MIN:-10}
FULL_MIN=${FULL_MIN:-45}
for v in dim outline; do
  "$here/run.sh" python -W ignore "$here/lv_train.py" --run "$v-short" --variant "$v" --minutes "$SHORT_MIN"
  "$here/run.sh" python -W ignore "$here/lv_score.py" --run "$v-short" --subset
done
chosen=$("$here/run.sh" python -c '
import json, sys
r = {v: json.load(open(f"results/lv_ft_train_{v}-short.json"))["val_after"]["ranking"]["all"] for v in ("dim", "outline")}
better = all(r["outline"][k] > r["dim"][k] for k in ("pairwise_auc", "selection_acc"))
print("outline" if better else "dim")
')
echo "chosen variant: $chosen"
run="$chosen-full-fp32head"
"$here/run.sh" python -W ignore "$here/lv_train.py" --run "$run" --variant "$chosen" --minutes "$FULL_MIN" --fp32-readout
"$here/run.sh" python -W ignore "$here/lv_score.py" --run "$run"
uv run python -m spatial_sam3.experiments.lv_ft_dev --run "$run" --compare dim-short outline-short
