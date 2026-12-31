#!/usr/bin/env bash
# SAM3-Sp and architectural additions: control (LoRA only), coord, bidir (gated), both (coord + gated bidir),
# and bidir_hard (negative result); two GPU lanes via scripts/gpu_slot. Conditions whose
# result file exists are skipped. Training and evaluation checkpoint under
# $ML_ROOT/ckpt/sam3sp/, so a job cancelled by the yield watcher resumes: the lane retries it
# after a pause (up to MAX_TRIES), and re-running this script continues.
set -uo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo"
MAX_TRIES=${MAX_TRIES:-6}

# Items: a condition (train + evaluate) or `cond_ablated` (evaluate the trained condition with
# coord_proj / bidir gates zeroed; needs the condition's checkpoint). A `_s<N>` suffix on the
# condition selects seed N (default 0), e.g. control_s1.
lane() {
  for item in "$@"; do
    cond="${item%_ablated}"
    extra=()
    [[ "$item" != "$cond" ]] && extra=(--ablate)
    [[ "$cond" =~ ^(.+)_s([0-9]+)$ ]] && { cond="${BASH_REMATCH[1]}"; extra+=(--seed "${BASH_REMATCH[2]}"); }
    for try in $(seq 1 "$MAX_TRIES"); do
      [[ -f "results/sam3sp_${item}.json" ]] && { echo "done $item"; break; }
      log="/tmp/sam3sp_${item}.try${try}.log"
      echo "run $item (try $try, log $log)"
      CPUS=8 MEM=48G TIME=150 scripts/gpu_slot uv run python -W ignore \
        -m spatial_sam3.experiments.train_sam3sp --cond "$cond" --skip-existing "${extra[@]}" > "$log" 2>&1
      [[ -f "results/sam3sp_${item}.json" ]] && { echo "done $item"; break; }
      if grep -qE "yield_watch: other users are waiting|DUE TO TIME LIMIT" "$log"; then
        echo "yielded or timed out: $item; resuming in 10 min"
        sleep 600
      else
        echo "failed: $item (see $log)"
        break
      fi
    done
  done
}

# With arguments: run exactly those items in ONE lane (one GPU slot), e.g.
#   scripts/sam3sp_sweep.sh exhaustive control_cf coord_cf coord_cf_ablated
if [[ $# -gt 0 ]]; then
  lane "$@"
else
  lane control coord coord_ablated &
  lane bidir both bidir_hard bidir_ablated both_ablated &
  wait
fi
CPUS=2 MEM=8G TIME=10 scripts/art2 uv run python -m spatial_sam3.experiments.sam3sp_summary
