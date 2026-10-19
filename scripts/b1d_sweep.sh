#!/usr/bin/env bash
# B1(d) v2 sweep: 4 components x 3 learning rates, multi-positive loss, two GPU lanes.
# Each config is its own Slurm job (with the yield watcher); configs whose result file
# exists are skipped, so re-running after a yield continues the sweep.
set -uo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo"

lane() {
  for component in "$@"; do
    for lr in 0.0001 0.0003 0.001; do
      name="${component}_multi_lr$(python3 -c "print(f'{float(\"$lr\"):g}')")"
      [[ -f "results/b1d_${name}.json" ]] && { echo "skip $name"; continue; }
      echo "run $name"
      GPUS=1 CPUS=8 MEM=64G TIME=90 scripts/art2 uv run python -W ignore \
        -m spatial_sam3.experiments.b1d_component_ft --component "$component" --loss multi --lr "$lr" \
        > "/tmp/b1d_${name}.log" 2>&1 || echo "failed or yielded: $name (see /tmp/b1d_${name}.log)"
    done
  done
}

lane scoring decoder &
lane text fusion &
wait
ls results/b1d_*_multi_*.json
