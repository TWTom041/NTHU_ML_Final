#!/usr/bin/env bash
# SPEC P3 literal demo: `the tree on the left/right` on two real two-tree photos, through the CLI,
# for the CLI default (`final`) and plain `sam3`. Masks -> results/official/p3_demo/trees/,
# full-resolution overlays -> $ML_ROOT/runs/p3_trees/, then a summary + downscaled overlays.
#   CPUS=4 MEM=24G TIME=30 scripts/gpu_slot scripts/p3_trees.sh
set -euo pipefail
dir=results/official/p3_demo/trees
full="$ML_ROOT/runs/p3_trees"
mkdir -p "$full"
: > "$dir/cli_log.txt"
for img in two_trees_a two_trees_b; do
  for side in left right; do
    for method in default sam3; do
      name=$([[ $method == default ]] && echo final || echo sam3)
      args=()
      [[ $method == sam3 ]] && args=(--method sam3)  # `final` runs as the CLI default (no --method)
      PYTHONWARNINGS=ignore uv run spatial-sam3 segment "$dir/$img.jpg" "the tree on the $side" "${args[@]}" \
        -o "$dir/${img}_${side}_${name}_mask.png" --overlay "$full/${img}_${side}_${name}_overlay.png" 2>&1 \
        | { grep -v -i warn || true; } | tee -a "$dir/cli_log.txt"
    done
  done
done
uv run python -m spatial_sam3.experiments.p3_trees
