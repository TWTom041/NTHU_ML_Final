#!/usr/bin/env bash
# Demo: `the tree on the left/right` on two real two-tree photos, through the CLI,
# for `final` (SAM3-Sp plus rules) and plain `sam3`. Masks -> results/official/demo/trees/,
# full-resolution overlays -> $ML_ROOT/runs/p3_trees/, then a summary + downscaled overlays.
#   CPUS=4 MEM=24G TIME=30 scripts/gpu_slot scripts/demo_trees.sh
set -euo pipefail
dir=results/official/demo/trees
full="$ML_ROOT/runs/p3_trees"
mkdir -p "$full"
: > "$dir/cli_log.txt"
for img in two_trees_a two_trees_b; do
  for side in left right; do
    for method in final sam3; do
      PYTHONWARNINGS=ignore uv run spatial-sam3 segment "$dir/$img.jpg" "the tree on the $side" --method "$method" \
        -o "$dir/${img}_${side}_${method}_mask.png" --overlay "$full/${img}_${side}_${method}_overlay.png" 2>&1 \
        | { grep -v -i warn || true; } | tee -a "$dir/cli_log.txt"
    done
  done
done
uv run python -m spatial_sam3.experiments.demo_trees
