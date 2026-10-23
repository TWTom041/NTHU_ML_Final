#!/usr/bin/env bash
# SPEC E1: official evaluation of registered method(s) on benchmark spatial subset(s), one
# 1-GPU job through scripts/gpu_slot. Resumable: per-expression records are appended under
# $ML_ROOT/runs/official/<benchmark>/<method>/, so rerunning after a yield continues.
# Writes results/official/<benchmark>/<method>.{json,csv,md}, <benchmark>/table.{csv,md}
# and results/official/summary.{csv,md}.
#   scripts/eval_official.sh refcoco-testA sam3
#   scripts/eval_official.sh all sam3,rules-rel
#   scripts/eval_official.sh refl4-val all          # every registered method
# Benchmarks: refcoco-{val,testA,testB} refcoco+-{val,testA,testB} refcocog-{val,test}
#             refl4-{val,test} geosynth-{dev,test} custom, or all.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
if [[ $# -lt 1 || $# -gt 2 ]]; then
  sed -n '2,11p' "$0" >&2
  exit 2
fi
CPUS="${CPUS:-8}" MEM="${MEM:-32G}" TIME="${TIME:-600}" exec "$repo/scripts/gpu_slot" \
  uv run python -W ignore -m spatial_sam3.evaluation.official "$1" "${2:-all}"
