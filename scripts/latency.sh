#!/usr/bin/env bash
# SPEC S1/S2: single-stream end-to-end latency of one registered method on the committed
# sample data/latency_sample.csv (300 spatial RefCOCO/+/g val expressions, seed 0), 1 V100,
# warm, model load excluded, per-stage breakdown -> results/official/latency_<method>.json.
#   scripts/latency.sh sam3
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
if [[ $# -ne 1 ]]; then
  sed -n '2,5p' "$0" >&2
  exit 2
fi
CPUS="${CPUS:-8}" MEM="${MEM:-32G}" TIME="${TIME:-60}" exec "$repo/scripts/gpu_slot" \
  uv run python -W ignore -m spatial_sam3.evaluation.latency "$1"
