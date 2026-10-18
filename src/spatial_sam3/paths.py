"""Filesystem locations, configured by scripts/env.sh."""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ML_ROOT = Path(os.environ.get("ML_ROOT", "/var/tmp/twtom/ml_final"))
DATA_ROOT = Path(os.environ.get("DATA_ROOT", ML_ROOT / "data"))
SAM3_CKPT = Path(os.environ.get("SAM3_CKPT", ML_ROOT / "ckpt/sam3/sam3.pt"))

COCO_TRAIN2014 = DATA_ROOT / "coco/train2014"
REFCOCO_DIR = DATA_ROOT / "refcoco"
# Small derived artifacts (subsets, splits, results) are versioned in the repo.
DERIVED_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"
