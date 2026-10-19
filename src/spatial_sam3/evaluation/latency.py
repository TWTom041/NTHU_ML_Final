"""Single-stream end-to-end latency per image-expression (SPEC §1 Latency, S1, S2).

Fixed sample: `data/latency_sample.csv`, 100 spatial expressions from each of RefCOCO /
RefCOCO+ / RefCOCOg val (seed 0; created once, then committed and reused, so every method
including SAM3 Agent is timed on the identical sample). Join key (dataset, sent_id).

Per expression, from image path + sentence to the final union mask on the host:
  load (image decode) -> method stages (parse, encode, ground, rules, postprocess)
  -> output (union mask to CPU). Each expression is processed alone: no image-encoding
cache across expressions. The model is loaded and warmed up (WARMUP expressions, not
timed) before timing. Stage boundaries synchronize CUDA, so stage times sum to the total
up to Python overhead between stages.

    scripts/latency.sh <method>
    python -m spatial_sam3.evaluation.latency rules-rel
"""

import argparse
import json
import os
import platform
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image

from spatial_sam3 import methods
from spatial_sam3.data import refcoco
from spatial_sam3.evaluation import summary
from spatial_sam3.methods import StageTimer
from spatial_sam3.paths import DERIVED_DIR, REPO_ROOT, RESULTS_DIR

SAMPLE_PATH = DERIVED_DIR / "latency_sample.csv"
SEED = 0
PER_DATASET = 100
WARMUP = 10
OUT_DIR = RESULTS_DIR / "official"


def load_sample() -> pd.DataFrame:
    """The committed sample; built from the RefCOCO/+/g val spatial subsets if absent."""
    if not SAMPLE_PATH.exists():
        df = refcoco.load_expressions()
        val = df[(df["split"] == "val") & df["relation"].notna()]
        parts = [val[val["dataset"] == d].sample(n=PER_DATASET, random_state=SEED) for d in refcoco.EVAL_SPLITS]
        cols = ["dataset", "split", "sent_id", "image_id", "file_name", "height", "width", "relation", "sentence"]
        pd.concat(parts)[cols].to_csv(SAMPLE_PATH, index=False)
    return pd.read_csv(SAMPLE_PATH)


def _stats(values) -> dict:
    v = np.asarray(values, dtype=float)
    return {
        "median": float(np.median(v)),
        "mean": float(v.mean()),
        "p90": float(np.percentile(v, 90)),
        "min": float(v.min()),
        "max": float(v.max()),
    }


def time_one(method: methods.Method, path, sentence: str) -> tuple[float, dict[str, float], str]:
    timer = StageTimer()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    with timer.stage("load"):
        image = Image.open(path).convert("RGB")
    pred = method.predict(image, sentence, timer)
    with timer.stage("output"):
        pred.union().cpu().numpy()
    return time.perf_counter() - start, dict(timer.seconds), pred.route


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("method", choices=list(methods.REGISTRY))
    args = ap.parse_args()
    sample = load_sample()
    method = methods.build(args.method)  # model load excluded from timing
    paths = [refcoco.image_path(f) for f in sample["file_name"]]
    for path, sentence in list(zip(paths, sample["sentence"]))[:WARMUP]:
        time_one(method, path, sentence)

    rows = []
    for r, path in zip(sample.itertuples(index=False), paths):
        total, stages, route = time_one(method, path, r.sentence)
        rows.append({"dataset": r.dataset, "sent_id": int(r.sent_id), "relation": r.relation, "route": route, "total": total, **stages})
    df = pd.DataFrame(rows)
    stage_cols = [c for c in methods.STAGES if c in df]
    df[stage_cols] = df[stage_cols].fillna(0.0)
    result = {
        "method": args.method,
        "description": methods.REGISTRY[args.method].description,
        "sample": str(SAMPLE_PATH.relative_to(REPO_ROOT)),
        "sample_seed": SEED,
        "sample_join_key": ["dataset", "sent_id"],
        "n": len(df),
        "warmup": WARMUP,
        "protocol": "single stream, one expression at a time from image path to host mask; model load excluded; "
        "warm (after warmup); CUDA synchronized at stage boundaries; no image-encoding cache across expressions",
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        "precision": "fp16 autocast",
        "torch": torch.__version__,
        "host": platform.node(),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "total": _stats(df["total"]),
        "stages": {c: _stats(df[c]) for c in stage_cols},
        "by_relation": {rel: {"n": len(g), **_stats(g["total"])} for rel, g in df.groupby("relation")},
        "by_route": {route: {"n": len(g), **_stats(g["total"])} for route, g in df.groupby("route")},
        "records": df.round(6).to_dict(orient="records"),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"latency_{args.method}.json"
    out.write_text(json.dumps(result, indent=1))
    summary.write_all()
    print(json.dumps({k: result[k] for k in ("method", "n", "gpu", "total", "stages", "by_route")}, indent=1))


if __name__ == "__main__":
    main()
