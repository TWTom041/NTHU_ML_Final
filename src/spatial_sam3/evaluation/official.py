"""Official evaluation of registered methods on the benchmark spatial subsets.

Per benchmark and method:
  $ML_ROOT/runs/official/<benchmark>/<method>/records.jsonl   per-expression records, appended
                                                              per image (resumable)
  results/official/<benchmark>/<method>.{json,csv,md}         gIoU / cIoU / Acc@0.5, overall
                                                              (spatial) and per relation type
  results/official/<benchmark>/table.{csv,md}, summary.{csv,md}   combined tables (all methods)

Prediction = union of the method's selected masks; an empty prediction scores IoU 0.
Ref-L4: box IoU (box enclosing the selected boxes vs GT box) on every row, mask IoU on
COCO-sourced rows only. Official splits are for reporting only, never for tuning.

`full` instead of a benchmark name evaluates the whole RefCOCO/+/g splits (non-spatial
expressions included, comparable with published numbers) into results/official_full/.

    scripts/eval_official.sh <benchmark|all> <method[,method...]|all>
    python -m spatial_sam3.evaluation.official refcoco-val sam3,rules-rel
"""

import argparse
import json
import os
import time

import pandas as pd
import torch
from PIL import Image

from spatial_sam3 import methods
from spatial_sam3.data import refcoco
from spatial_sam3.evaluation import summary
from spatial_sam3.evaluation.benchmarks import Benchmark, resolve
from spatial_sam3.lexicon import RELATION_TYPES
from spatial_sam3.masks import MATCH_IOU
from spatial_sam3.paths import ML_ROOT, RESULTS_DIR

RUNS_DIR = ML_ROOT / "runs/official"
OUT_DIR = RESULTS_DIR / "official"
FULL_OUT_DIR = RESULTS_DIR / "official_full"
SUBSETS = ("spatial", *reversed(RELATION_TYPES))  # spatial, absolute, ordinal, relative


def records_path(bench: Benchmark, method: str):
    return RUNS_DIR / bench.name / method / "records.jsonl"


def _box_iou(pred: list[float] | None, gt_xywh) -> tuple[float, float, float]:
    x, y, w, h = (float(v) for v in gt_xywh)
    if pred is None:
        return 0.0, 0.0, w * h
    iw = max(0.0, min(pred[2], x + w) - max(pred[0], x))
    ih = max(0.0, min(pred[3], y + h) - max(pred[1], y))
    inter = iw * ih
    union = max(0.0, pred[2] - pred[0]) * max(0.0, pred[3] - pred[1]) + w * h - inter
    return inter / max(union, 1e-9), inter, union


def evaluate_image(method: methods.Method, bench: Benchmark, rows: pd.DataFrame) -> list[dict]:
    first = rows.iloc[0]
    h, w = int(first.height), int(first.width)
    image = Image.open(bench.image_path(first.file_name)).convert("RGB")
    if image.size != (w, h):
        raise ValueError(f"{first.file_name}: size {image.size} != annotated {(w, h)}")
    preds = method.predict_batch(image, list(rows["sentence"]))
    records = []
    for r, pred in zip(rows.itertuples(index=False), preds):
        rec = {
            bench.id_column: int(getattr(r, bench.id_column)),
            "image_id": r.image_id if bench.is_refl4 else int(r.image_id),
            "relation": None if pd.isna(r.relation) else r.relation,
            "route": pred.route,
            "n_masks": len(pred.masks),
        }
        if bench.is_refl4:
            box = pred.union_box()
            rec["source"] = r.source
            rec["box_iou"], rec["box_inter"], rec["box_union"] = _box_iou(box, r.bbox_xywh)
            rec["mask_iou"] = rec["mask_inter"] = rec["mask_union"] = None
        if r.segmentation is not None and not pd.isna(r.segmentation):
            mask = pred.union()
            gt = torch.as_tensor(refcoco.decode_mask(r.segmentation, h, w), device=mask.device)
            inter, union = int((mask & gt).sum()), int((mask | gt).sum())
            iou = inter / union if union else 0.0
            prefix = "mask_" if bench.is_refl4 else ""
            rec.update({f"{prefix}iou": iou, f"{prefix}inter": inter, f"{prefix}union": union})
        records.append(rec)
    return records


def load_records(path, expected: pd.Series) -> list[dict]:
    """Records of fully written images only (a cancelled job can leave a partial last line)."""
    if not path.exists():
        return []
    by_image: dict = {}
    for line in path.read_text().splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        by_image.setdefault(rec["image_id"], {})[json.dumps(rec, sort_keys=True)] = rec
    out = []
    for image_id, recs in by_image.items():
        if image_id in expected.index and len(recs) == expected[image_id]:
            out.extend(recs.values())
    return out


def _metrics(g: pd.DataFrame, prefix: str) -> dict:
    iou = g[f"{prefix}iou"]
    return {
        f"{prefix.replace('_', ' ')}gIoU": float(iou.mean()) if len(g) else float("nan"),
        f"{prefix.replace('_', ' ')}cIoU": float(g[f"{prefix}inter"].sum() / max(g[f"{prefix}union"].sum(), 1e-9))
        if len(g)
        else float("nan"),
        f"{prefix.replace('_', ' ')}Acc@0.5": float((iou >= MATCH_IOU).mean()) if len(g) else float("nan"),
    }


def summarize(df: pd.DataFrame, bench: Benchmark) -> list[dict]:
    rows = []
    for subset in (("full", "non-spatial", *SUBSETS) if bench.full else SUBSETS):
        if subset == "full":
            g = df
        elif subset == "non-spatial":
            g = df[df["relation"].isna()]
        else:
            g = df[df["relation"].notna()] if subset == "spatial" else df[df["relation"] == subset]
        row = {"subset": subset, "n": len(g)}
        if bench.is_refl4:
            row |= _metrics(g, "box_")
            m = g[g["mask_iou"].notna()]
            row["n mask"] = len(m)
            row |= _metrics(m.astype({"mask_iou": float}), "mask_")
        else:
            row |= _metrics(g, "")
        row["routed"] = float((g["route"] != "sam3").mean()) if len(g) else float("nan")
        rows.append(row)
    return rows


def write_results(bench: Benchmark, method: str, df: pd.DataFrame, seconds: float) -> None:
    rows = summarize(df, bench)
    out = (FULL_OUT_DIR if bench.full else OUT_DIR) / bench.name
    out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.insert(0, "method", method)
    table.insert(0, "benchmark", bench.name)
    table.to_csv(out / f"{method}.csv", index=False, float_format="%.4f")
    compact = df.drop(columns=["image_id"]).round(5)
    (out / f"{method}.json").write_text(
        json.dumps(
            {
                "benchmark": bench.name,
                "method": method,
                "description": methods.REGISTRY[method].description if method in methods.REGISTRY else None,
                "config": {
                    "subset": "whole split" if bench.full else "spatial (lexicon v1 relation column)",
                    "prediction": "union of selected masks; empty = IoU 0",
                    "precision": "fp16 autocast",
                    "metrics": "box IoU on all rows, mask IoU on COCO rows" if bench.is_refl4 else "mask IoU",
                    "acc_threshold": MATCH_IOU,
                    "records": str(records_path(bench, method)),
                    "slurm_job": os.environ.get("SLURM_JOB_ID"),
                    "gpu": torch.cuda.get_device_name(),
                    "run_seconds_this_session": round(seconds, 1),
                },
                "summary": rows,
                # Columnar per-expression records, joinable on (benchmark, id column).
                "records": compact.to_dict(orient="list"),
            },
            allow_nan=True,
        )
    )
    (out / f"{method}.md").write_text(
        f"# {method} on {bench.name} ({'whole split' if bench.full else 'spatial subset'})\n\n"
        + (f"{methods.REGISTRY[method].description}.\n\n" if method in methods.REGISTRY else "")
        + summary.render_table(table.drop(columns=["benchmark", "method"]))
    )


def run(method_name: str, method: methods.Method, bench: Benchmark) -> None:
    expressions = bench.expressions()
    expected = expressions.groupby("image_id").size()
    path = records_path(bench, method_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    records = load_records(path, expected)
    done = {r["image_id"] for r in records}
    if records:  # rewrite without partial images so the file stays one line per record
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
    groups = [(i, rows) for i, rows in expressions.groupby("image_id") if i not in done]
    print(f"[{bench.name} / {method_name}] {len(expressions)} expressions, {len(done)} images done, {len(groups)} to go", flush=True)
    start = time.perf_counter()
    with open(path, "a") as f:
        for k, (_, rows) in enumerate(groups):
            recs = evaluate_image(method, bench, rows)
            f.write("".join(json.dumps(r) + "\n" for r in recs))
            f.flush()
            records.extend(recs)
            if k % 500 == 0:
                print(f"  {k}/{len(groups)} images, {time.perf_counter() - start:.0f} s", flush=True)
    df = pd.DataFrame(records)
    if len(df) != len(expressions) or df[bench.id_column].duplicated().any():
        raise RuntimeError(f"{bench.name}/{method_name}: {len(df)} records for {len(expressions)} expressions")
    write_results(bench, method_name, df, time.perf_counter() - start)
    spatial = summarize(df, bench)[0]
    print(f"  {bench.primary} {spatial[bench.primary]:.4f} (n = {spatial['n']})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("benchmarks", help="'all', 'full' or comma-separated benchmark names")
    ap.add_argument("methods", help=f"'all' or comma-separated method names ({', '.join(methods.REGISTRY)})")
    args = ap.parse_args()
    benches = resolve(args.benchmarks)
    names = list(methods.REGISTRY) if args.methods == "all" else args.methods.split(",")
    for name in names:
        if name not in methods.REGISTRY:
            raise SystemExit(f"unknown method {name!r}; registered: {', '.join(methods.REGISTRY)}")
    for name in names:
        method = methods.build(name)
        for bench in benches:
            run(name, method, bench)
            if not bench.full:
                summary.write_all()


if __name__ == "__main__":
    main()
