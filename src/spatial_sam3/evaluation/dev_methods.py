"""Registered methods on the dev set (`baseline_dev`: 7,865 spatial + 2,000 non-spatial
RefCOCO/+/g dev expressions; D5, tuning/selection data), compared with the dev records of the
existing methods (same expressions, joined on (dataset, sent_id)):

  sam3         results/baseline_dev.json (iou_top)
  rules        results/rules_dev.json (unresolved -> SAM3)
  lv-zs, lvft-ordrel   results/lv_ft_dev_dim-full-fp32head.json (`LV-zs` = LV-zs on every routed type of that
               run, so only the ordinal + relative rows are comparable; `LV-ft ord+rel`); ordinal +
               relative and 1,000 absolute dev expressions only
  laya-text-ft results/laya_text_dev_text-v2-100m.json (`Laya-text-ft ord+rel`), same 4,217 expressions

Per-expression records: $ML_ROOT/runs/dev_methods/<method>/records.jsonl (resumable per image).
Writes results/dev_methods.{json,md}: gIoU per relation type (pooled over the 3 datasets) and
per dataset x relation, plus paired bootstrap Δ on ordinal + relative.

    CPUS=8 MEM=48G TIME=300 scripts/gpu_slot uv run python -W ignore -m spatial_sam3.evaluation.dev_methods run hybrid
    python -m spatial_sam3.evaluation.dev_methods summary
"""

import argparse
import json

import numpy as np
import pandas as pd
import torch
from PIL import Image

from spatial_sam3 import methods
from spatial_sam3.data import refcoco
from spatial_sam3.evaluation.summary import render_table
from spatial_sam3.experiments import baseline_dev
from spatial_sam3.paths import ML_ROOT, RESULTS_DIR

RUNS_DIR = ML_ROOT / "runs/dev_methods"
OUT_JSON, OUT_MD = RESULTS_DIR / "dev_methods.json", RESULTS_DIR / "dev_methods.md"
RELATIONS = ("absolute", "ordinal", "relative", "non-spatial")
KEY = ["dataset", "sent_id"]
N_BOOT, SEED = 2000, 0


def records_path(method: str):
    return RUNS_DIR / method / "records.jsonl"


def run(method_name: str) -> None:
    expressions = baseline_dev.dev_expressions()
    path = records_path(method_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    done_images, lines = set(), []
    if path.exists():  # keep fully written images only
        recs = [json.loads(line) for line in path.read_text().splitlines() if line.endswith("}")]
        expected = expressions.groupby("image_id").size()
        got = pd.Series([r["image_id"] for r in recs]).value_counts()
        done_images = {i for i, n in got.items() if n == expected.get(i, -1)}
        lines = [json.dumps(r) + "\n" for r in recs if r["image_id"] in done_images]
        path.write_text("".join(lines))
    groups = [(i, g) for i, g in expressions.groupby("image_id") if i not in done_images]
    print(f"[dev / {method_name}] {len(expressions)} expressions, {len(done_images)} images done, {len(groups)} to go", flush=True)
    if not groups:
        return
    method = methods.build(method_name)
    with open(path, "a") as f:
        for k, (image_id, rows) in enumerate(groups):
            first = rows.iloc[0]
            h, w = int(first.height), int(first.width)
            image = Image.open(refcoco.image_path(first.file_name)).convert("RGB")
            preds = method.predict_batch(image, list(rows["sentence"]))
            out = []
            for r, pred in zip(rows.itertuples(index=False), preds):
                mask = pred.union()
                gt = torch.as_tensor(refcoco.decode_mask(r.segmentation, h, w), device=mask.device)
                inter, union = int((mask & gt).sum()), int((mask | gt).sum())
                out.append({"dataset": r.dataset, "sent_id": int(r.sent_id), "image_id": int(image_id),
                            "relation": r.relation, "route": pred.route, "iou": inter / union if union else 0.0,
                            "inter": inter, "union": union})
            f.write("".join(json.dumps(o) + "\n" for o in out))
            f.flush()
            if k % 200 == 0:
                print(f"  {k}/{len(groups)} images", flush=True)


def reference_frames() -> dict[str, pd.Series]:
    """IoU per (dataset, sent_id) for methods evaluated on dev by earlier experiments."""
    base = pd.DataFrame(json.loads((RESULTS_DIR / "baseline_dev.json").read_text()))
    refs = {"sam3": base.set_index(KEY)["iou_top"]}
    rules = pd.DataFrame(json.loads((RESULTS_DIR / "rules_dev.json").read_text())["records"]).set_index(KEY)
    refs["rules"] = rules["iou"].where(rules["resolved"], refs["sam3"].reindex(rules.index))
    lv = pd.DataFrame(json.loads((RESULTS_DIR / "lv_ft_dev_dim-full-fp32head.json").read_text())["records"]).set_index(KEY)
    ordrel = lv["relation"].isin(["ordinal", "relative"])
    refs["lv-zs"] = lv.loc[ordrel, "LV-zs"].map(lambda t: t[0]).reindex(lv.index).fillna(lv["SAM3"].map(lambda t: t[0]))
    refs["lvft-ordrel"] = lv["LV-ft ord+rel"].map(lambda t: t[0])
    lt = pd.DataFrame(json.loads((RESULTS_DIR / "laya_text_dev_text-v2-100m.json").read_text())["records"]).set_index(KEY)
    refs["laya-text-ft"] = lt["Laya-text-ft ord+rel"].map(lambda t: t[0])
    fs = pd.DataFrame(json.loads((RESULTS_DIR / "final_select_dev.json").read_text())["records"]).set_index(KEY)
    refs["sam3sp"], refs["final"] = fs["sam3sp:iou"], fs["sp+rulesSp-near:iou"]
    return refs


def _ci(m: np.ndarray, s: np.ndarray, rng) -> str:
    idx = rng.integers(0, len(m), (N_BOOT, len(m)))
    lo, hi = np.percentile((m[idx] - s[idx]).mean(1), [2.5, 97.5])
    return f"{m.mean() - s.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"


def summary() -> None:
    expressions = baseline_dev.dev_expressions().set_index(KEY)
    cols = reference_frames()
    run_methods = sorted(p.parent.name for p in RUNS_DIR.glob("*/records.jsonl"))
    routed = {}
    for m in run_methods:
        df = pd.DataFrame([json.loads(line) for line in records_path(m).read_text().splitlines()]).set_index(KEY)
        if len(df) != len(expressions):
            print(f"{m}: {len(df)} / {len(expressions)} dev records, skipped")
            continue
        cols[m] = df["iou"]
        routed[m] = df["route"]
    table = pd.DataFrame({m: s.reindex(expressions.index) for m, s in cols.items()})
    table["relation"] = expressions["relation"]
    order = [m for m in methods.REGISTRY if m in table]
    rng = np.random.default_rng(SEED)

    rows = []
    for rel in (*RELATIONS, "ordinal+relative"):
        g = table[table["relation"].isin(rel.split("+"))]
        row = {"relation": rel, "n": len(g)}
        for m in order:
            v = g[m].dropna()
            row[m] = float(v.mean()) if len(v) == len(g) else (f"{v.mean():.3f} (n={len(v)})" if len(v) else None)
        rows.append(row)
    per_cell = []
    for (dataset, rel), g in table.reset_index().groupby(["dataset", "relation"]):
        per_cell.append({"dataset": dataset, "relation": rel, "n": len(g),
                         **{m: float(g[m].mean()) if g[m].notna().all() else None for m in order}})
    deltas = []
    ordrel = table[table["relation"].isin(["ordinal", "relative"])]
    for m in [m for m in run_methods if m in table]:
        row = {"method": m}
        for ref in ("sam3", "lvft-ordrel", "sam3sp", "final"):
            if ref != m:
                row[f"Δ vs {ref} (ord+rel)"] = _ci(ordrel[m].to_numpy(), ordrel[ref].to_numpy(), rng)
        row["routed (ord+rel)"] = float((routed[m].reindex(ordrel.index) != "sam3").mean())
        deltas.append(row)
    OUT_JSON.write_text(json.dumps({"by_relation": rows, "by_cell": per_cell, "deltas": deltas,
                                    "run_methods": run_methods, "records": {m: str(records_path(m)) for m in run_methods}},
                                   default=str))
    OUT_MD.write_text(
        "# Registered methods on dev (baseline_dev set, pooled RefCOCO/+/g)\n\n" + (__doc__.split("\n\n")[0]) + "\n\n"
        "## gIoU by relation type\n\n" + render_table(pd.DataFrame(rows, dtype=object))
        + "\n## Paired Δ on ordinal + relative (95% bootstrap)\n\n" + render_table(pd.DataFrame(deltas, dtype=object))
        + "\n## gIoU by dataset × relation\n\n" + render_table(pd.DataFrame(per_cell, dtype=object))
    )
    print(OUT_MD.read_text())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("run", "summary"))
    ap.add_argument("methods", nargs="*")
    args = ap.parse_args()
    if args.mode == "run":
        for m in args.methods:
            run(m)
    summary()


if __name__ == "__main__":
    main()
