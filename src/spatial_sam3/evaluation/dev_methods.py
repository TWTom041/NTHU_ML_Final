"""Registered methods on the dev set (`baseline_dev`: 7,865 spatial + 2,000 non-spatial
RefCOCO/+/g dev expressions; tuning and selection data), compared with the dev records of the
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
from spatial_sam3.evaluation.dev import dev_expressions
from spatial_sam3.evaluation.summary import render_table
from spatial_sam3.paths import ML_ROOT, RESULTS_DIR

RUNS_DIR = ML_ROOT / "runs/dev_methods"
OUT_JSON, OUT_MD = RESULTS_DIR / "dev_methods.json", RESULTS_DIR / "dev_methods.md"
RELATIONS = ("absolute", "ordinal", "relative", "non-spatial")
KEY = ["dataset", "sent_id"]
N_BOOT, SEED = 2000, 0


def records_path(method: str):
    return RUNS_DIR / method / "records.jsonl"


def run(method_name: str) -> None:
    expressions = dev_expressions()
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


def agent_dev_gap(table: pd.DataFrame, method: str) -> dict:
    """Dev gap closure G on the ordinal + relative rows of the SAM3 Agent dev225 run, computed exactly as
    experiments/lv_ft_dev.gap_closure (Agent row order, bootstrap seed 0, 2,000 resamples, resamples
    with Agent − SAM3 <= 0.01 dropped), so routers evaluated there and here are comparable."""
    agent = pd.DataFrame(json.loads((RESULTS_DIR / "agent_dev_dev225.json").read_text())["records"])
    agent = agent[agent["relation"].isin(["ordinal", "relative"])].set_index(KEY)
    keys = [k for k in agent.index if k in table.index]
    ours, sam3 = table.loc[keys, method].to_numpy(), table.loc[keys, "sam3"].to_numpy()
    ag = agent.loc[keys, "iou"].to_numpy()
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(keys), len(keys))
        den = ag[i].mean() - sam3[i].mean()
        if den > 0.01:
            boot.append((ours[i].mean() - sam3[i].mean()) / den)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"n": len(keys), "method gIoU": float(ours.mean()), "SAM3 gIoU": float(sam3.mean()),
            "Agent gIoU": float(ag.mean()), "G": float((ours.mean() - sam3.mean()) / (ag.mean() - sam3.mean())),
            "G 95% CI": [float(lo), float(hi)]}


def agent_rows_by_relation(table: pd.DataFrame, methods_: list[str]) -> list[dict]:
    """gIoU per relation type on all 225 Agent dev rows (methods with full coverage there)."""
    agent = pd.DataFrame(json.loads((RESULTS_DIR / "agent_dev_dev225.json").read_text())["records"]).set_index(KEY)
    sub = table.loc[[k for k in agent.index if k in table.index]].assign(agent=agent["iou"])
    rows = []
    for rel in ("absolute", "ordinal", "relative", "ordinal+relative"):
        g = sub[sub["relation"].isin(rel.split("+"))]
        rows.append({"relation": rel, "n": len(g), "sam3-agent": float(g["agent"].mean()),
                     **{m: float(g[m].mean()) if g[m].notna().all() else None for m in methods_}})
    return rows


def summary() -> None:
    expressions = dev_expressions().set_index(KEY)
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
    # Target: dev G (Agent dev225 ord+rel rows) for every method covering those rows, and relation-type check.
    agent_keys = pd.DataFrame(json.loads((RESULTS_DIR / "agent_dev_dev225.json").read_text())["records"]).set_index(KEY).index
    covered = [m for m in order if m != "sam3" and table.loc[[k for k in agent_keys if k in table.index]].query(
        "relation in ['ordinal', 'relative']")[m].notna().all()]
    gaps = {m: agent_dev_gap(table, m) for m in covered}
    pooled = {r["relation"]: r for r in rows}
    ag4 = []
    for m, g in gaps.items():
        below = [rel for rel in ("absolute", "ordinal", "relative")
                 if isinstance(pooled[rel][m], float) and pooled[rel][m] < pooled[rel]["sam3"]]
        ag4.append({"method": m, "n": g["n"], "gIoU (ours / SAM3 / Agent)":
                    f"{g['method gIoU']:.3f} / {g['SAM3 gIoU']:.3f} / {g['Agent gIoU']:.3f}",
                    "dev G [95% CI]": f"{g['G']:.2f} [{g['G 95% CI'][0]:.2f}, {g['G 95% CI'][1]:.2f}]",
                    "relation types below SAM3 (full dev)": ", ".join(below) or "none",
                    "target met": "PASS" if g["G"] >= 0.70 and not below else "FAIL"})
    on_agent_rows = agent_rows_by_relation(table, order)
    OUT_JSON.write_text(json.dumps({"by_relation": rows, "by_cell": per_cell, "deltas": deltas,
                                    "agent_dev_gap": gaps, "agent_rows_by_relation": on_agent_rows,
                                    "run_methods": run_methods, "records": {m: str(records_path(m)) for m in run_methods}},
                                   default=str))
    OUT_MD.write_text(
        "# Registered methods on dev (baseline_dev set, pooled RefCOCO/+/g)\n\n" + (__doc__.split("\n\n")[0]) + "\n\n"
        "## gIoU by relation type\n\n" + render_table(pd.DataFrame(rows, dtype=object))
        + "\n## Paired Δ on ordinal + relative (95% bootstrap)\n\n" + render_table(pd.DataFrame(deltas, dtype=object))
        + "\n## Dev gap closure G on the SAM3 Agent dev225 ordinal + relative rows (as experiments/lv_ft_dev.gap_closure)\n\n"
        "Target: dev G ≥ 0.70 and no relation type (pooled full dev: absolute / ordinal / relative) below SAM3. "
        "lv-zs / lvft-ordrel / laya-text-ft absolute = the 1,000-expression dev sample of their runs.\n\n"
        + render_table(pd.DataFrame(ag4, dtype=object))
        + "\n### gIoU per relation type on the 225 Agent dev rows\n\n" + render_table(pd.DataFrame(on_agent_rows, dtype=object))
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
