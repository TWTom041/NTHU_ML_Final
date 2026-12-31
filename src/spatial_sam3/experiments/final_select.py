"""SPEC M4/M5: choose the final pipeline on dev (the `baseline_dev` set: 7,865 spatial + 2,000
non-spatial RefCOCO/+/g dev expressions). Every candidate is a composition of `methods.py`
classes on SAM3-Sp (`control`), so the selected one is registered as `final` unchanged.

Candidates, simplest / fastest first (the order used by the selection rule):
  sam3sp           (a)  SAM3-Sp alone: full sentence, top-1 query
  sp+rulesSp-near  (b') geometry rules over SAM3-Sp candidates for the parsed target / anchor
                        phrases, relative expressions whose relation phrase is in rules.NEAR;
                        SAM3-Sp elsewhere and when the rule is unresolved (one model)
  sp+rulesSp-rel   (c') same, every relative expression
  sp+rules-near    (b)  rules over plain-SAM3 candidates (as `rules-rel`), NEAR phrases only;
                        plain SAM3 grounds on SAM3-Sp's image encoding (identical vision weights)
  sp+rules-rel     (c)  same, every relative expression
  sp+lv-<source>   (d)  LV-ft (`dim-full-fp32head`) argmax over SAM3-Sp candidates for ordinal +
                        relative expressions, SAM3-Sp elsewhere / without candidates. Source
                        `target` = queries for the parsed target phrase (LV-ft's training
                        distribution), `sentence` = SAM3-Sp's top queries for the full sentence.
Prediction = union of the selected masks (all candidates select one mask), as in the harness.

Rules fixed before running:
  LV source  the source with the higher gIoU on the ordinal + relative rows of the 300-expression
             `lv_candidates` dev subset is candidate (d); the other is reported only.
  Selection  among candidates whose pooled dev gIoU is >= plain SAM3's (results/baseline_dev.json)
             for every relation type (absolute, ordinal, relative, non-spatial), take the best dev
             ordinal + relative gIoU; if a simpler / faster candidate (earlier in the list) is
             within SELECT_MARGIN of it, prefer the earliest such candidate.

Subcommands:
  latency  GPU. Single-stream latency of every candidate on data/latency_sample.csv (protocol
           of evaluation/latency.py) -> results/final_select_latency.json.
  eval     GPU. Per-expression records of every candidate (+ LV candidate recall / oracle),
           resumable: $ML_ROOT/runs/final_select/records.jsonl. Then `summary`. `--limit N`:
           smoke run on N images (separate records file).
  summary  CPU. -> results/final_select_dev.{json,md}.

    CPUS=8 MEM=48G TIME=600 scripts/gpu_slot uv run python -W ignore -m spatial_sam3.experiments.final_select eval
    CPUS=8 MEM=48G TIME=120 scripts/gpu_slot uv run python -W ignore -m spatial_sam3.experiments.final_select latency
"""

import argparse
import json
import platform
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image

from spatial_sam3 import methods
from spatial_sam3.data import refcoco
from spatial_sam3.evaluation import dev as dev_eval
from spatial_sam3.evaluation import latency as latency_bench
from spatial_sam3.evaluation.official import load_records
from spatial_sam3.evaluation.summary import render_table
from spatial_sam3.experiments import lv_candidates
from spatial_sam3.parser import parse
from spatial_sam3.paths import ML_ROOT, RESULTS_DIR
from spatial_sam3.rules import NEAR

SAM3SP_CKPT = "control"
LV_RUN = "dim-full-fp32head"
RELATIVE = frozenset({"relative"})
ORD_REL = frozenset({"ordinal", "relative"})
LV_SOURCES = ("target", "sentence")
CANDIDATES = ("sam3sp", "sp+rulesSp-near", "sp+rulesSp-rel", "sp+rules-near", "sp+rules-rel", "sp+lv-target", "sp+lv-sentence")
TYPES = ("absolute", "ordinal", "relative", "non-spatial")
SELECT_MARGIN = 0.005
MATCH_IOU = 0.5
BOOTSTRAP = 2000
S1_AGENT_MEDIAN_S = 163.0  # SAM3 Agent dev225, 4 concurrent sessions (LOG 2026-10-19); single-stream pending
RUN_DIR = ML_ROOT / "runs/final_select"
RECORDS = RUN_DIR / "records.jsonl"
OUT_JSON = RESULTS_DIR / "final_select_dev.json"
OUT_MD = RESULTS_DIR / "final_select_dev.md"
OUT_LATENCY = RESULTS_DIR / "final_select_latency.json"


def build_candidates() -> dict[str, methods.Method]:
    sp = methods.sam3sp_runner(SAM3SP_CKPT, "cuda")
    plain = methods.plain_sam3_runner("cuda")
    lv = methods.lv_reranker(LV_RUN)
    return {
        "sam3sp": methods.Sam3Method(sp),
        "sp+rulesSp-near": methods.RulesMethod(sp, RELATIVE, phrases=frozenset(NEAR)),
        "sp+rulesSp-rel": methods.RulesMethod(sp, RELATIVE),
        "sp+rules-near": methods.RulesMethod(sp, RELATIVE, rules_runner=plain, phrases=frozenset(NEAR)),
        "sp+rules-rel": methods.RulesMethod(sp, RELATIVE, rules_runner=plain),
        "sp+lv-target": methods.LVRerankMethod(sp, lv, ORD_REL, "target"),
        "sp+lv-sentence": methods.LVRerankMethod(sp, lv, ORD_REL, "sentence"),
    }


def dev_expressions() -> pd.DataFrame:
    dev = dev_eval.dev_expressions()
    sub = lv_candidates.eval_expressions()
    keys = set(zip(sub.loc[sub["subset"], "dataset"], sub.loc[sub["subset"], "sent_id"].astype(int)))
    dev["subset"] = [(d, int(s)) in keys for d, s in zip(dev["dataset"], dev["sent_id"])]
    return dev


def _iou(mask: torch.Tensor, gt: torch.Tensor) -> tuple[float, int, int]:
    inter, union = int((mask & gt).sum()), int((mask | gt).sum())
    return (inter / union if union else 0.0), inter, union


def evaluate_image(cands: dict[str, methods.Method], rows: pd.DataFrame) -> list[dict]:
    first = rows.iloc[0]
    h, w = int(first.height), int(first.width)
    image = Image.open(refcoco.image_path(first.file_name)).convert("RGB")
    sentences = list(rows["sentence"])
    sp = cands["sam3sp"].runner
    features = sp.encode_image(image)
    sp.encode_image = lambda _image: features  # one encoding per image shared by every candidate
    try:
        preds = {name: m.predict_batch(image, sentences) for name, m in cands.items()}
        with torch.inference_mode():
            parsed = [parse(s) for s in sentences]
            sets = {src: cands[f"sp+lv-{src}"].candidate_sets(image, features, sentences, parsed) for src in LV_SOURCES}
    finally:
        del sp.encode_image
    records = []
    for j, r in enumerate(rows.itertuples(index=False)):
        gt = torch.as_tensor(refcoco.decode_mask(r.segmentation, h, w), device=sp.device)
        p = parsed[j]
        rec = {
            "dataset": r.dataset,
            "sent_id": int(r.sent_id),
            "image_id": int(r.image_id),
            "relation": r.relation,
            "subset": bool(r.subset),
            "relation_phrase": p.relation_phrase,
            "near": p.relation_phrase in NEAR,
        }
        for name in cands:
            pred = preds[name][j]
            rec[f"{name}:iou"], rec[f"{name}:inter"], rec[f"{name}:union"] = _iou(pred.union(), gt)
            rec[f"{name}:route"] = pred.route
        for src in LV_SOURCES:
            cand_set = sets[src][j]
            ious = [] if cand_set is None else [_iou(m, gt)[0] for m in cand_set[1]]
            rec[f"lv-{src}:n_cands"] = len(ious)
            rec[f"lv-{src}:recall"] = bool(ious) and max(ious) >= MATCH_IOU
            rec[f"lv-{src}:oracle"] = max(ious + [rec["sam3sp:iou"]])  # best candidate or the SAM3-Sp fallback
        records.append(rec)
    return records


def run_eval(limit: int | None = None) -> None:
    """`limit`: smoke run on the first `limit` images into a separate records file, no summary."""
    expressions = dev_expressions()
    if limit:
        expressions = expressions[expressions["image_id"].isin(sorted(expressions["image_id"].unique())[:limit])]
    path = RUN_DIR / ("smoke_records.jsonl" if limit else RECORDS.name)
    expected = expressions.groupby("image_id").size()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    records = load_records(path, expected)
    done = {r["image_id"] for r in records}
    if records:
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
    groups = [(i, rows) for i, rows in expressions.groupby("image_id") if i not in done]
    print(f"{len(expressions)} expressions, {len(done)} images done, {len(groups)} to go", flush=True)
    cands = build_candidates()
    with open(path, "a") as f:
        for k, (_, rows) in enumerate(groups):
            f.write("".join(json.dumps(r) + "\n" for r in evaluate_image(cands, rows)))
            f.flush()
            if k % 100 == 0:
                print(f"  {k}/{len(groups)} images", flush=True)
    if limit:
        df = pd.DataFrame(load_records(path, expected))
        print(df[[c for c in df if c.endswith(":iou") or c.endswith(":n_cands")]].mean().round(4).to_string())
        return
    summarize()


def run_latency() -> None:
    sample = latency_bench.load_sample()
    paths = [refcoco.image_path(f) for f in sample["file_name"]]
    cands = build_candidates()
    out = {
        "protocol": "evaluation/latency.py: single stream, image path to host mask, model load excluded, "
        f"{latency_bench.WARMUP} warmup expressions per candidate, CUDA-synchronized stages; all candidates in one process",
        "sample": "data/latency_sample.csv",
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        "host": platform.node(),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "candidates": {},
    }
    for name, method in cands.items():
        for path, sentence in list(zip(paths, sample["sentence"]))[: latency_bench.WARMUP]:
            latency_bench.time_one(method, path, sentence)
        rows = []
        for r, path in zip(sample.itertuples(index=False), paths):
            total, stages, route = latency_bench.time_one(method, path, r.sentence)
            rows.append({"relation": r.relation, "route": route, "total": total, **stages})
        df = pd.DataFrame(rows)
        stage_cols = [c for c in methods.STAGES if c in df]
        df[stage_cols] = df[stage_cols].fillna(0.0)
        out["candidates"][name] = {
            "n": len(df),
            "total": latency_bench._stats(df["total"]),
            "stage_means": {c: float(df[c].mean()) for c in stage_cols},
            "by_relation": {rel: {"n": len(g), **latency_bench._stats(g["total"])} for rel, g in df.groupby("relation")},
            "by_route": {rt: {"n": len(g), **latency_bench._stats(g["total"])} for rt, g in df.groupby("route")},
        }
        print(f"{name}: median {1000 * df['total'].median():.1f} ms", flush=True)
    OUT_LATENCY.write_text(json.dumps(out, indent=1))
    if OUT_JSON.exists() or RECORDS.exists():
        summarize()


# ---------------------------------------------------------------- summary (CPU)


def _boot(d: np.ndarray, rng) -> tuple[float, float, float]:
    boots = d[rng.integers(len(d), size=(BOOTSTRAP, len(d)))].mean(1)
    return float(d.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def _ci(t: tuple[float, float, float]) -> str:
    return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


def load_dev() -> pd.DataFrame:
    expressions = dev_expressions()
    recs = load_records(RECORDS, expressions.groupby("image_id").size())
    df = pd.DataFrame(recs)
    if len(df) != len(expressions):
        raise SystemExit(f"{len(df)} / {len(expressions)} dev expressions evaluated; run `eval` first")
    base = pd.DataFrame(json.loads((RESULTS_DIR / "baseline_dev.json").read_text()))
    base = base[["dataset", "sent_id", "iou_top", "inter", "union"]].rename(
        columns={"iou_top": "sam3:iou", "inter": "sam3:inter", "union": "sam3:union"}
    )
    df = df.merge(base, on=["dataset", "sent_id"], how="left", validate="one_to_one")
    assert df["sam3:iou"].notna().all(), "baseline_dev.json misses dev expressions"
    return df


def _groups(df: pd.DataFrame) -> list[tuple[str, str, pd.DataFrame]]:
    """(dataset, relation) label pairs: every dataset x type cell, then pooled types and unions."""
    out = [(d, rel, g) for (d, rel), g in df.groupby(["dataset", "relation"])]
    out += [("all", rel, df[df["relation"] == rel]) for rel in TYPES]
    out += [("all", "ordinal+relative", df[df["relation"].isin(ORD_REL)])]
    out += [("all", "spatial", df[df["relation"] != "non-spatial"]), ("all", "all", df)]
    return out


def summarize() -> None:
    df = load_dev()
    rng = np.random.default_rng(0)
    ordrel = df["relation"].isin(ORD_REL)
    sub = df[df["subset"] & ordrel]
    lv_check = {src: float(sub[f"sp+lv-{src}:iou"].mean()) for src in LV_SOURCES}
    lv_source = max(LV_SOURCES, key=lambda s: lv_check[s])
    pool = [c for c in CANDIDATES if not c.startswith("sp+lv-")] + [f"sp+lv-{lv_source}"]

    # cell table: every candidate (incl. the LV source not chosen) + plain SAM3
    names = ["sam3", *CANDIDATES]
    cells = []
    for dataset, rel, g in _groups(df):
        for name in names:
            iou = g[f"{name}:iou"].to_numpy()
            row = {"dataset": dataset, "relation": rel, "method": name, "n": len(g),
                   "gIoU": float(iou.mean()), "cIoU": float(g[f"{name}:inter"].sum() / max(g[f"{name}:union"].sum(), 1)),
                   "Acc@0.5": float((iou >= MATCH_IOU).mean())}
            for ref in ("sam3", "sam3sp"):
                row[f"Δ vs {ref}"] = list(_boot(iou - g[f"{ref}:iou"].to_numpy(), rng)) if name != ref else None
            row["routed"] = float((g[f"{name}:route"] != "sam3").mean()) if name != "sam3" else None
            cells.append(row)
    cells_df = pd.DataFrame(cells)

    def pooled(name: str, rel: str) -> float:
        return float(cells_df[(cells_df["dataset"] == "all") & (cells_df["relation"] == rel) & (cells_df["method"] == name)]["gIoU"].iloc[0])

    eligible = {c: all(pooled(c, t) >= pooled("sam3", t) for t in TYPES) for c in pool}
    score = {c: pooled(c, "ordinal+relative") for c in pool}
    best = max((c for c in pool if eligible[c]), key=lambda c: score[c])
    selected = next(c for c in pool if eligible[c] and score[c] >= score[best] - SELECT_MARGIN)

    lat = json.loads(OUT_LATENCY.read_text()) if OUT_LATENCY.exists() else None
    lat_c = lat["candidates"] if lat else {}
    diag = {}
    for src in LV_SOURCES:
        g = df[ordrel]
        diag[src] = {"n": int(len(g)), "mean candidates": float(g[f"lv-{src}:n_cands"].mean()),
                     "no candidate": float((g[f"lv-{src}:n_cands"] == 0).mean()),
                     "candidate recall": float(g[f"lv-{src}:recall"].mean()),
                     "oracle gIoU (with SAM3-Sp fallback)": float(g[f"lv-{src}:oracle"].mean()),
                     "LV gIoU": float(g[f"sp+lv-{src}:iou"].mean())}
    sp_ref = pd.DataFrame(json.loads((RESULTS_DIR / "sam3sp_control.json").read_text())["records"])
    chk = df.merge(sp_ref[["dataset", "sent_id", "iou_top"]], on=["dataset", "sent_id"])
    sp_check = {"n": int(len(chk)), "max |Δ IoU| vs sam3sp_control.json": float((chk["sam3sp:iou"] - chk["iou_top"]).abs().max()),
                "share |Δ| > 0.01": float(((chk["sam3sp:iou"] - chk["iou_top"]).abs() > 0.01).mean()),
                "gIoU here / there": [float(chk["sam3sp:iou"].mean()), float(chk["iou_top"].mean())]}
    near_rel = df[(df["relation"] == "relative")]
    routing = {"relative expressions": int(len(near_rel)), "with a NEAR relation phrase": int(near_rel["near"].sum()),
               "relation phrases (top 15)": near_rel["relation_phrase"].value_counts().head(15).to_dict()}

    result = {
        "config": {
            "expressions": "evaluation.dev.dev_expressions() (7,865 spatial + 2,000 non-spatial RefCOCO/+/g dev)",
            "sam3sp_checkpoint": SAM3SP_CKPT, "lv_run": LV_RUN, "near_phrases": sorted(NEAR),
            "lv_sentence_source": {"min_score": methods.LV_SENTENCE_MIN_SCORE, "max": methods.LV_SENTENCE_MAX},
            "prediction": "union of selected masks (one mask per candidate); fp16", "bootstrap": f"paired over expressions, {BOOTSTRAP} resamples, seed 0",
            "records": str(RECORDS), "candidate_order": list(CANDIDATES), "select_margin": SELECT_MARGIN,
        },
        "lv_source_check": {"subset n (ordinal+relative)": int(len(sub)), "gIoU": lv_check, "chosen": lv_source},
        "selection": {"pool": pool, "ord+rel gIoU": score, "no type below SAM3": eligible, "best": best, "selected": selected},
        "lv_diagnostics": diag, "sam3sp_consistency": sp_check, "routing": routing,
        "latency": lat, "cells": cells,
        "records": df[["dataset", "sent_id", "relation", "near"] + [f"{n}:iou" for n in CANDIDATES]].round(4).to_dict(orient="list"),
    }
    OUT_JSON.write_text(json.dumps(result))
    OUT_MD.write_text(to_markdown(result, cells_df, pool, lat_c))
    print(OUT_MD.read_text())


def to_markdown(res: dict, cells: pd.DataFrame, pool: list[str], lat_c: dict) -> str:
    sel = res["selection"]
    lines = [
        "# Final pipeline selection on dev (SPEC M4 / M5)",
        "",
        "Generated by `python -m spatial_sam3.experiments.final_select summary`. Dev = `baseline_dev` expressions "
        "(RefCOCO/+/g train-split images held out as dev; 7,865 spatial + 2,000 non-spatial). Prediction = union of the "
        "selected masks (one mask for every candidate), fp16. Δ = paired mean IoU difference with a 95% bootstrap "
        f"interval over expressions ({BOOTSTRAP} resamples, seed 0). Plain SAM3 = `results/baseline_dev.json`.",
        "",
        "Rules stated before running: (1) LV candidate source = higher gIoU on the ordinal + relative rows of the "
        "300-expression `lv_candidates` subset; (2) among candidates with no relation type (pooled absolute / ordinal / "
        "relative / non-spatial) below plain SAM3, take the best ordinal + relative gIoU, but prefer the earliest "
        f"(simplest / fastest) candidate within {SELECT_MARGIN} of it. Order: {', '.join(res['config']['candidate_order'])}.",
        "",
        "## Decision",
        "",
        f"- LV source check (n = {res['lv_source_check']['subset n (ordinal+relative)']}): "
        + ", ".join(f"{k} {v:.3f}" for k, v in res["lv_source_check"]["gIoU"].items())
        + f" → **{res['lv_source_check']['chosen']}** is candidate (d).",
        f"- Best eligible ord+rel gIoU: `{sel['best']}` ({sel['ord+rel gIoU'][sel['best']]:.4f}). "
        f"**Selected: `{sel['selected']}`** ({sel['ord+rel gIoU'][sel['selected']]:.4f}).",
        "- Not eligible (a relation type below SAM3): "
        + (", ".join(c for c, ok in sel["no type below SAM3"].items() if not ok) or "none"),
        "",
        "## Pooled dev results",
        "",
    ]
    rows = []
    for name in ["sam3", *res["config"]["candidate_order"]]:
        def cell(rel: str, col: str):
            return cells[(cells["dataset"] == "all") & (cells["relation"] == rel) & (cells["method"] == name)][col].iloc[0]

        row = {"method": name + (" ✓" if name == sel["selected"] else "") + ("" if name == "sam3" or name in pool else " (not in pool)")}
        row["ord+rel gIoU"] = cell("ordinal+relative", "gIoU")
        row["ord+rel Acc@0.5"] = cell("ordinal+relative", "Acc@0.5")
        row["Δ ord+rel vs SAM3"] = _ci(cell("ordinal+relative", "Δ vs sam3")) if name != "sam3" else ""
        row["Δ ord+rel vs sam3sp"] = _ci(cell("ordinal+relative", "Δ vs sam3sp")) if name not in ("sam3", "sam3sp") else ""
        for t in TYPES:
            row[f"{t} gIoU"] = cell(t, "gIoU")
        row["all spatial gIoU"] = cell("spatial", "gIoU")
        row["routed (ord+rel)"] = cell("ordinal+relative", "routed") if name != "sam3" else None
        lc = lat_c.get(name)
        row["latency median (ms)"] = 1000 * lc["total"]["median"] if lc else None
        row["latency p90 (ms)"] = 1000 * lc["total"]["p90"] if lc else None
        rows.append(row)
    lines += [render_table(pd.DataFrame(rows)), ""]
    if lat_c:
        bound = 1000 * S1_AGENT_MEDIAN_S / 5
        lines += [f"Latency: `results/final_select_latency.json` (single stream, 300-expression `data/latency_sample.csv`, "
                  f"{res['latency']['gpu']}). S1 bound vs the Agent's 163 s median (4 concurrent sessions; single-stream "
                  f"timing pending): ≤ {bound:.0f} ms.", ""]
    else:
        lines += ["Latency: not measured yet (`final_select latency`).", ""]
    lines += ["## Per dataset × relation type (gIoU / Acc@0.5; Δ gIoU with 95% CI)", ""]
    det = []
    for (dataset, rel), g in cells.groupby(["dataset", "relation"], sort=False):
        for _, r in g.iterrows():
            det.append({"dataset": dataset, "relation": rel, "method": r["method"], "n": int(r["n"]), "gIoU": r["gIoU"],
                        "Acc@0.5": r["Acc@0.5"], "Δ vs SAM3": _ci(r["Δ vs sam3"]) if r["Δ vs sam3"] else "",
                        "Δ vs sam3sp": _ci(r["Δ vs sam3sp"]) if r["Δ vs sam3sp"] else ""})
    lines += [render_table(pd.DataFrame(det)), ""]
    lines += ["## LV candidate sources (ordinal + relative)", "", render_table(pd.DataFrame(res["lv_diagnostics"]).T.reset_index(names="source")), ""]
    lines += ["## Checks", "", f"- SAM3-Sp records vs `results/sam3sp_control.json` (training-script dev eval): {res['sam3sp_consistency']}",
              f"- Routing: {res['routing']}", ""]
    if lat_c:
        lat_rows = [{"method": n, "median (ms)": 1000 * v["total"]["median"], "mean (ms)": 1000 * v["total"]["mean"],
                     "p90 (ms)": 1000 * v["total"]["p90"],
                     **{f"{s} mean (ms)": 1000 * m for s, m in v["stage_means"].items()}} for n, v in lat_c.items()]
        lines += ["## Latency per stage (single stream)", "", render_table(pd.DataFrame(lat_rows)), ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("eval", "latency", "summary"))
    ap.add_argument("--limit", type=int, help="eval: smoke run on the first N dev images (separate records file)")
    args = ap.parse_args()
    if args.command == "eval":
        run_eval(args.limit)
    else:
        {"latency": run_latency, "summary": summarize}[args.command]()


if __name__ == "__main__":
    main()
