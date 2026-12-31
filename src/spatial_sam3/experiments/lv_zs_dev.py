"""LV-zs stage 3: select the argmax-P(true) candidate and compare with plain SAM3 and rules on dev.

Inputs: $ML_ROOT/lv/dev/candidates.jsonl (stage 1, `lv_candidates`), scores_<variant>_fp16.jsonl
(stage 2, reranker/lv_score.py), results/baseline_dev.json (plain SAM3 top-1), results/rules_dev.json.
Expressions without candidates fall back to plain SAM3's top-1. The variant is chosen on the
300-expression subset (higher LV-zs gIoU; ties -> first in VARIANTS); the full table uses it.

Methods per expression (all on the same expressions, joined on (dataset, sent_id)):
  SAM3        plain SAM3, full sentence, top-1 query
  rules       parser + geometry rules; unresolved -> SAM3 (the `rules` row of rules_dev)
  LV-zs       argmax P(true) over candidates; none -> SAM3
  top-score   highest SAM3 score among the same candidates (diagnostic); none -> SAM3
  random      expected IoU of a uniformly random candidate (diagnostic); none -> SAM3
  oracle      best candidate (diagnostic ceiling); none -> SAM3

    CPUS=4 MEM=16G TIME=30 scripts/art2 uv run python -m spatial_sam3.experiments.lv_zs_dev
"""

import argparse
import json

import numpy as np
import pandas as pd

from spatial_sam3.experiments.lv_candidates import DEV_DIR as LV_DIR
from spatial_sam3.experiments.lv_candidates import VARIANTS
from spatial_sam3.paths import RESULTS_DIR

AMP = "fp16"
OUT_JSON = RESULTS_DIR / "lv_zs_dev.json"
OUT_MD = RESULTS_DIR / "lv_zs_dev.md"
MAIN = ("SAM3", "rules", "LV-zs")
DIAG = ("top-score", "random", "oracle")


def read_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def per_expression(records: list[dict], scores: dict, base: pd.DataFrame, rules: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in records:
        key = (r["dataset"], r["sent_id"])
        b, ru = base.loc[key], rules.loc[key]
        sam3 = (b["iou_top"], b["inter"], b["union"])
        row = {"dataset": r["dataset"], "sent_id": r["sent_id"], "relation": r["relation"], "subset": r["subset"],
               "n_candidates": len(r["candidates"]), "SAM3": sam3,
               "rules": (ru["iou"], ru["inter"], ru["union"]) if ru["resolved"] else sam3}
        cands = r["candidates"]
        if cands:
            s = {x["k"]: x for x in scores[key]["scores"]}
            pick = max(cands, key=lambda c: (s[c["k"]]["p_true"], s[c["k"]]["margin"]))
            best = max(cands, key=lambda c: c["iou"])
            ious = np.array([c["iou"] for c in cands])
            # within-expression ranking: (correct, wrong) candidate pairs where P(true) ranks the correct one higher
            lv = np.array([s[c["k"]]["margin"] for c in cands])
            pos, neg = lv[ious >= 0.5], lv[ious < 0.5]
            wins = float((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum())
            row.update(
                {
                    "LV-zs": (pick["iou"], pick["inter"], pick["union"]),
                    "top-score": (cands[0]["iou"], cands[0]["inter"], cands[0]["union"]),
                    "random": (float(ious.mean()), float(np.mean([c["inter"] for c in cands])),
                               float(np.mean([c["union"] for c in cands]))),
                    "random_acc": float((ious >= 0.5).mean()),
                    "oracle": (best["iou"], best["inter"], best["union"]),
                    "recall": bool(ious.max() >= 0.5),
                    "lv_pick": pick["k"],
                    "lv_p_true": s[pick["k"]]["p_true"],
                    "auc_wins": wins,
                    "auc_pairs": len(pos) * len(neg),
                }
            )
        else:
            row.update({m: sam3 for m in ("LV-zs",) + DIAG})
            row.update(random_acc=float(sam3[0] >= 0.5), recall=False, lv_pick=None, lv_p_true=None, auc_wins=0.0, auc_pairs=0)
        rows.append(row)
    return pd.DataFrame(rows)


def metrics(g: pd.DataFrame) -> dict:
    out = {"n": len(g), "candidate recall": float(g["recall"].mean()), ">=2 candidates": float((g["n_candidates"] >= 2).mean()),
           "no candidates": float((g["n_candidates"] == 0).mean())}
    for m in MAIN + DIAG:
        iou = g[m].map(lambda t: t[0])
        out[f"{m} gIoU"] = float(iou.mean())
        out[f"{m} cIoU"] = float(g[m].map(lambda t: t[1]).sum() / max(g[m].map(lambda t: t[2]).sum(), 1))
        out[f"{m} Acc@0.5"] = float(g["random_acc"].mean()) if m == "random" else float((iou >= 0.5).mean())
    rec = g[g["recall"]]
    for m in ("LV-zs", "top-score", "oracle"):
        out[f"{m} selection acc"] = float((rec[m].map(lambda t: t[0]) >= 0.5).mean()) if len(rec) else float("nan")
    out["random selection acc"] = float(rec["random_acc"].mean()) if len(rec) else float("nan")
    # P(true) ranking AUC within candidate sets (0.5 = chance), over all (correct, wrong) pairs
    out["LV-zs pairwise AUC"] = float(g["auc_wins"].sum() / g["auc_pairs"].sum()) if g["auc_pairs"].sum() else float("nan")
    return out


def groups(df: pd.DataFrame) -> list[tuple[str, str, pd.DataFrame]]:
    out = [(d, r, g) for (d, r), g in df.groupby(["dataset", "relation"])]
    for rel in ("ordinal", "relative"):
        out.append(("all", rel, df[df["relation"] == rel]))
    out.append(("all", "ordinal+relative", df[df["relation"].isin(["ordinal", "relative"])]))
    out.append(("all", "absolute (1k sample)", df[df["relation"] == "absolute"]))
    out.append(("all", "all", df))
    return out


def latency(scores: dict) -> dict:
    sec = [s["seconds"] for v in scores.values() for s in v["scores"] if not s["warmup"]]
    per_expr = [sum(s["seconds"] for s in v["scores"]) for v in scores.values()]
    return {"gpu": sorted({v["gpu"] for v in scores.values()}), "amp": AMP, "n_candidate_calls": len(sec),
            "mean_s_per_candidate": float(np.mean(sec)), "median_s_per_candidate": float(np.median(sec)),
            "p90_s_per_candidate": float(np.percentile(sec, 90)),
            "mean_s_per_expression_with_candidates": float(np.mean(per_expr)),
            "median_s_per_expression_with_candidates": float(np.median(per_expr)),
            "truncated": sum(s["truncated"] for v in scores.values() for s in v["scores"])}


def fmt(x: float) -> str:
    return f"{x:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--choose", action="store_true", help="print the variant chosen on the subset and exit")
    args = ap.parse_args()
    records = read_jsonl(LV_DIR / "candidates.jsonl")
    base = pd.DataFrame(json.loads((RESULTS_DIR / "baseline_dev.json").read_text())).set_index(["dataset", "sent_id"])
    rules = pd.DataFrame(json.loads((RESULTS_DIR / "rules_dev.json").read_text())["records"]).set_index(["dataset", "sent_id"])
    subset = [r for r in records if r["subset"]]

    selection = {}
    for variant in VARIANTS:
        path = LV_DIR / f"scores_{variant}_{AMP}.jsonl"
        scores = {(s["dataset"], s["sent_id"]): s for s in read_jsonl(path)} if path.exists() else {}
        if all((r["dataset"], r["sent_id"]) in scores for r in subset if r["candidates"]):
            df = per_expression(subset, scores, base, rules)
            selection[variant] = {"metrics": metrics(df), "latency": latency({k: scores[k] for k in df.set_index(["dataset", "sent_id"]).index if k in scores}),
                                  "by_relation": {rel: metrics(g) for rel, g in df.groupby("relation")}}
    if set(selection) != set(VARIANTS):
        raise SystemExit(f"variants not fully scored on the subset: {sorted(set(VARIANTS) - set(selection))} "
                         "(reranker/lv_score.py --subset)")
    chosen = max(selection, key=lambda v: (selection[v]["metrics"]["LV-zs gIoU"], -VARIANTS.index(v)))
    if args.choose:
        print(chosen)
        return

    scores = {(s["dataset"], s["sent_id"]): s for s in read_jsonl(LV_DIR / f"scores_{chosen}_{AMP}.jsonl")}
    missing = [r for r in records if r["candidates"] and (r["dataset"], r["sent_id"]) not in scores]
    if missing:
        raise SystemExit(f"{len(missing)} expressions not scored with {chosen}: reranker/lv_score.py --variant {chosen}")
    df = per_expression(records, scores, base, rules)
    summary = [{"dataset": d, "relation": r, **metrics(g)} for d, r, g in groups(df)]
    lat = latency(scores)

    OUT_JSON.write_text(json.dumps({
        "chosen_variant": chosen, "amp": AMP, "variant_selection": selection, "summary": summary, "latency": lat,
        "records": df.assign(**{m: df[m].map(list) for m in MAIN + DIAG}).to_dict(orient="records"),
    }, default=lambda o: o.item() if hasattr(o, "item") else None))

    lines = ["# LV-zs (Laya Vision zero-shot reranker) vs plain SAM3 vs rules — dev", ""]
    lines += [f"Chosen variant: **{chosen}** (higher LV-zs gIoU on the 300-expression subset). fp16 autocast, "
              f"GPU {', '.join(lat['gpu'])}. Expressions without candidates fall back to plain SAM3 top-1.", ""]
    lines += ["## Variant selection (300-expression dev subset, seed 0)", ""]
    lines += ["| variant | n | LV-zs gIoU | LV-zs Acc@0.5 | LV-zs sel. acc | LV-zs pairwise AUC | SAM3 gIoU | rules gIoU | top-score gIoU | random gIoU | oracle gIoU | ms / candidate |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for v, s in selection.items():
        m = s["metrics"]
        lines.append(f"| {v} | {m['n']} | {fmt(m['LV-zs gIoU'])} | {fmt(m['LV-zs Acc@0.5'])} | {fmt(m['LV-zs selection acc'])} | "
                     f"{fmt(m['LV-zs pairwise AUC'])} | {fmt(m['SAM3 gIoU'])} | {fmt(m['rules gIoU'])} | {fmt(m['top-score gIoU'])} | "
                     f"{fmt(m['random gIoU'])} | {fmt(m['oracle gIoU'])} | {1000 * s['latency']['median_s_per_candidate']:.0f} |")
    lines += ["", "Per relation on the subset (LV-zs gIoU):", "", "| variant | " + " | ".join(sorted(next(iter(selection.values()))["by_relation"])) + " |",
              "|---|" + "---:|" * len(next(iter(selection.values()))["by_relation"])]
    for v, s in selection.items():
        lines.append(f"| {v} | " + " | ".join(f"{fmt(g['LV-zs gIoU'])} (n={g['n']})" for _, g in sorted(s["by_relation"].items())) + " |")
    lines += ["", f"## Full dev comparison ({chosen})", "",
              "gIoU / Acc@0.5 per method. Diagnostics: candidate recall (any candidate IoU ≥ 0.5), oracle gIoU, selection accuracy "
              "(among expressions with recall, selected IoU ≥ 0.5) for LV-zs, SAM3 top-score candidate, and a uniformly random candidate, "
              "and LV-zs pairwise AUC (fraction of (correct, wrong) candidate pairs of one expression ranked correctly by P(true); 0.5 = chance).", "",
              "| dataset | relation | n | SAM3 | rules | LV-zs | Δ LV-zs − SAM3 | cand. recall | oracle gIoU | sel. acc LV-zs / top-score / random | LV-zs AUC | ≥ 2 cand. |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in summary:
        lines.append(
            f"| {s['dataset']} | {s['relation']} | {s['n']} | {fmt(s['SAM3 gIoU'])} / {fmt(s['SAM3 Acc@0.5'])} | "
            f"{fmt(s['rules gIoU'])} / {fmt(s['rules Acc@0.5'])} | {fmt(s['LV-zs gIoU'])} / {fmt(s['LV-zs Acc@0.5'])} | "
            f"{s['LV-zs gIoU'] - s['SAM3 gIoU']:+.3f} | {fmt(s['candidate recall'])} | {fmt(s['oracle gIoU'])} | "
            f"{fmt(s['LV-zs selection acc'])} / {fmt(s['top-score selection acc'])} / {fmt(s['random selection acc'])} | "
            f"{fmt(s['LV-zs pairwise AUC'])} | {fmt(s['>=2 candidates'])} |"
        )
    total = summary[-1]
    gate = total["LV-zs selection acc"] > total["top-score selection acc"] and total["LV-zs selection acc"] > total["random selection acc"]
    lines += ["", f"Target (LV-zs selection accuracy above SAM3 top-score and random-candidate selection, all {total['n']} expressions): "
              f"{fmt(total['LV-zs selection acc'])} vs {fmt(total['top-score selection acc'])} / {fmt(total['random selection acc'])} → "
              f"**{'PASS' if gate else 'FAIL'}**."]
    lines += ["", "## Laya Vision latency (stage 2, per `predict` call incl. preprocessing, warm)", "",
              "| GPU | precision | candidate calls | mean ms / candidate | median | p90 | mean s / expression (with candidates) |",
              "|---|---|---:|---:|---:|---:|---:|",
              f"| {', '.join(lat['gpu'])} | {AMP} autocast | {lat['n_candidate_calls']} | {1000 * lat['mean_s_per_candidate']:.1f} | "
              f"{1000 * lat['median_s_per_candidate']:.1f} | {1000 * lat['p90_s_per_candidate']:.1f} | "
              f"{lat['mean_s_per_expression_with_candidates']:.3f} |", ""]
    OUT_MD.write_text("\n".join(lines))
    print(OUT_MD.read_text())


if __name__ == "__main__":
    main()
