"""LV-ft stage 3: argmax-P(true) selection with the fine-tuned reranker, vs SAM3, rules, LV-zs (dev).

Same expressions, candidates, fallback and joins as `lv_zs_dev` (4,217 dev expressions). Inputs:
$ML_ROOT/lv/dev/scores_ft-<run>_fp16.jsonl (reranker/lv_score.py --run <run>), scores_dim_fp16.jsonl
(LV-zs), results/lv_ft_train_<run>.json (training/held-out metrics), results/agent_dev_dev225.json.

Methods: SAM3, rules, LV-zs, LV-ft (LV-ft on every expression), and two routers: `LV-ft rel`
(LV-ft on relative expressions, SAM3 elsewhere) and `LV-ft ord+rel` (LV-ft on ordinal + relative).
A-G4 (SPEC 5.1): dev G >= 0.70 for the hybrid and no relation type below SAM3. G uses the SAM3 Agent
dev run (results/agent_dev_dev225.json) on its overlap with these expressions.
`--compare` adds the 300-expression subset table for short variant-comparison runs.
Writes results/lv_ft_dev_<run>.{json,md}.

    CPUS=4 MEM=16G TIME=30 scripts/art2 uv run python -m spatial_sam3.experiments.lv_ft_dev --run dim-full \
        --compare dim-short outline-short
"""

import argparse
import json

import numpy as np
import pandas as pd

from spatial_sam3.experiments.lv_zs_dev import AMP, LV_DIR, fmt, groups, latency, per_expression, read_jsonl
from spatial_sam3.paths import RESULTS_DIR

ROUTERS = {"LV-ft rel": ("relative",), "LV-ft ord+rel": ("ordinal", "relative")}
METHODS = ("SAM3", "rules", "LV-zs", "LV-ft") + tuple(ROUTERS)


def scores_file(tag: str) -> dict:
    return {(s["dataset"], s["sent_id"]): s for s in read_jsonl(LV_DIR / f"scores_{tag}_{AMP}.jsonl")}


def combined(records, zs, ft, base, rules) -> pd.DataFrame:
    a = per_expression(records, zs, base, rules)
    b = per_expression(records, ft, base, rules)
    df = a[["dataset", "sent_id", "relation", "subset", "n_candidates", "SAM3", "rules", "LV-zs", "top-score", "random",
            "random_acc", "oracle", "recall"]].copy()
    df["LV-ft"] = b["LV-zs"]
    df["auc_zs"], df["auc_ft"], df["auc_pairs"] = a["auc_wins"], b["auc_wins"], a["auc_pairs"]
    for name, rels in ROUTERS.items():
        use = df["relation"].isin(rels)
        df[name] = [ft_ if u else s for ft_, s, u in zip(df["LV-ft"], df["SAM3"], use)]
    return df


def metrics(g: pd.DataFrame) -> dict:
    out = {"n": len(g), "candidate recall": float(g["recall"].mean()), "oracle gIoU": float(g["oracle"].map(lambda t: t[0]).mean())}
    for m in METHODS:
        iou = g[m].map(lambda t: t[0])
        out[f"{m} gIoU"] = float(iou.mean())
        out[f"{m} cIoU"] = float(g[m].map(lambda t: t[1]).sum() / max(g[m].map(lambda t: t[2]).sum(), 1))
        out[f"{m} Acc@0.5"] = float((iou >= 0.5).mean())
    rec = g[g["recall"]]
    for m in ("LV-zs", "LV-ft", "top-score"):
        out[f"{m} selection acc"] = float((rec[m].map(lambda t: t[0]) >= 0.5).mean()) if len(rec) else float("nan")
    out["random selection acc"] = float(rec["random_acc"].mean()) if len(rec) else float("nan")
    pairs = g["auc_pairs"].sum()
    out["LV-zs AUC"] = float(g["auc_zs"].sum() / pairs) if pairs else float("nan")
    out["LV-ft AUC"] = float(g["auc_ft"].sum() / pairs) if pairs else float("nan")
    return out


def gap_closure(df: pd.DataFrame, method: str, n_boot: int = 2000) -> dict:
    """G = (method - SAM3) / (Agent - SAM3) on the Agent dev run's ordinal + relative expressions, with a
    95% bootstrap interval over expressions (seed 0; resamples with Agent - SAM3 <= 0.01 dropped)."""
    agent = pd.DataFrame(json.loads((RESULTS_DIR / "agent_dev_dev225.json").read_text())["records"])
    agent = agent[agent["relation"].isin(["ordinal", "relative"])].set_index(["dataset", "sent_id"])
    d = df.set_index(["dataset", "sent_id"])
    keys = [k for k in agent.index if k in d.index]
    ours = d.loc[keys, method].map(lambda t: t[0]).to_numpy()
    sam3 = d.loc[keys, "SAM3"].map(lambda t: t[0]).to_numpy()
    ag = agent.loc[keys, "iou"].to_numpy()
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(n_boot):
        i = rng.integers(0, len(keys), len(keys))
        den = ag[i].mean() - sam3[i].mean()
        if den > 0.01:
            boot.append((ours[i].mean() - sam3[i].mean()) / den)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"n": len(keys), "method": method, "method gIoU": float(ours.mean()), "SAM3 gIoU": float(sam3.mean()),
            "Agent gIoU": float(ag.mean()), "G": float((ours.mean() - sam3.mean()) / (ag.mean() - sam3.mean())),
            "G 95% CI": [float(lo), float(hi)]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="LV-ft run evaluated on all dev expressions")
    ap.add_argument("--compare", nargs="*", default=[], help="LV-ft runs scored on the 300-expression subset")
    args = ap.parse_args()
    records = read_jsonl(LV_DIR / "candidates.jsonl")
    base = pd.DataFrame(json.loads((RESULTS_DIR / "baseline_dev.json").read_text())).set_index(["dataset", "sent_id"])
    rules = pd.DataFrame(json.loads((RESULTS_DIR / "rules_dev.json").read_text())["records"]).set_index(["dataset", "sent_id"])
    zs = scores_file("dim")

    compare = {}
    subset = [r for r in records if r["subset"]]
    for run in args.compare:
        ft = scores_file(f"ft-{run}")
        train = json.loads((RESULTS_DIR / f"lv_ft_train_{run}.json").read_text())
        compare[run] = {"variant": train["variant"], "train_minutes": train["train_minutes"], "steps": train["steps"],
                        "heldout_ranking": train["val_after"]["ranking"],
                        "dev300": metrics(combined(subset, zs, ft, base, rules))}

    ft = scores_file(f"ft-{args.run}")
    missing = [r for r in records if r["candidates"] and (r["dataset"], r["sent_id"]) not in ft]
    if missing:
        raise SystemExit(f"{len(missing)} dev expressions not scored with ft-{args.run}")
    train = json.loads((RESULTS_DIR / f"lv_ft_train_{args.run}.json").read_text())
    df = combined(records, zs, ft, base, rules)
    summary = [{"dataset": d, "relation": r, **metrics(g)} for d, r, g in groups(df)]
    by_rel = {s["relation"]: s for s in summary if s["dataset"] == "all"}
    lat = latency(ft)

    gate = {}
    for m in ("LV-ft",) + tuple(ROUTERS):
        below = [rel for rel in ("absolute (1k sample)", "ordinal", "relative") if by_rel[rel][f"{m} gIoU"] < by_rel[rel]["SAM3 gIoU"]]
        g = gap_closure(df, m)
        gate[m] = {"relation types below SAM3": below, "dev G (Agent overlap, ord+rel)": g,
                   "ord+rel gain over SAM3": by_rel["ordinal+relative"][f"{m} gIoU"] - by_rel["ordinal+relative"]["SAM3 gIoU"],
                   "pass": not below and g["G"] >= 0.70}
    best = max(ROUTERS, key=lambda m: by_rel["all"][f"{m} gIoU"])

    out_json, out_md = RESULTS_DIR / f"lv_ft_dev_{args.run}.json", RESULTS_DIR / f"lv_ft_dev_{args.run}.md"
    out_json.write_text(json.dumps({
        "run": args.run, "train": train, "compare": compare, "summary": summary, "latency": lat, "gate": gate,
        "best_router": best,
        "records": df.assign(**{m: df[m].map(list) for m in METHODS + ("top-score", "random", "oracle")}).to_dict(orient="records"),
    }, default=lambda o: o.item() if hasattr(o, "item") else None))

    L = ["# LV-ft (fine-tuned Laya Vision reranker) vs plain SAM3, rules, LV-zs — dev", ""]
    L += [f"Run `{args.run}`: variant **{train['variant']}**, freeze `{train['args']['freeze']}`, {train['steps']} steps × "
          f"{train['args']['batch_size']} ({train['passes']:.2f} passes over {train['n_train']} training candidates, "
          f"{train['train_minutes']:.0f} min), fp16 autocast + GradScaler, laya RLCD objective; noul temperature "
          f"{train['temperature'][2]:.3f} fitted on {train['n_val']} held-out synth-pool candidates; decision head in "
          f"{'fp32' if train['args'].get('fp32_readout') else 'fp16 autocast'}; GradScaler-skipped steps: "
          f"{train.get('skipped_steps', 'not logged')}. Expressions without candidates fall back to plain SAM3 top-1.", ""]
    if compare:
        L += ["## Variant comparison (short runs; held-out synth-pool candidates and the 300-expression dev subset)", "",
              "| run | variant | min | steps | held-out AUC | held-out sel. acc | dev300 LV-ft gIoU | dev300 sel. acc | dev300 AUC | dev300 SAM3 / LV-zs gIoU |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for run, c in compare.items():
            h, d = c["heldout_ranking"]["all"], c["dev300"]
            L.append(f"| {run} | {c['variant']} | {c['train_minutes']:.0f} | {c['steps']} | {fmt(h['pairwise_auc'])} | "
                     f"{fmt(h['selection_acc'])} | {fmt(d['LV-ft gIoU'])} | {fmt(d['LV-ft selection acc'])} | {fmt(d['LV-ft AUC'])} | "
                     f"{fmt(d['SAM3 gIoU'])} / {fmt(d['LV-zs gIoU'])} |")
        L.append("")
    hb, ha = train["val_before"]["ranking"], train["val_after"]["ranking"]
    L += ["## Held-out synth-pool candidates (training data distribution), zero-shot → fine-tuned", "",
          "| relation | pairwise AUC | selection acc |", "|---|---:|---:|"]
    for rel in ("all", "absolute", "ordinal", "relative"):
        L.append(f"| {rel} | {fmt(hb[rel]['pairwise_auc'])} → {fmt(ha[rel]['pairwise_auc'])} | "
                 f"{fmt(hb[rel]['selection_acc'])} → {fmt(ha[rel]['selection_acc'])} |")
    L += ["", "## Full dev comparison", "",
          "gIoU / Acc@0.5. Selection accuracy: among expressions with candidate recall, selected IoU ≥ 0.5. "
          "AUC: within-expression pairwise ranking of (correct, wrong) candidates, 0.5 = chance. Routers: LV-ft on the "
          "named relation types, plain SAM3 elsewhere.", "",
          "| dataset | relation | n | SAM3 | rules | LV-zs | LV-ft | LV-ft rel | LV-ft ord+rel | Δ LV-ft − SAM3 | oracle gIoU | sel. acc LV-ft / LV-zs / top-score / random | AUC LV-ft / LV-zs |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in summary:
        cells = " | ".join(f"{fmt(s[f'{m} gIoU'])} / {fmt(s[f'{m} Acc@0.5'])}" for m in METHODS)
        L.append(f"| {s['dataset']} | {s['relation']} | {s['n']} | {cells} | {s['LV-ft gIoU'] - s['SAM3 gIoU']:+.3f} | "
                 f"{fmt(s['oracle gIoU'])} | {fmt(s['LV-ft selection acc'])} / {fmt(s['LV-zs selection acc'])} / "
                 f"{fmt(s['top-score selection acc'])} / {fmt(s['random selection acc'])} | {fmt(s['LV-ft AUC'])} / {fmt(s['LV-zs AUC'])} |")
    L += ["", f"Best simple router (overall dev gIoU): **{best}**.", "",
          "## A-G4 (SPEC 5.1: dev G ≥ 0.70 for the hybrid; no relation type below SAM3)", "",
          "| method | relation types below SAM3 | ord+rel gIoU gain | dev G [95% bootstrap CI] (n, ours / SAM3 / Agent) | verdict |",
          "|---|---|---:|---:|---|"]
    for m, g in gate.items():
        G = g["dev G (Agent overlap, ord+rel)"]
        L.append(f"| {m} | {', '.join(g['relation types below SAM3']) or 'none'} | {g['ord+rel gain over SAM3']:+.3f} | "
                 f"{G['G']:.2f} [{G['G 95% CI'][0]:.2f}, {G['G 95% CI'][1]:.2f}] ({G['n']}, {fmt(G['method gIoU'])} / "
                 f"{fmt(G['SAM3 gIoU'])} / {fmt(G['Agent gIoU'])}) | "
                 f"{'PASS' if g['pass'] else 'FAIL'} |")
    L += ["", "## LV-ft latency (stage 2, per `predict` call incl. preprocessing, warm)", "",
          "| GPU | precision | candidate calls | mean ms / candidate | median | p90 | mean s / expression (with candidates) |",
          "|---|---|---:|---:|---:|---:|---:|",
          f"| {', '.join(lat['gpu'])} | {AMP} autocast | {lat['n_candidate_calls']} | {1000 * lat['mean_s_per_candidate']:.1f} | "
          f"{1000 * lat['median_s_per_candidate']:.1f} | {1000 * lat['p90_s_per_candidate']:.1f} | "
          f"{lat['mean_s_per_expression_with_candidates']:.3f} |", ""]
    out_md.write_text("\n".join(L))
    print(out_md.read_text())


if __name__ == "__main__":
    main()
