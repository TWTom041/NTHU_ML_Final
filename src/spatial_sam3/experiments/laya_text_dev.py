"""Laya-text-ft stage 3 (SPEC M5 ablation: what pixels add over candidate geometry), dev.

Same 4,217 dev expressions, candidates, argmax-P(true) selection, no-candidate fallback (plain SAM3
top-1) and joins as `lv_zs_dev` / `lv_ft_dev`. Rerankers compared on identical candidate sets:
  LV-zs          Laya Vision zero-shot, `dim` rendering          (scores_dim_fp16.jsonl)
  LV-ft          Laya Vision fine-tuned (LV_FT_RUN)               (scores_ft-<run>_fp16.jsonl)
  Laya-text-zs   text-only Laya zero-shot on the geometry JSON    (scores_text-zs_fp16.jsonl)
  Laya-text-ft   text-only Laya fine-tuned on the geometry JSON   (scores_text-<run>_fp16.jsonl)
plus SAM3, rules, and routers `<reranker> ord+rel` (reranker on ordinal + relative, SAM3 elsewhere).
Writes results/laya_text_dev_<run>.{json,md}.

    CPUS=4 MEM=16G TIME=30 scripts/art2 uv run python -m spatial_sam3.experiments.laya_text_dev --run text-60m
"""

import argparse
import json

import numpy as np
import pandas as pd

from spatial_sam3.experiments.lv_ft_dev import gap_closure, scores_file
from spatial_sam3.experiments.lv_zs_dev import LV_DIR, fmt, groups, latency, per_expression, read_jsonl
from spatial_sam3.paths import RESULTS_DIR

LV_FT_RUN = "dim-full-fp32head"
RERANKERS = ("LV-zs", "LV-ft", "Laya-text-zs", "Laya-text-ft")
ORD_REL = ("ordinal", "relative")


def build(records, tags: dict, base, rules) -> pd.DataFrame:
    df = None
    for name, scores in tags.items():
        e = per_expression(records, scores, base, rules)
        if df is None:
            df = e[["dataset", "sent_id", "relation", "n_candidates", "SAM3", "rules", "top-score", "random", "random_acc",
                    "oracle", "recall", "auc_pairs"]].copy()
        df[name], df[f"auc {name}"] = e["LV-zs"], e["auc_wins"]
    use = df["relation"].isin(ORD_REL)
    for name in tags:
        df[f"{name} ord+rel"] = [a if u else s for a, s, u in zip(df[name], df["SAM3"], use)]
    return df


def methods(names) -> tuple[str, ...]:
    return ("SAM3", "rules") + tuple(names) + tuple(f"{n} ord+rel" for n in names)


def metrics(g: pd.DataFrame, names) -> dict:
    out = {"n": len(g), "candidate recall": float(g["recall"].mean()), "oracle gIoU": float(g["oracle"].map(lambda t: t[0]).mean())}
    for m in methods(names):
        iou = g[m].map(lambda t: t[0])
        out[f"{m} gIoU"] = float(iou.mean())
        out[f"{m} cIoU"] = float(g[m].map(lambda t: t[1]).sum() / max(g[m].map(lambda t: t[2]).sum(), 1))
        out[f"{m} Acc@0.5"] = float((iou >= 0.5).mean())
    rec = g[g["recall"]]
    pairs = g["auc_pairs"].sum()
    for m in tuple(names) + ("top-score",):
        out[f"{m} selection acc"] = float((rec[m].map(lambda t: t[0]) >= 0.5).mean()) if len(rec) else float("nan")
    for m in names:
        out[f"{m} AUC"] = float(g[f"auc {m}"].sum() / pairs) if pairs else float("nan")
    out["random selection acc"] = float(rec["random_acc"].mean()) if len(rec) else float("nan")
    return out


def paired(df: pd.DataFrame, a: str, b: str, rels, n_boot: int = 2000) -> dict:
    """gIoU(a) - gIoU(b) on expressions of `rels`, 95% bootstrap interval (seed 0)."""
    g = df[df["relation"].isin(rels)]
    d = (g[a].map(lambda t: t[0]) - g[b].map(lambda t: t[0])).to_numpy()
    rng = np.random.default_rng(0)
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    return {"delta": float(d.mean()), "ci": [float(x) for x in np.percentile(boot, [2.5, 97.5])], "n": len(d)}


def probe(records, scores: dict) -> dict:
    """What a reranker reads, on dev sets with >= 3 candidates: mean within-set Spearman correlation of its margin
    with the SAM3 score, and, on absolute/ordinal expressions whose parsed direction is exactly one of
    left/right/top/bottom, how often its argmax is the extreme candidate in that direction (box center)."""
    from scipy.stats import spearmanr

    from spatial_sam3.parser import parse

    rho, extreme = [], []
    axis = {"left": (0, -1), "right": (0, 1), "top": (1, -1), "bottom": (1, 1)}
    for r in records:
        c = r["candidates"]
        if len(c) < 3:
            continue
        m = np.array([x["margin"] for x in scores[(r["dataset"], r["sent_id"])]["scores"]])
        rho.append(spearmanr(m, [x["score"] for x in c])[0])
        p = parse(r["sentence"])
        if p.relation in ("absolute", "ordinal") and len(p.directions) == 1 and p.directions[0] in axis:
            a, sign = axis[p.directions[0]]
            pos = np.array([sign * (x["box_xyxy"][a] + x["box_xyxy"][a + 2]) / 2 for x in c])
            extreme.append(bool(m.argmax() == pos.argmax()))
    return {"spearman_margin_vs_sam3_score": float(np.nanmean(rho)), "n_sets": len(rho),
            "argmax_is_directional_extreme": float(np.mean(extreme)), "n_directional": len(extreme)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="Laya-text-ft run (reranker/laya_text_train.py)")
    ap.add_argument("--compare", nargs="*", default=[], help="earlier Laya-text-ft runs for the attempts table")
    args = ap.parse_args()
    records = read_jsonl(LV_DIR / "candidates.jsonl")
    base = pd.DataFrame(json.loads((RESULTS_DIR / "baseline_dev.json").read_text())).set_index(["dataset", "sent_id"])
    rules = pd.DataFrame(json.loads((RESULTS_DIR / "rules_dev.json").read_text())["records"]).set_index(["dataset", "sent_id"])
    tags = {"LV-zs": scores_file("dim"), "LV-ft": scores_file(f"ft-{LV_FT_RUN}"), "Laya-text-zs": scores_file("text-zs"),
            "Laya-text-ft": scores_file(f"text-{args.run}")}
    for name, s in tags.items():
        missing = sum(1 for r in records if r["candidates"] and (r["dataset"], r["sent_id"]) not in s)
        if missing:
            raise SystemExit(f"{name}: {missing} dev expressions not scored")
    train = json.loads((RESULTS_DIR / f"laya_text_ft_train_{args.run}.json").read_text())
    lv_train = json.loads((RESULTS_DIR / f"lv_ft_train_{LV_FT_RUN}.json").read_text())
    df = build(records, tags, base, rules)
    names = tuple(tags)
    summary = [{"dataset": d, "relation": r, **metrics(g, names)} for d, r, g in groups(df)]
    lat = {n: latency(tags[n]) for n in ("LV-ft", "Laya-text-ft")}
    expr_s = [v["expr_seconds"] for v in tags["Laya-text-ft"].values() if not v["scores"][0]["warmup"]]
    lat["Laya-text-ft"]["median_s_per_expression_one_pass"] = float(np.median(expr_s))
    gaps = {m: gap_closure(df, f"{m} ord+rel") for m in ("LV-ft", "Laya-text-ft")}
    deltas = {rels: paired(df, "LV-ft", "Laya-text-ft", rels.split("+"))
              for rels in ("ordinal", "relative", "ordinal+relative", "absolute")}
    probes = {n: probe(records, tags[n]) for n in ("LV-ft", "Laya-text-ft")}
    attempts = {}
    for run in list(args.compare) + [args.run]:
        tr = json.loads((RESULTS_DIR / f"laya_text_ft_train_{run}.json").read_text())
        s = tags["Laya-text-ft"] if run == args.run else scores_file(f"text-{run}")
        g = build(records, {"Laya-text-ft": s}, base, rules)
        m = metrics(g[g["relation"].isin(ORD_REL)], ("Laya-text-ft",))
        attempts[run] = {"state_format": tr["args"].get("state_format", "v1"), "minutes": tr["train_minutes"],
                         "heldout": tr["val_after"]["ranking"]["all"], "dev_ord_rel": m, "probe": probe(records, s)}

    out_json, out_md = RESULTS_DIR / f"laya_text_dev_{args.run}.json", RESULTS_DIR / f"laya_text_dev_{args.run}.md"
    out_json.write_text(json.dumps({
        "run": args.run, "lv_ft_run": LV_FT_RUN, "train": train, "summary": summary, "latency": lat, "gap_closure": gaps,
        "pixels_minus_geometry": deltas, "probes": probes, "attempts": attempts,
        "records": df.assign(**{m: df[m].map(list) for m in methods(names) + ("top-score", "random", "oracle")}).to_dict(orient="records"),
    }, default=lambda o: o.item() if hasattr(o, "item") else None))

    L = ["# Laya-text-ft (geometry JSON, no pixels) vs Laya Vision rerankers, SAM3, rules — dev", ""]
    L += [f"Run `{args.run}`: text-only Laya (convaiinnovations/laya, English ModernBERT-large), all parameters trained, "
          f"{train['steps']} steps × {train['args']['batch_size']} ({train['passes']:.2f} passes over {train['n_train']} "
          f"training candidates, {train['train_minutes']:.0f} min), fp16 autocast + GradScaler (skipped steps: "
          f"{train['skipped_steps']}), laya RLCD objective; noul temperature {train['temperature_noul']:.3f} fitted on "
          f"{train['n_val']} held-out synth-pool candidates. Same training candidates, labels and held-out split as "
          f"LV-ft `{LV_FT_RUN}`; state format {train['args'].get('state_format', 'v1')} (see reranker/laya_text_common.py). "
          "Expressions without candidates fall back to plain SAM3 top-1.", ""]
    L += ["## Laya-text-ft attempts", "",
          "| run | state | min | held-out AUC / sel. acc | dev ord+rel gIoU | dev ord+rel sel. acc / AUC | ρ(margin, SAM3 score) | argmax = directional extreme |",
          "|---|---|---:|---:|---:|---:|---:|---:|"]
    for run, a in attempts.items():
        d, h, p = a["dev_ord_rel"], a["heldout"], a["probe"]
        L.append(f"| {run} | {a['state_format']} | {a['minutes']:.0f} | {fmt(h['pairwise_auc'])} / {fmt(h['selection_acc'])} | "
                 f"{fmt(d['Laya-text-ft gIoU'])} | {fmt(d['Laya-text-ft selection acc'])} / {fmt(d['Laya-text-ft AUC'])} | "
                 f"{p['spearman_margin_vs_sam3_score']:.2f} | {fmt(p['argmax_is_directional_extreme'])} (n={p['n_directional']}) |")
    p = probes["LV-ft"]
    L += ["", f"Same probes for LV-ft `{LV_FT_RUN}`: ρ(margin, SAM3 score) {p['spearman_margin_vs_sam3_score']:.2f}, "
          f"argmax = directional extreme {fmt(p['argmax_is_directional_extreme'])} (n={p['n_directional']}).", ""]
    L += ["## Held-out synth-pool candidates (pairwise AUC / selection accuracy)", "",
          "| relation | Laya-text zero-shot | Laya-text-ft | LV zero-shot | LV-ft |", "|---|---:|---:|---:|---:|"]
    for rel in ("all", "absolute", "ordinal", "relative"):
        cells = [x["ranking"][rel] for x in (train["val_before"], train["val_after"], lv_train["val_before"], lv_train["val_after"])]
        L.append(f"| {rel} | " + " | ".join(f"{fmt(c['pairwise_auc'])} / {fmt(c['selection_acc'])}" for c in cells) + " |")
    L += ["", "## Full dev comparison (gIoU / Acc@0.5)", "",
          "| dataset | relation | n | SAM3 | rules | LV-zs | LV-ft | Laya-text-zs | Laya-text-ft | Laya-text-ft ord+rel | oracle gIoU |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    cols = ("SAM3", "rules", "LV-zs", "LV-ft", "Laya-text-zs", "Laya-text-ft", "Laya-text-ft ord+rel")
    for s in summary:
        L.append(f"| {s['dataset']} | {s['relation']} | {s['n']} | " + " | ".join(
            f"{fmt(s[f'{m} gIoU'])} / {fmt(s[f'{m} Acc@0.5'])}" for m in cols) + f" | {fmt(s['oracle gIoU'])} |")
    L += ["", "## Selection accuracy and ranking AUC", "",
          "Selection accuracy: among expressions with candidate recall, selected IoU ≥ 0.5. AUC: within-expression pairwise "
          "ranking of (correct, wrong) candidates, 0.5 = chance.", "",
          "| dataset | relation | sel. acc LV-zs / LV-ft / text-zs / text-ft / top-score / random | AUC LV-zs / LV-ft / text-zs / text-ft |",
          "|---|---|---:|---:|"]
    for s in summary:
        sel = " / ".join(fmt(s[f"{m} selection acc"]) for m in names + ("top-score", "random"))
        auc = " / ".join(fmt(s[f"{m} AUC"]) for m in names)
        L.append(f"| {s['dataset']} | {s['relation']} | {sel} | {auc} |")
    L += ["", "## What pixels add: LV-ft − Laya-text-ft (paired dev gIoU, 95% bootstrap CI)", "",
          "| relation | n | Δ gIoU | 95% CI |", "|---|---:|---:|---|"]
    for rels, d in deltas.items():
        L.append(f"| {rels} | {d['n']} | {d['delta']:+.3f} | [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}] |")
    L += ["", "## Routers (reranker on ordinal + relative, SAM3 elsewhere): dev G on the Agent dev225 overlap", "",
          "| router | all-dev gIoU | ord+rel gIoU | dev G [95% CI] (n, ours / SAM3 / Agent) |", "|---|---:|---:|---:|"]
    by = {s["relation"]: s for s in summary if s["dataset"] == "all"}
    for m, G in gaps.items():
        L.append(f"| {m} ord+rel | {fmt(by['all'][f'{m} ord+rel gIoU'])} | {fmt(by['ordinal+relative'][f'{m} gIoU'])} | "
                 f"{G['G']:.2f} [{G['G 95% CI'][0]:.2f}, {G['G 95% CI'][1]:.2f}] ({G['n']}, {fmt(G['method gIoU'])} / "
                 f"{fmt(G['SAM3 gIoU'])} / {fmt(G['Agent gIoU'])}) |")
    lt, lf = lat["Laya-text-ft"], lat["LV-ft"]
    L += ["", "## Reranker latency on dev (V100, fp16, warm)", "",
          "| reranker | GPU | calls | mean ms / candidate | median ms / expression |", "|---|---|---:|---:|---:|",
          f"| LV-ft (one predict per candidate) | {', '.join(lf['gpu'])} | {lf['n_candidate_calls']} | "
          f"{1000 * lf['mean_s_per_candidate']:.1f} | {1000 * lf['median_s_per_expression_with_candidates']:.1f} |",
          f"| Laya-text-ft (one batched pass per expression) | {', '.join(lt['gpu'])} | {len(expr_s)} expressions | "
          f"{1000 * lt['mean_s_per_candidate']:.1f} | {1000 * lt['median_s_per_expression_one_pass']:.1f} |", ""]
    out_md.write_text("\n".join(L))
    print(out_md.read_text())


if __name__ == "__main__":
    main()
