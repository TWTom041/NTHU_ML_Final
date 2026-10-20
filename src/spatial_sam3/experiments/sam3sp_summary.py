"""Summarize the SAM3-Sp B4 ablation on dev -> results/sam3sp_summary.md.

Main table: plain SAM3, control (LoRA only), coord, bidir (gated), both (coord + gated bidir);
plus bidir_hard (negative result), the first sweep (v1 protocol, referring loss only), and the
mask-quality probe if it has been run.

    python -m spatial_sam3.experiments.sam3sp_summary   (CPU only; reads results/)
"""

import json

import numpy as np
import pandas as pd

from spatial_sam3.experiments import baseline_dev
from spatial_sam3.experiments.b1d_summary import CELLS, instance_choice, weighted
from spatial_sam3.paths import RESULTS_DIR

CONDITIONS = ("control", "coord", "bidir", "both", "bidir_hard")
V1_CONDITIONS = ("control", "coord", "bidir", "both")
ORD_REL = {"ordinal", "relative"}
SPATIAL = {"absolute", "ordinal", "relative"}
BOOTSTRAP = 2000
OUT_MD = RESULTS_DIR / "sam3sp_summary.md"


def paired_delta(a: pd.DataFrame, b: pd.DataFrame, relations: set[str], seed: int = 0) -> tuple[float, float, float]:
    """Mean IoU difference b - a on the same expressions (joined on dataset, sent_id), with a
    95% bootstrap interval over expressions."""
    key = ["dataset", "sent_id"]
    m = a[a["relation"].isin(relations)][key + ["iou_top"]].merge(b[key + ["iou_top"]], on=key, suffixes=("_a", "_b"))
    d = (m["iou_top_b"] - m["iou_top_a"]).to_numpy()
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(len(d), size=(BOOTSTRAP, len(d)))].mean(1)
    return float(d.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def safe_instance_choice(summary: list[dict]) -> float:
    try:
        return instance_choice(summary, ORD_REL)
    except ZeroDivisionError:  # collapsed run: no detection lands on a same-category instance
        return float("nan")


def overview(runs: dict) -> list[str]:
    lines = [
        "| method | trainable params | final loss | ord+rel gIoU | ord+rel instance choice | absolute gIoU | non-spatial gIoU | all spatial gIoU |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, (run, _records, summary) in runs.items():
        params = f"{sum(run['trainable_params'].values()):,}" if run else "—"
        loss = f"{run['train']['final_loss']:.3f}" if run else "—"
        lines.append(
            f"| {name} | {params} | {loss} | {weighted(summary, ORD_REL):.3f} | {safe_instance_choice(summary):.3f} | "
            f"{weighted(summary, {'absolute'}):.3f} | {weighted(summary, {'non-spatial'}):.3f} | {weighted(summary, SPATIAL):.3f} |"
        )
    return lines


def per_cell(runs: dict, n: dict) -> list[str]:
    def cell(summary, d, r):
        return next((x["gIoU"] for x in summary if x["dataset"] == d and x["relation"] == r), float("nan"))

    lines = ["| method | " + " | ".join(f"{d} {r[:3]}" for d, r in CELLS) + " |", "|---|" + "---:|" * len(CELLS)]
    lines.append("| n | " + " | ".join(str(n.get(c, 0)) for c in CELLS) + " |")
    for name, (_run, _records, summary) in runs.items():
        lines.append(f"| {name} | " + " | ".join(f"{cell(summary, d, r):.3f}" for d, r in CELLS) + " |")
    return lines


def load(prefix: str, conditions) -> dict:
    runs = {}
    for c in conditions:
        path = RESULTS_DIR / f"{prefix}{c}.json"
        if path.exists():
            run = json.loads(path.read_text())
            runs[c] = (run, pd.DataFrame(run["records"]), run["summary"])
    return runs


def main() -> None:
    base_records = pd.DataFrame(json.loads((RESULTS_DIR / "baseline_dev.json").read_text()))
    base_summary = baseline_dev.summarize(base_records).to_dict(orient="records")
    plain = {"plain SAM3": (None, base_records, base_summary)}
    runs = {**plain, **load("sam3sp_", CONDITIONS)}
    ablated = load("sam3sp_", [f"{c}_ablated" for c in ("coord", "bidir", "both")])
    n = {(x["dataset"], x["relation"]): x["n"] for x in base_summary}

    lines = [
        "# SAM3-Sp B4 ablation on dev (prediction = top-1 query)",
        "",
        "control = LoRA on text (rank 1) + fusion (rank 9) encoders only (SPEC B4 'SAM3 + fine-tuning only'); "
        "coord = + coordinate-aware fusion (L2); bidir = + gated bidirectional text encoder (L1); both = coord + gated bidir; "
        "bidir_hard = causal mask replaced by full attention (not identity at init). coord and gated bidir are exactly SAM3 at "
        "initialization (`results/sam3sp_checks.json`). Same data (all RefCOCO/+/g train expressions in synthetic-pool images), "
        "3000 steps x <= 8 expressions, multi-positive referring loss + box/mask localization loss on matched queries, fp16. "
        "`<cond>_ablated` = the trained condition evaluated with coord_proj and bidir gates zeroed (its LoRA alone).",
        "",
        "## Overview",
        "",
        *overview({**runs, **ablated}),
        "",
        "## Paired gIoU differences (mean over the same expressions, 95% bootstrap interval)",
        "",
        "| comparison | ordinal + relative | absolute | non-spatial |",
        "|---|---|---|---|",
    ]
    pairs = [("plain SAM3", c) for c in CONDITIONS] + [("control", c) for c in CONDITIONS[1:]] + [("bidir_hard", "bidir")]
    pairs += [(f"{c}_ablated", c) for c in ("coord", "bidir", "both")]
    runs_and_ablated = {**runs, **ablated}
    for a, b in pairs:
        if a in runs_and_ablated and b in runs_and_ablated:
            vals = [paired_delta(runs_and_ablated[a][1], runs_and_ablated[b][1], rels)
                    for rels in (ORD_REL, {"absolute"}, {"non-spatial"})]
            lines.append(f"| {b} − {a} | " + " | ".join(f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]" for m, lo, hi in vals) + " |")

    lines += ["", "## gIoU per dataset x relation", "", *per_cell(runs, n)]

    used = [(c, runs[c][0]) for c in ("coord", "bidir", "both") if c in runs]
    if used:
        lines += [
            "",
            "## Use of the new components",
            "",
            "coord usage = per fusion layer, mean token norm of coord_proj(query_pos) / mean token norm of the content "
            "query norm2(tgt) it is added to (50 dev images). Gates = tanh(g_l) per text layer (0 = causal, 1 = full attention).",
            "",
            "| condition | coord usage, layers 1–6 | gate tanh(g), layers 1–24 |",
            "|---|---|---|",
        ]
        for c, run in used:
            ratio = ", ".join(f"{x:.2f}" for x in run["train"].get("coord_usage_ratio", [])) or "—"
            gates = ", ".join(f"{x:.2f}" for x in run["train"].get("gates", [])) or "—"
            lines.append(f"| {c} | {ratio} | {gates} |")

    probe_path = RESULTS_DIR / "sam3sp_mask_probe.json"
    if probe_path.exists():
        probe = json.loads(probe_path.read_text())
        keys = list(next(iter(probe.values())))
        lines += [
            "",
            "## Mask/box quality probe (150 dev images, spatial expressions; `sam3sp_mask_probe`)",
            "",
            "| model | " + " | ".join(keys) + " |",
            "|---|" + "---:|" * len(keys),
        ]
        lines += [f"| {m} | " + " | ".join(f"{v[k]:.3f}" for k in keys) + " |" for m, v in probe.items()]

    v1 = load("sam3sp_v1_", V1_CONDITIONS)
    if v1:
        lines += [
            "",
            "## First sweep (v1 protocol: referring loss only, bidir = hard swap) — superseded",
            "",
            "coord collapsed at step ~1,400 (fused memory drift → no query with box IoU ≥ 0.5 → no gradient for the rest of "
            "training); control's top-1 choice improved but its masks degraded (see the probe).",
            "",
            *overview({**plain, **{f"v1 {c}": r for c, r in v1.items()}}),
        ]

    OUT_MD.write_text("\n".join(lines) + "\n")
    print(OUT_MD.read_text())


if __name__ == "__main__":
    main()
