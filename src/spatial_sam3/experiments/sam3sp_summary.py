"""Summarize the architectural additions and objective variants on dev -> results/sam3sp_summary.md.

Main table: plain SAM3, control (LoRA only), coord, bidir (gated), both (coord + gated bidir);
plus bidir_hard (negative result), referring against exhaustive objective, the second attempt
(counterfactual hard negatives, staged training), the first sweep (v1 protocol, referring loss
only), and the mask-quality probe if it has been run.

    python -m spatial_sam3.experiments.sam3sp_summary   (CPU only; reads results/)
"""

import json

import numpy as np
import pandas as pd

from spatial_sam3.evaluation.dev import summarize
from spatial_sam3.experiments.component_ft_summary import CELLS, instance_choice, weighted
from spatial_sam3.paths import RESULTS_DIR

CONDITIONS = ("control", "coord", "bidir", "both", "bidir_hard")
RETRY = ("control_cf", "coord_cf", "bidir_cf", "coord_staged", "bidir_staged")
USAGE = ("coord", "bidir", "both", "coord_cf", "bidir_cf", "coord_staged", "bidir_staged")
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


def overview(runs: dict, extra: bool = False) -> list[str]:
    """`extra` adds 'top-1 on category' (correct + wrong instance) on ordinal + relative."""
    head = "| method | trainable params | final loss | ord+rel gIoU | ord+rel instance choice | absolute gIoU | non-spatial gIoU | all spatial gIoU |"
    lines = [head + (" ord+rel top-1 on category |" if extra else ""), "|---|---:|---:|---:|---:|---:|---:|---:|" + ("---:|" if extra else "")]
    for name, (run, _records, summary) in runs.items():
        params = f"{sum(run['trainable_params'].values()):,}" if run else "—"
        loss = f"{run['train']['final_loss']:.3f}" if run else "—"
        row = (
            f"| {name} | {params} | {loss} | {weighted(summary, ORD_REL):.3f} | {safe_instance_choice(summary):.3f} | "
            f"{weighted(summary, {'absolute'}):.3f} | {weighted(summary, {'non-spatial'}):.3f} | {weighted(summary, SPATIAL):.3f} |"
        )
        if extra:
            on_cat = weighted(summary, ORD_REL, "top1: correct") + weighted(summary, ORD_REL, "top1: wrong instance")
            row += f" {on_cat:.3f} |"
        lines.append(row)
    return lines


def paired_rows(runs: dict, pairs: list[tuple[str, str]]) -> list[str]:
    lines = []
    for a, b in pairs:
        if a in runs and b in runs:
            vals = [paired_delta(runs[a][1], runs[b][1], rels) for rels in (ORD_REL, {"absolute"}, {"non-spatial"})]
            lines.append(f"| {b} − {a} | " + " | ".join(f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]" for m, lo, hi in vals) + " |")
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


def current_runs(first: tuple) -> list[str]:
    """Why `exhaustive` here differs from the paper, whose table averages three seeds from results/gpu4."""
    seeds = load("gpu4/sam3sp_", ("exhaustive", "exhaustive_s1", "exhaustive_s2"))
    settings = ("steps", "seed", "lrs", "loss", "loc_weights", "text_lora_rank", "fusion_lora_rank", "trainable_params")
    run = seeds["exhaustive"][0]
    assert all(first[0][k] == run[k] for k in settings), "the first run used other settings"
    scores = [(weighted(s, ORD_REL), instance_choice(s, ORD_REL)) for _run, _records, s in seeds.values()]
    gious, choices = zip(*scores)
    return [
        f"**These are not the runs of the paper.** The paper's table uses three seeds per variant, in `results/gpu4/`. There, "
        f"`exhaustive` has an ord+rel gIoU of {np.mean(gious):.3f} (seeds 0 to 2: {', '.join(f'{g:.3f}' for g in gious)}) and an "
        f"instance choice of {np.mean(choices):.3f}. The `exhaustive` row below ({weighted(first[2], ORD_REL):.3f}) is our first run, "
        "from October 2026: one seed on a Tesla V100. The recorded settings (seed, steps, learning rates, loss, LoRA ranks) are the "
        "same as for seed 0 in `results/gpu4/`, which ran on an RTX 5090. Training is not bit-identical between runs, and this "
        "variant varies more than `control`; a second V100 run (`results/sam3sp_exhaustive_s2.json`, seed 2) lies within the "
        "range of the newer seeds. All runs are far below plain SAM3.",
    ]


def main() -> None:
    base_records = pd.DataFrame(json.loads((RESULTS_DIR / "baseline_dev.json").read_text()))
    base_summary = summarize(base_records).to_dict(orient="records")
    plain = {"plain SAM3": (None, base_records, base_summary)}
    runs = {**plain, **load("sam3sp_", CONDITIONS)}
    ablated = load("sam3sp_", [f"{c}_ablated" for c in ("coord", "bidir", "both")])
    n = {(x["dataset"], x["relation"]): x["n"] for x in base_summary}

    lines = [
        "# SAM3-Sp: architectural additions and objectives on dev (prediction = top-1 query)",
        "",
        "control = LoRA on text (rank 1) + fusion (rank 9) encoders only (this is SAM3-Sp); "
        "coord = + coordinate-aware fusion; bidir = + gated bidirectional text encoder; both = coord + gated bidir; "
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
    lines += paired_rows({**runs, **ablated}, pairs)

    lines += ["", "## gIoU per dataset x relation", "", *per_cell(runs, n)]

    used = [(c, r[0]) for c, r in {**runs, **load("sam3sp_", RETRY)}.items() if c in USAGE]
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

    retry = load("sam3sp_", RETRY + tuple(f"{c}_ablated" for c in RETRY if c != "control_cf"))
    exhaustive = load("sam3sp_", ("exhaustive",))
    if exhaustive:
        objective_runs = {**plain, "control (referring)": runs["control"], "exhaustive (detect all)": exhaustive["exhaustive"]}
        lines += [
            "",
            "## Referring vs exhaustive objective, first runs (same LoRA, data, steps, localization loss)",
            "",
            *current_runs(exhaustive["exhaustive"]),
            "",
            "Interpretation rule (fixed before the run): if the exhaustive objective gains little on ordinal + relative "
            "while the referring objective gains a lot, the objective is the binding constraint. We later withdrew this "
            "reading: with every instance marked as correct, insensitivity to relation words is close to built in. "
            "'top-1 on category' = top-1 is an instance of the referent's category (correct + wrong instance).",
            "",
            *overview(objective_runs, extra=True),
            "",
            "| comparison | ordinal + relative | absolute | non-spatial |",
            "|---|---|---|---|",
            *paired_rows(objective_runs, [("plain SAM3", "exhaustive (detect all)"), ("plain SAM3", "control (referring)"),
                                          ("exhaustive (detect all)", "control (referring)")]),
            "",
            *per_cell(objective_runs, n),
        ]
    if retry:
        r_runs = {**plain, "control": runs["control"], **retry}
        lines += [
            "",
            "## Second attempt: counterfactual hard negatives (`*_cf`) and staged training (`*_staged`)",
            "",
            "`*_cf`: for expressions with left/right/top/bottom/upper/lower(-most) words whose referent's category has "
            ">= 2 instances, the swapped prompt gets an unlikelihood term -log(1 - p(original referent's queries)). "
            "`*_staged`: first 1,000 steps only the new parameters (LoRA frozen), then 2,000 joint steps with LoRA lr / 3. "
            "`*_ablated`: trained model evaluated with coord_proj and bidir gates zeroed.",
            "",
            *overview(r_runs),
            "",
            "| comparison | ordinal + relative | absolute | non-spatial |",
            "|---|---|---|---|",
            *paired_rows(r_runs, [("control", c) for c in RETRY] + [("control_cf", c) for c in ("coord_cf", "bidir_cf")]
                         + [(f"{c}_ablated", c) for c in RETRY if c != "control_cf"]),
            "",
            *per_cell({k: v for k, v in r_runs.items() if not k.endswith("_ablated")}, n),
        ]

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

    cf_path = RESULTS_DIR / "sam3sp_cf_probe.json"
    if cf_path.exists():
        cf = json.loads(cf_path.read_text())
        keys = [k for k in next(iter(cf.values())) if k != "n"]
        lines += [
            "",
            f"## Counterfactual prompt sensitivity (`sam3sp_cf_probe`; {next(iter(cf.values()))['n']} dev expressions with a "
            "swappable direction word and >= 2 instances of the referent's category; box IoU >= 0.5)",
            "",
            "| model | " + " | ".join(keys) + " |",
            "|---|" + "---:|" * len(keys),
        ]
        lines += [f"| {m} | " + " | ".join(f"{v[k]:.3f}" for k in keys) + " |" for m, v in cf.items()]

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
