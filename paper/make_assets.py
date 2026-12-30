"""Quantitative figures and number macros of the paper, regenerated from results/*.json.

    python3 paper/make_assets.py        (from the repo root)

Writes paper/figs/diagnosis.pdf, paper/figs/objective.pdf and paper/figs/numbers.tex and prints
the numbers. Every complete seed of a trained condition is used (EXPRESSIONS records, STEPS
training steps, same expressions as the SAM 3 baseline); missing or unfinished files are listed
and skipped. Prediction everywhere = highest-scoring query.

numbers.tex: \\<cond><Metric>        mean over seeds
             \\<cond><Metric>Std     sample standard deviation, defined only with >= 2 seeds
             \\<cond>Seeds           number of seeds (SAM 3 has no training seed: 1)
             \\<cond><Metric>N       the same number, per metric
             \\<a>Minus<B>{,Lo,Hi,CI}  paired gIoU difference on ordinal + relative, 95% interval
  cond   = sam | exh | ref | refnonspatial
  Metric = OrdRel | Absolute | Nonspatial | AllSpatial (gIoU) | InstanceChoice (ordinal + relative)
A condition without any complete seed only gets its counts (0), so using its mean in the paper
fails to compile instead of printing a wrong value.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGS = ROOT / "paper/figs"

EXPRESSIONS = 9865
STEPS = 3000
RESAMPLES = 2000
SEED = 0
TRAINED = {"exh": "exhaustive", "ref": "control", "refnonspatial": "control_nonspatial"}
SEEDS = (0, 1, 2)
CONDS = ("sam", *TRAINED)
METRICS = {
    "OrdRel": ("ordinal", "relative"),
    "Absolute": ("absolute",),
    "Nonspatial": ("non-spatial",),
    "AllSpatial": ("absolute", "ordinal", "relative"),
}
COMPARISONS = (("ref", "sam"), ("exh", "sam"), ("ref", "exh"), ("ref", "refnonspatial"))

GREY, ORANGE, BLUE, GREEN, LIGHT = "#7F7F7F", "#E69F00", "#0072B2", "#009E73", "#D0D0D0"
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8.5,
    "axes.labelsize": 8.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42,
})


def frame(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(records)[["dataset", "sent_id", "image_id", "relation", "iou_top", "top1_bucket"]]
    return df.set_index(["dataset", "sent_id"], verify_integrity=True).sort_index()


def load_runs() -> dict[str, list[pd.DataFrame]]:
    """Condition -> one frame per complete seed, all aligned to the same expressions."""
    sam = frame(json.loads((RESULTS / "baseline_dev.json").read_text()))
    assert len(sam) == EXPRESSIONS
    runs = {"sam": [sam]}
    for cond, stem in TRAINED.items():
        runs[cond] = []
        for seed in SEEDS:
            path = RESULTS / f"sam3sp_{stem}{f'_s{seed}' if seed else ''}.json"
            if not path.exists():
                print(f"missing     {path.name}")
                continue
            try:
                run = json.loads(path.read_text())
            except json.JSONDecodeError:  # a training job is still writing it
                print(f"unfinished  {path.name}")
                continue
            if len(run.get("records", [])) != EXPRESSIONS or run["steps"] != STEPS:
                print(f"incomplete  {path.name}")
                continue
            assert run["cond"] == stem and run["seed"] == seed, path.name
            df = frame(run["records"])
            assert df.index.equals(sam.index) and (df["relation"] == sam["relation"]).all(), path.name
            runs[cond].append(df)
            print(f"used        {path.name}")
    return runs


def giou(df: pd.DataFrame, relations: tuple[str, ...]) -> float:
    return float(df.loc[df["relation"].isin(relations), "iou_top"].mean())


def instance_choice(df: pd.DataFrame) -> float:
    counts = df.loc[df["relation"].isin(METRICS["OrdRel"]), "top1_bucket"].value_counts()
    return float(counts["correct"] / (counts["correct"] + counts["wrong instance"]))


def seed_values(runs: dict[str, list[pd.DataFrame]]) -> dict[str, dict[str, list[float]]]:
    return {
        cond: {m: [giou(df, rel) for df in dfs] for m, rel in METRICS.items()}
        | {"InstanceChoice": [instance_choice(df) for df in dfs]}
        for cond, dfs in runs.items()
    }


def paired_intervals(runs: dict[str, list[pd.DataFrame]]) -> dict[tuple[str, str], tuple[float, float, float]]:
    """Mean paired IoU difference on ordinal + relative with a 95% bootstrap interval over images."""
    sam = runs["sam"][0]
    keep = sam["relation"].isin(METRICS["OrdRel"]).to_numpy()
    images, image = np.unique(sam.loc[keep, "image_id"], return_inverse=True)
    iou = {c: np.mean([df["iou_top"].to_numpy()[keep] for df in dfs], axis=0) for c, dfs in runs.items() if dfs}
    # Number of times each image is drawn, per resample; the same resamples serve every comparison.
    draws = np.random.default_rng(SEED).multinomial(len(images), np.full(len(images), 1 / len(images)), RESAMPLES)
    sizes = draws @ np.bincount(image)
    out = {}
    for a, b in COMPARISONS:
        if a in iou and b in iou:
            diff = iou[a] - iou[b]
            lo, hi = np.percentile(draws @ np.bincount(image, weights=diff) / sizes, [2.5, 97.5])
            out[a, b] = float(diff.mean()), float(lo), float(hi)
    print(f"\nordinal + relative: {keep.sum()} expressions in {len(images)} images")
    return out


def write_numbers(values, intervals) -> None:
    lines = ["% Generated by paper/make_assets.py; do not edit."]

    def macro(name: str, text: str) -> None:
        lines.append(f"\\newcommand{{\\{name}}}{{{text}}}")

    print("\nmean (sample std over seeds)")
    print(f"{'':14s}" + "".join(f"{m:>18s}" for m in (*METRICS, "InstanceChoice")) + "  seeds")
    for cond in CONDS:
        cells = []
        for metric, v in values[cond].items():
            macro(f"{cond}{metric}N", str(len(v)))
            text = "-"
            if v:
                text = f"{np.mean(v):.3f}"
                macro(f"{cond}{metric}", text)
            if len(v) >= 2:
                std = f"{np.std(v, ddof=1):.3f}"
                macro(f"{cond}{metric}Std", std)
                text += f" ({std})"
            cells.append(f"{text:>18s}")
        n = len(values[cond]["OrdRel"])
        macro(f"{cond}Seeds", str(n))
        print(f"{cond:14s}" + "".join(cells) + f"  {n}")

    def signed(x: float) -> str:
        return f"\\ensuremath{{{x:+.3f}}}"

    print("\npaired gIoU difference on ordinal + relative [95% bootstrap interval over images]")
    for (a, b), (d, lo, hi) in intervals.items():
        name = f"{a}Minus{b.capitalize()}"
        macro(name, signed(d))
        macro(f"{name}Lo", signed(lo))
        macro(f"{name}Hi", signed(hi))
        macro(f"{name}CI", f"\\ensuremath{{[{lo:+.3f}, {hi:+.3f}]}}")
        print(f"{a} - {b}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    (FIGS / "numbers.tex").write_text("\n".join(lines) + "\n")


def save(fig, name: str) -> None:
    fig.savefig(FIGS / name, metadata={"CreationDate": None})
    plt.close(fig)


def diagnosis() -> None:
    probes = json.loads((RESULTS / "b1b_probes.json").read_text())
    patching = json.loads((RESULTS / "b1c_patching.json").read_text())
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.0, 2.35), width_ratios=(1.75, 1), layout="constrained")

    groups = {"All": probes["overall"]} | {r.capitalize(): probes["by_relation"][r] for r in ("absolute", "ordinal", "relative")}
    counts = [probes["test_expressions"], *(probes["n_by_relation"][r] for r in ("absolute", "ordinal", "relative"))]
    series = (("Chance", "chance", LIGHT), ("SAM 3's own score", "SAM3 score", GREY),
              ("Linear probe on SAM 3's frozen queries", "query, linear", GREEN))
    x, width = np.arange(len(groups)), 0.29
    print("\nreferent accuracy among same-category candidates")
    for k, (label, key, color) in enumerate(series):
        v = [g[key] for g in groups.values()]
        bars = left.bar(x + (k - 1) * width, v, width * 0.94, color=color, label=label)
        left.bar_label(bars, fmt="%.2f", padding=1, fontsize=8)
        print(f"{label:40s}" + "".join(f"  {g} {a:.3f}" for g, a in zip(groups, v)))
    left.set_xticks(x, [f"{g}\n($n$ = {n:,})" for g, n in zip(groups, counts)])
    left.tick_params(axis="x", length=0)
    left.set_ylim(0, 1.22)
    left.set_yticks(np.linspace(0, 1, 6))
    left.spines["left"].set_bounds(0, 1)
    left.set_ylabel("Referent accuracy")
    legend = left.legend(loc="upper left", bbox_to_anchor=(-0.01, 1.03), ncols=3, frameon=False, handlelength=0.9,
                         handletextpad=0.4, columnspacing=1.0, borderaxespad=0)
    legend.set_in_layout(False)
    left.set_title("(a) The information is there", loc="left", fontsize=9)

    routes = (("E", "Text → fusion\nencoder"), ("D", "Text → decoder"), ("S", "Text → scoring"))
    marks = (("sufficiency", "horizontal", "o"), ("sufficiency", "vertical", "^"),
             ("necessity", "horizontal", "o"), ("necessity", "vertical", "^"))
    names = {"horizontal": "left/right", "vertical": "top/bottom"}
    print("\nshare of the direction effect, median over cases")
    for k, (kind, axis, marker) in enumerate(marks):
        v = [patching["summary"][axis][f"{kind}_{r}_median"] for r, _ in routes]
        right.plot(v, np.arange(3) + (k - 1.5) * 0.17, marker, ms=5, mew=1, color="black",
                   mfc="black" if kind == "sufficiency" else "white", label=f"{kind.capitalize()}, {names[axis]}", clip_on=False)
        print(f"{kind} {axis}: " + "  ".join(f"{r} {a:+.3f}" for (r, _), a in zip(routes, v)))
    right.set_yticks(range(3), [label for _, label in routes])
    right.tick_params(axis="y", length=0)
    right.set_ylim(2.45, -0.45)
    right.set_xlim(-0.06, 1.06)
    right.set_xticks((0, 0.5, 1), ("0", "0.5", "1"))
    right.grid(axis="x", color="#E0E0E0", lw=0.6)
    right.set_axisbelow(True)
    right.set_xlabel("Share of the direction effect (median)")
    right.legend(loc="center", bbox_to_anchor=(0.53, 0.33), frameon=False, handletextpad=0.2, labelspacing=0.3)
    right.set_title("(b) It enters through one route", loc="left", fontsize=9)
    save(fig, "diagnosis.pdf")


def objective(values) -> None:
    rows = (("sam", "SAM 3", GREY), ("exh", "+ LoRA, exhaustive objective", ORANGE),
            ("ref", "+ LoRA, referring objective\n(SAM3-Sp)", BLUE))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.55), width_ratios=(1.5, 1), sharey=True, layout="constrained")
    for ax, metric, label in zip(axes, ("OrdRel", "InstanceChoice"), ("gIoU, ordinal + relative", "Instance-choice accuracy")):
        for y, (cond, _, color) in enumerate(rows):
            v = values[cond][metric]
            ax.barh(y, np.mean(v), 0.62, color=color)
            if cond in TRAINED:
                ax.plot(v, np.full(len(v), y), "o", ms=3.5, mfc="white", mec="black", mew=0.7)
            ax.annotate(f"{np.mean(v):.3f}", (max(v), y), xytext=(5, 0), textcoords="offset points", va="center")
        ax.set_xlabel(label)
        ax.set_xlim(0, 0.85)
        ax.set_xticks((0, 0.2, 0.4, 0.6, 0.8))
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(rows)), [label for _, label, _ in rows])
    axes[0].invert_yaxis()
    save(fig, "objective.pdf")


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    values = seed_values(runs)
    write_numbers(values, paired_intervals(runs))
    diagnosis()
    objective(values)


if __name__ == "__main__":
    main()
