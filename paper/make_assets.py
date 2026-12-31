"""Quantitative figures, the overview diagram and number macros of the paper, regenerated from results/.

    python3 paper/make_assets.py        (from the repo root)

Writes paper/figs/{overview,diagnosis,objective,relations,failures}.pdf and paper/figs/numbers.tex
and prints the numbers. Every complete seed of a trained condition is used (EXPRESSIONS records, STEPS
training steps, same expressions as the SAM 3 baseline); missing or unfinished files are listed
and skipped. Prediction everywhere = highest-scoring query.

numbers.tex: \\<cond><Metric>        mean over seeds
             \\<cond><Metric>Std     sample standard deviation, defined only with >= 2 seeds
             \\<cond>Seeds           number of seeds (SAM 3 has no training seed: 1)
             \\<cond><Metric>N       the same number, per metric
             \\<a>Minus<B>{,Lo,Hi,CI}  paired gIoU difference on ordinal + relative, 95% interval
  cond   = sam | concept | exh | onesigmoid | ref | refnonspatial | refall | ownnames | ownall | ownone | ownoneweighted
  Metric = OrdRel | Absolute | Nonspatial | AllSpatial (gIoU) | InstanceChoice (ordinal + relative)
A condition without any complete seed only gets its counts (0), so using its mean in the paper
fails to compile instead of printing a wrong value.
"""

import json
from itertools import pairwise
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SEED_RUNS = RESULTS / "gpu4"  # all seeds of the training comparison; which GPU trained which: docs/REPRODUCE.md
FIGS = ROOT / "paper/figs"

EXPRESSIONS = 9865
STEPS = 3000
RESAMPLES = 2000
SEED = 0
TRAINED = {
    "concept": "concept", "exh": "exhaustive", "onesigmoid": "one_sigmoid",
    "ref": "control", "refnonspatial": "control_nonspatial", "refall": "control_all",
    # SAM 3's published loss, each at its best of three learning rates (seed 0, experiments/LOG.md)
    "ownnames": "sam3loss_names_lr0.03", "ownall": "sam3loss_all_lr0.03",
    "ownone": "sam3loss_one", "ownoneweighted": "sam3loss_one_cls100",
}
ON_V100 = {"refall"}  # run last, on the V100s; the other conditions are in SEED_RUNS
SEEDS = (0, 1, 2, 3, 4)  # 3 and 4 exist only for `ownone` and `ownoneweighted`
CONDS = ("sam", *TRAINED)
METRICS = {
    "OrdRel": ("ordinal", "relative"),
    "Absolute": ("absolute",),
    "Nonspatial": ("non-spatial",),
    "AllSpatial": ("absolute", "ordinal", "relative"),
}
COMPARISONS = (
    *((c, "sam") for c in TRAINED),
    *(("ref", c) for c in TRAINED if c != "ref"),
)

GREY, ORANGE, BLUE, GREEN, LIGHT = "#7F7F7F", "#E69F00", "#0072B2", "#009E73", "#D0D0D0"
PALE_BLUE = "#8FC1E3"  # other variants trained towards the referent
OURS = "SAM 3-Sp"

SPLITS = (  # label, results/official directory, gIoU column
    ("RefCOCO val", "refcoco-val", "gIoU"), ("RefCOCO testA", "refcoco-testA", "gIoU"), ("RefCOCO testB", "refcoco-testB", "gIoU"),
    ("RefCOCO+ val", "refcoco+-val", "gIoU"), ("RefCOCO+ testA", "refcoco+-testA", "gIoU"), ("RefCOCO+ testB", "refcoco+-testB", "gIoU"),
    ("RefCOCOg val", "refcocog-val", "gIoU"), ("RefCOCOg test", "refcocog-test", "gIoU"),
    ("Ref-L4 val (box)", "refl4-val", "box gIoU"), ("Ref-L4 test (box)", "refl4-test", "box gIoU"),
    ("Templates", "geosynth-test", "gIoU"),
)
FEW = 50  # cells with fewer expressions are drawn pale
FAIL_IOU = 0.5
FAILURES = {"wrong instance": "#D55E00", "miss": "#332288", "partial mask": "#DDCC77", "wrong object": "#AA4499"}
INSTANCE_BINS = {"2": (2, 2), "3": (3, 3), "4": (4, 4), "5–6": (5, 6), "7+": (7, 99)}
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8.5,
    "axes.labelsize": 8.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42,
})


def frame(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(records)[["dataset", "sent_id", "image_id", "relation", "num_same_category", "iou_top", "top1_bucket"]]
    return df.set_index(["dataset", "sent_id"], verify_integrity=True).sort_index()


def load_runs() -> dict[str, list[pd.DataFrame]]:
    """Condition -> one frame per complete seed, all aligned to the same expressions."""
    sam = frame(json.loads((RESULTS / "baseline_dev.json").read_text()))
    assert len(sam) == EXPRESSIONS
    runs = {"sam": [sam]}
    for cond, stem in TRAINED.items():
        runs[cond] = []
        for seed in SEEDS:
            path = (RESULTS if cond in ON_V100 else SEED_RUNS) / f"sam3sp_{stem}{f'_s{seed}' if seed else ''}.json"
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
            assert run["cond"] == stem.split("_lr")[0] and run["seed"] == seed, path.name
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
    probes = json.loads((RESULTS / "linear_probes.json").read_text())
    patching = json.loads((RESULTS / "activation_patching.json").read_text())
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
    left.set_ylabel("Referent ranked first")
    legend = left.legend(loc="upper left", bbox_to_anchor=(-0.01, 1.03), ncols=3, frameon=False, handlelength=0.9,
                         handletextpad=0.4, columnspacing=1.0, borderaxespad=0)
    legend.set_in_layout(False)
    left.set_title("(a) Little is left unread", loc="left", fontsize=9)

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
    rows = [(c, label, color) for c, label, color in (
        ("concept", "Names, all", ORANGE),
        ("exh", "Expressions, all", ORANGE),
        ("onesigmoid", "Expressions, one (focal)", PALE_BLUE),
        ("ref", f"Expressions, one (softmax) = {OURS}", BLUE),
        ("refnonspatial", "Non-spatial expressions, one (softmax)", PALE_BLUE),
    ) if values[c]["OrdRel"]]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 0.72 + 0.25 * len(rows)), width_ratios=(1.4, 1), sharey=True, layout="constrained")
    for ax, metric, label in zip(axes, ("OrdRel", "InstanceChoice"), ("gIoU, ordinal + relative", "Instance choice, ordinal + relative")):
        reference = values["sam"][metric][0]
        for y, (cond, _, color) in enumerate(rows):
            v = values[cond][metric]
            ax.barh(y, np.mean(v), 0.62, color=color)
            ax.plot(v, np.full(len(v), y), "o", ms=3.5, mfc="white", mec="black", mew=0.7, zorder=4)
            ax.annotate(f"{np.mean(v):.3f}", (0, y), xytext=(4, 0), textcoords="offset points", va="center",
                        color="white" if color == BLUE else "black")
        ax.axvline(reference, color="#404040", lw=1, ls=(0, (4, 2)), zorder=3)
        ax.annotate(f"SAM 3: {reference:.3f}", (reference, 1), xycoords=("data", "axes fraction"), xytext=(0, 2),
                    textcoords="offset points", ha="center", va="bottom", color="#404040")
        ax.set_xlabel(label)
        ax.set_xlim(0, 0.85)
        ax.set_xticks((0, 0.2, 0.4, 0.6, 0.8))
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(rows)), [label for _, label, _ in rows])
    axes[0].set_ylim(len(rows) - 0.5, -0.5)
    save(fig, "objective.pdf")


def relations() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.35), sharey=True, layout="constrained")
    names = [label.rsplit(" ")[0] for label, _, _ in SPLITS]
    ys = np.cumsum([0] + [1.0 if a == b else 1.5 for a, b in pairwise(names)])
    print(f"\nofficial splits, SAM 3 -> {OURS} (* fewer than {FEW} expressions)")
    for (label, folder, column), y in zip(SPLITS, ys):
        table = pd.read_csv(RESULTS / "official" / folder / "table.csv").set_index(["method", "subset"])
        cells = []
        for ax, relation in zip(axes, ("absolute", "ordinal", "relative")):
            sam, ours = (table.loc[(m, relation), column] for m in ("sam3", "sam3sp"))
            n = int(table.loc[("sam3", relation), "n"])
            assert n == table.loc[("sam3sp", relation), "n"]
            alpha = 0.3 if n < FEW else 1
            ax.plot((sam, ours), (y, y), color="#B0B0B0", lw=1.4, alpha=alpha, zorder=1, solid_capstyle="butt")
            ax.plot(sam, y, "o", ms=4.5, mew=0, color=GREY, alpha=alpha)
            ax.plot(ours, y, "o", ms=4.5, mew=0, color=BLUE, alpha=alpha)
            cells.append(f"{relation} {sam:.3f} -> {ours:.3f} (n={n}{'*' if n < FEW else ''})")
        print(f"{label:18s}" + "  ".join(cells))
    for ax, relation in zip(axes, ("Absolute", "Ordinal", "Relative")):
        ax.set_title(relation, loc="left", fontsize=9)
        ax.set_xlim(0.2, 0.9)
        ax.set_xticks((0.2, 0.4, 0.6, 0.8))
        ax.set_xlabel("gIoU")
        ax.grid(axis="x", color="#E8E8E8", lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(ys, [label for label, _, _ in SPLITS], fontsize=8)
    axes[0].set_ylim(ys[-1] + 0.6, -1.3)
    # Name the two models once, on the first row of the first panel.
    first = pd.read_csv(RESULTS / "official" / SPLITS[0][1] / "table.csv").set_index(["method", "subset"])["gIoU"]
    axes[0].annotate("SAM 3", (first["sam3", "absolute"], 0), xytext=(3, 4), textcoords="offset points", ha="right", va="bottom", color=GREY)
    axes[0].annotate(OURS, (first["sam3sp", "absolute"], 0), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", color=BLUE)
    save(fig, "relations.pdf")


def failures(runs: dict[str, list[pd.DataFrame]]) -> None:
    released = frame(json.loads((RESULTS / "sam3sp_control.json").read_text())["records"])  # the model of the official evaluation
    sam, keep = runs["sam"][0], runs["sam"][0]["relation"].isin(METRICS["OrdRel"])
    before, after = sam.loc[keep, "top1_bucket"], released.loc[keep, "top1_bucket"]
    gained, lost = (before != "correct") & (after == "correct"), (before == "correct") & (after != "correct")
    print(f"\nreleased model, ordinal + relative: {gained.sum()} newly correct, by SAM 3's outcome "
          f"{before[gained].value_counts().to_dict()}; {lost.sum()} newly wrong")
    silent = pd.DataFrame(json.loads((RESULTS / "baseline_dev.json").read_text()))
    silent = silent[silent["thresholded_bucket"] == "nothing"]
    per_image = (silent["top1_bucket"] == "correct").groupby(silent["image_id"]).agg(["sum", "size"]).to_numpy()
    draws = per_image[np.random.default_rng(SEED).integers(0, len(per_image), (RESAMPLES, len(per_image)))].sum(1)
    lo, hi = np.percentile(draws[:, 0] / draws[:, 1], [2.5, 97.5])
    print(f"SAM 3 silent on {len(silent)} expressions; best query correct in "
          f"{(silent['top1_bucket'] == 'correct').mean():.3f} [{lo:.3f}, {hi:.3f}]")
    models = (("SAM 3", runs["sam"][0], GREY), (OURS, released, BLUE))
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.0, 2.2), width_ratios=(1.75, 1), layout="constrained")
    print("\nfailures (IoU < 0.5) on all development expressions")
    for y, (name, df, color) in enumerate(models):
        failed = df[df["iou_top"] < FAIL_IOU]
        counts = failed["top1_bucket"].value_counts()
        assert set(counts.index) == set(FAILURES)
        start = 0.0
        for kind, shade in FAILURES.items():
            share = 100 * counts[kind] / len(df)
            left.barh(y, share, 0.5, left=start, color=shade, edgecolor="white", lw=0.6, label=kind.capitalize() if y == 0 else None)
            left.annotate(f"{counts[kind]:,}", (start + share / 2, y - 0.25), xytext=(0, 1), textcoords="offset points",
                          ha="center", va="bottom", fontsize=7.5)
            start += share
        left.annotate(f"{len(failed):,} ({start:.1f}%)", (start, y), xytext=(4, 0), textcoords="offset points", va="center")
        print(f"{name}: {len(failed)} of {len(df)} = {start:.1f}%: " + ", ".join(f"{k} {counts[k]}" for k in FAILURES))

        same = df["num_same_category"]
        groups = [df[same.between(lo, hi)] for lo, hi in INSTANCE_BINS.values()]
        assert sum(map(len, groups)) == len(df)
        rates = [100 * (g["iou_top"] < FAIL_IOU).mean() for g in groups]
        right.plot(range(len(groups)), rates, "-o", ms=4, lw=1.4, color=color)
        right.annotate(name, (len(groups) - 1, rates[-1]), xytext=(0, 6), textcoords="offset points", ha="right", va="bottom", color=color)
        print("  by instances of the category: " + "  ".join(f"{b}: {r:.1f}% (n={len(g)})" for b, r, g in zip(INSTANCE_BINS, rates, groups)))
    left.set_yticks((0, 1), [name for name, _, _ in models])
    left.tick_params(axis="y", length=0)
    left.set_ylim(1.4, -0.95)
    left.set_xlim(0, 45)
    left.set_xlabel("Failed expressions (%)")
    left.legend(loc="upper left", bbox_to_anchor=(-0.01, 1.02), ncols=4, frameon=False, handlelength=0.9, handletextpad=0.4,
                columnspacing=0.9, borderaxespad=0)
    left.set_title("(a)", loc="left", fontsize=9)
    right.set_xticks(range(len(INSTANCE_BINS)), INSTANCE_BINS)
    right.set_xlabel("Instances of the category in the image")
    right.set_ylabel("Failure rate (%)")
    right.set_ylim(0, 60)
    right.set_title("(b)", loc="left", fontsize=9)
    save(fig, "failures.pdf")


def mark(ax, x: float, y: float, correct: bool, color: str) -> None:
    """A tick, or a small pale cross, centred at (x, y)."""
    style = {"solid_capstyle": "round", "solid_joinstyle": "round"}
    if correct:
        ax.plot((x - 0.075, x - 0.02, x + 0.09), (y, y - 0.06, y + 0.08), color=color, lw=2.2, **style)
    else:
        for sign in (-1, 1):
            ax.plot((x - 0.04, x + 0.04), (y - 0.04 * sign, y + 0.04 * sign), color="#B0B0B0", lw=1.2, **style)


def cup(ax, x: float, y: float, fill: str) -> None:
    """A steaming mug standing on y, body centred at x."""
    ink = "#404040"
    ax.add_patch(Arc((x + 0.115, y + 0.13), 0.13, 0.14, theta1=-90, theta2=90, color=ink, lw=1.2))
    ax.add_patch(FancyBboxPatch((x - 0.09, y + 0.025), 0.18, 0.2, boxstyle="round,pad=0.025,rounding_size=0.04", fc=fill, ec=ink, lw=0.9))
    t = np.linspace(0, 1, 20)
    for dx in (-0.045, 0.045):
        ax.plot(x + dx + 0.014 * np.sin(2 * np.pi * t), y + 0.29 + 0.09 * t, color="#A0A0A0", lw=0.8)


def overview() -> None:
    """Drawn on one axes whose unit is the inch, so sizes are print sizes."""
    width, height = 7.0, 2.4
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(0, height))
    ax.axis("off")
    ink, frozen, tuned = "#404040", ("#F2F2F2", GREY, 0.8), ("#DCEBF6", BLUE, 1.3)
    w, h, low, high = 0.8, 0.58, 0.62, 1.5  # box size; bottoms of the image row and the text row
    xs = [0.06 + k * (w + 0.21) for k in range(5)]  # columns; the last one is the output
    middle, bus = low + h / 2, high + h / 2
    center = xs[0] + w / 2

    def box(x: float, y: float, title: str, note: str = "", style: tuple = frozen) -> None:
        fill, edge, lw = style
        ax.add_patch(FancyBboxPatch((x + 0.04, y + 0.04), w - 0.08, h - 0.08, boxstyle="round,pad=0.04", fc=fill, ec=edge, lw=lw))
        ax.text(x + w / 2, y + h / 2 + (0.1 if note else 0), title, ha="center", va="center", linespacing=0.95)
        if note:
            ax.text(x + w / 2, y + 0.12, note, ha="center", va="center", fontsize=8, color=edge if style is tuned else ink,
                    weight="bold" if style is tuned else "normal")

    def arrow(start: tuple[float, float], end: tuple[float, float]) -> None:
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=7, lw=1, color=ink, shrinkA=0, shrinkB=0))

    ax.text(0.02, 2.3, "(a)", va="center", fontsize=9)
    ax.plot((center + 0.16, center, center), (2.3, 2.3, 2.2), color=ink, lw=1, solid_joinstyle="miter")
    arrow((center, 2.25), (center, high + h))
    ax.text(center + 0.2, 2.3, "“the second cup from the left”", va="center", style="italic")
    ax.text(center, 0.29, "image", ha="center", va="center", style="italic")
    arrow((center, 0.37), (center, low))

    ax.plot((xs[0] + w, xs[3] + w / 2), (bus, bus), color=ink, lw=1)
    for k, x in enumerate(xs[1:4], start=1):
        arrow((x + w / 2, bus), (x + w / 2, low + h))
        ax.text(x + w / 2, bus, str(k), ha="center", va="center", color="white", bbox={"boxstyle": "circle,pad=0.22", "fc": ink, "ec": "none"})
    ax.text(xs[2] + w / 2, bus + 0.24, "the text enters in three places", ha="center", va="center")
    for a, b in pairwise(xs):
        arrow((a + w, middle), (b, middle))

    box(xs[0], high, "Text\nencoder", "LoRA, rank 1", tuned)
    box(xs[0], low, "Image\nencoder")
    box(xs[1], low, "Fusion\nencoder", "LoRA, rank 9", tuned)
    box(xs[2], low, "Decoder\n200 queries,\npresence")
    box(xs[3], low, "Scoring\nhead")
    ax.text(xs[4] + 0.04, middle, "200 masks\nwith scores", va="center", linespacing=1.0)
    for x, (fill, edge, lw), label in ((xs[1], frozen, "frozen"), (xs[2] - 0.3, tuned, "frozen, plus trained LoRA (0.5M parameters)")):
        ax.add_patch(FancyBboxPatch((x + 0.02, 0.245), 0.13, 0.09, boxstyle="round,pad=0.02", fc=fill, ec=edge, lw=lw))
        ax.text(x + 0.23, 0.285, label, va="center")

    left = 5.1
    ax.plot((left - 0.12,) * 2, (0.1, 2.36), color=LIGHT, lw=0.8)
    ax.text(left, 2.3, "(b)", va="center", fontsize=9)
    ax.text(left + 0.22, 2.3, "Which cups count as correct?", va="center")
    for base, title, correct, color, text_color in (
        (1.42, "All instances", (0, 1, 2, 3), ORANGE, "#9A6A00"), (0.36, "The referent", (1,), BLUE, BLUE),
    ):
        ax.text(left + 0.02, base + 0.57, title, va="center", color=text_color, weight="bold")
        for k in range(4):
            x = left + 0.2 + 0.46 * k
            cup(ax, x, base, "#DCEBF6" if k in correct and color == BLUE else "#FBEBCB" if k in correct else "white")
            mark(ax, x, base - 0.15, k in correct, color)
    save(fig, "overview.pdf")


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    values = seed_values(runs)
    write_numbers(values, paired_intervals(runs))
    overview()
    diagnosis()
    objective(values)
    relations()
    failures(runs)


if __name__ == "__main__":
    main()
