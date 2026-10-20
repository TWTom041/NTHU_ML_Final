"""Generate report figures from results/*.md (run from repo root).

python report/figs/make_figs.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})


def md_table(path, first_header):
    """Return the first markdown table whose header starts with `first_header` as list of row lists."""
    rows, active = [], False
    for line in (ROOT / path).read_text().splitlines():
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if not active and cells[0] == first_header:
                active, rows = True, [cells]
            elif active and not set(cells[0]) <= set("-:"):
                rows.append(cells)
        elif active:
            break
    return rows


def lookup(rows, key):
    return next(r for r in rows if r[0] == key)


def fig_b1a():
    t = md_table("results/b1a_prompt_sensitivity.md", "metric")
    prompts = [h.replace("{x}", "X") for h in t[0][1:]]
    cats = [("both", "both"), ("referent only", "referent only"), ("other only", "other only"), ("neither", "nothing")]
    colors = ["#d62728", "#2ca02c", "#ff7f0e", "#7f7f7f"]
    fig, ax = plt.subplots(figsize=(3.3, 2.0))
    left = [0.0] * len(prompts)
    for (key, label), c in zip(cats, colors):
        vals = [float(v) for v in lookup(t, f"returned @0.5: {key}")[1:]]
        ax.barh(range(len(prompts)), vals, left=left, color=c, label=label)
        left = [a + b for a, b in zip(left, vals)]
    ax.set_yticks(range(len(prompts)), prompts)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("fraction of cases (SAM3 output at score 0.5)")
    ax.legend(ncol=4, fontsize=6, loc="lower center", bbox_to_anchor=(0.35, 1.0), frameon=False, columnspacing=0.8, handlelength=1.2)
    fig.tight_layout()
    fig.savefig(OUT / "b1a_outcomes.pdf")


def fig_b1c():
    t = md_table("results/b1c_patching.md", "")
    fig, ax = plt.subplots(figsize=(3.3, 1.7))
    routes = ["E", "D", "S"]
    names = ["E: text→fusion", "D: text→decoder", "S: text→scoring"]
    names = [n.replace(": ", ":\n") for n in names]
    w = 0.2
    for i, (kind, side, c) in enumerate(
        [("sufficiency", 1, "#1f77b4"), ("sufficiency", 2, "#aec7e8"), ("necessity", 1, "#d62728"), ("necessity", 2, "#ff9896")]
    ):
        vals = [float(lookup(t, f"{kind} {r}, median")[side]) for r in routes]
        lab = f"{kind} ({'horiz.' if side == 1 else 'vert.'})"
        ax.bar([x + (i - 1.5) * w for x in range(3)], vals, w, color=c, label=lab)
    ax.set_xticks(range(3), names)
    ax.set_ylabel("median fraction of\nmargin change")
    ax.set_ylim(-0.1, 1.05)
    ax.axhline(0, color="k", lw=0.5)
    ax.legend(fontsize=6, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(OUT / "b1c_patching.pdf")


def fig_b1d():
    t = md_table("results/b1d_summary.md", "method")
    names = {"plain SAM3": "SAM3", "text": "text (L1)", "fusion": "fusion (L2)", "decoder": "decoder (L3)", "scoring": "scoring (L3)"}
    rows = t[1:]
    fig, axes = plt.subplots(1, 2, figsize=(3.3, 1.7))
    for ax, col, title, lo in [(axes[0], 3, "ord+rel gIoU", 0.38), (axes[1], 4, "ord+rel instance choice", 0.55)]:
        vals = [float(r[col]) for r in rows]
        colors = ["#7f7f7f", "#1f77b4", "#1f77b4", "#ff7f0e", "#ff7f0e"]
        ax.bar(range(len(rows)), vals, color=colors)
        ax.set_xticks(range(len(rows)), [names[r[0]] for r in rows], rotation=45, ha="right")
        ax.set_ylim(lo, max(vals) + 0.03)
        ax.set_title(title, fontsize=8)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.003, f"{v:.3f}", ha="center", fontsize=5.5)
    fig.tight_layout()
    fig.savefig(OUT / "b1d_components.pdf")


if __name__ == "__main__":
    fig_b1a()
    fig_b1c()
    fig_b1d()
