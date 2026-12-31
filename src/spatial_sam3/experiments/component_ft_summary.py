"""Summarize the component_ft sweep: per component, the learning rate with the best dev gIoU on
ordinal + relative expressions, compared with plain SAM3 on the same dev set.

    python3 -m spatial_sam3.experiments.component_ft_summary   (CPU only; reads results/)
"""

import json
from collections import defaultdict

from spatial_sam3.paths import RESULTS_DIR

COMPONENTS = ("text", "fusion", "decoder", "scoring")
CELLS = [
    (d, r)
    for d in ("refcoco", "refcoco+", "refcocog")
    for r in ("absolute", "ordinal", "relative", "non-spatial")
]
OUT_MD = RESULTS_DIR / "component_ft_summary.md"


def weighted(summary: list[dict], relations: set[str], key: str = "gIoU") -> float:
    rows = [r for r in summary if r["relation"] in relations]
    return sum(r[key] * r["n"] for r in rows) / sum(r["n"] for r in rows)


def instance_choice(summary: list[dict], relations: set[str]) -> float:
    """correct / (correct + wrong instance): how often the top-1 is the referent when it lands
    on an instance of the referent's category. Comparable to `linear_probes`; unlike the
    wrong-instance rate it does not rise when misses turn into detections."""
    correct = weighted(summary, relations, "top1: correct")
    return correct / (correct + weighted(summary, relations, "top1: wrong instance"))


def main() -> None:
    baseline = defaultdict(list)
    for rec in json.loads((RESULTS_DIR / "baseline_dev.json").read_text()):
        baseline[(rec["dataset"], rec["relation"])].append(rec)
    base_summary = [
        {"dataset": d, "relation": r, "n": len(v), "gIoU": sum(x["iou_top"] for x in v) / len(v),
         "top1: correct": sum(x["top1_bucket"] == "correct" for x in v) / len(v),
         "top1: wrong instance": sum(x["top1_bucket"] == "wrong instance" for x in v) / len(v)}
        for (d, r), v in baseline.items()
    ]
    runs = {}
    for c in COMPONENTS:
        candidates = [json.loads(p.read_text()) for p in RESULTS_DIR.glob(f"component_ft_{c}_multi_lr*.json")]
        if candidates:
            runs[c] = max(candidates, key=lambda run: weighted(run["summary"], {"ordinal", "relative"}))

    def cell(summary, d, r, key="gIoU"):
        return next(x[key] for x in summary if x["dataset"] == d and x["relation"] == r)

    header = "| method | lr | rank / params | ord+rel gIoU | ord+rel instance choice | " + " | ".join(f"{d} {r[:3]}" for d, r in CELLS) + " |"
    lines = [header, "|---|---|---|---:|---:|" + "---:|" * len(CELLS)]
    entries = [("plain SAM3", None, base_summary)] + [(c, run, run["summary"]) for c, run in runs.items()]
    for name, run, summary in entries:
        lr = f"{run['lr']:g}" if run else "—"
        size = f"{run['rank']} / {run['trainable_params']:,}" if run else "—"
        vals = [f"{cell(summary, d, r):.3f}" for d, r in CELLS]
        lines.append(
            f"| {name} | {lr} | {size} | {weighted(summary, {'ordinal', 'relative'}):.3f} | "
            f"{instance_choice(summary, {'ordinal', 'relative'}):.3f} | " + " | ".join(vals) + " |"
        )
    OUT_MD.write_text(
        "# LoRA on one component at a time (multi-positive loss, budget 262,144, best lr per component)\n\n"
        + "\n".join(lines)
        + "\n"
    )
    print(OUT_MD.read_text())


if __name__ == "__main__":
    main()
