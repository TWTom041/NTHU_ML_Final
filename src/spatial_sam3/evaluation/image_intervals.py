"""95% intervals for the official comparisons in the paper, resampling images: expressions of one
image are not independent, so the intervals over expressions in `g_table` are slightly narrow.

Reads the committed per-expression results; needs the datasets for the image ids, but no GPU.

    uv run python -m spatial_sam3.evaluation.image_intervals      # results/official/image_intervals.md
"""

import json

import numpy as np
import pandas as pd

from spatial_sam3.evaluation import benchmarks
from spatial_sam3.paths import RESULTS_DIR

OUT_DIR = RESULTS_DIR / "official"
REFCOCO = ("refcoco-val", "refcoco-testA", "refcoco-testB", "refcoco+-val", "refcoco+-testA", "refcoco+-testB", "refcocog-val", "refcocog-test")
REFL4 = ("refl4-val", "refl4-test")
METHODS = ("sam3", "sam3sp", "final")
RESAMPLES = 10_000


def interval(difference: np.ndarray, image_id: np.ndarray) -> tuple[float, float]:
    """95% bootstrap interval of the mean difference, resampling images with all their expressions."""
    per_image = pd.DataFrame({"d": difference, "i": image_id}).groupby("i")["d"].agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(0)
    means = np.empty(RESAMPLES)
    for k in range(RESAMPLES):
        total, count = per_image[rng.integers(0, len(per_image), len(per_image))].sum(0)
        means[k] = total / count
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def load(names, metric: str) -> pd.DataFrame:
    """One row per expression: image, relation and the metric of every method."""
    frames = []
    for name in names:
        bench = benchmarks.resolve(name)[0]
        table = bench.expressions().set_index(bench.id_column)[["image_id"]]
        for method in METHODS:
            records = pd.DataFrame(json.loads((OUT_DIR / name / f"{method}.json").read_text())["records"]).set_index(bench.id_column)
            table = table.join(records[metric].rename(method), how="inner")
        frames.append(table.join(records["relation"]).assign(benchmark=name).rename_axis("id").reset_index())
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    refcoco, refl4 = load(REFCOCO, "iou"), load(REFL4, "box_iou")
    ordrel = refcoco[refcoco["relation"].isin(["ordinal", "relative"])]
    rows = [
        ("SAM 3-Sp - SAM 3, RefCOCO/+/g, ordinal + relative", ordrel["sam3sp"] - ordrel["sam3"], ordrel["image_id"]),
        ("SAM 3-Sp with the rule for near - SAM 3-Sp, same expressions", ordrel["final"] - ordrel["sam3sp"], ordrel["image_id"]),
        ("SAM 3-Sp - SAM 3, Ref-L4 (box IoU)", refl4["sam3sp"] - refl4["sam3"], refl4["image_id"]),
    ]
    by_expression = refcoco.set_index(["benchmark", "id"])
    for size, file in (("8B", "agent_sample.json"), ("27B", "agent_sample_27b.json")):
        agent = pd.DataFrame(json.loads((OUT_DIR / file).read_text())["records"])
        ours = by_expression.loc[pd.MultiIndex.from_frame(agent[["benchmark", "sent_id"]])].reset_index(drop=True)
        for label, keep in (("all sessions", agent["status"].notna()), ("completed sessions", agent["status"] == "ok")):
            rows.append((f"SAM 3-Sp - Agent {size}, {label}", (ours["sam3sp"] - agent["iou"])[keep], ours["image_id"][keep]))
    lines = ["# Official comparisons: 95% intervals resampling images", "", "| Difference in gIoU | Expressions | Images | Mean | 95% interval |", "|---|---:|---:|---:|---|"]
    for label, difference, image_id in rows:
        low, high = interval(difference.to_numpy(), image_id.to_numpy())
        lines.append(f"| {label} | {len(difference)} | {image_id.nunique()} | {difference.mean():+.3f} | [{low:+.3f}, {high:+.3f}] |")
    (OUT_DIR / "image_intervals.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
