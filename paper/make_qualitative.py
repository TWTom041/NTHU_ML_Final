"""Qualitative figures on real dev expressions: SAM 3 against SAM3-Sp, and SAM3-Sp's own failures.

    CPUS=4 MEM=16G TIME=20 scripts/art2 uv run python paper/make_qualitative.py

Writes paper/figs/qualitative.pdf and paper/figs/qualitative_failures.pdf from the stored masks in $ML_ROOT/runs/diagnose/masks.jsonl.

Selection rule of qualitative.pdf
  Pool: ordinal and relative dev expressions with >= 3 instances of the referent's category (COCO)
  whose stored `final` mask is SAM3-Sp's own top-1 (IoU equal to results/sam3sp_control.json within
  1e-3 and not routed to geometry rules).
  Legibility: referent >= 2% of the image, sentence <= 8 words, landscape image (width / height
  1.25 to 1.6, so that all panels have the same size), and both predicted masks visible as one
  region (>= 1% of the image, largest connected component >= 90% of the mask). The last filter
  leaves out empty and speckled masks. SAM 3 can still be wrong by mask extent (right instance,
  IoU < 0.5): the printed top-1 bucket tells which kind of error each example shows.
  The pool is shuffled once with SEED and read in order, each image used at most once:
    first 2 ordinal and first 2 relative expressions with SAM 3 IoU < 0.5 and SAM3-Sp IoU >= 0.8,
    then the first expression of either type with both IoUs < 0.5.
  Expressions in DOUBTFUL were passed over by hand and the next one in the shuffled order taken: their
  label or phrase does not settle which mask is right. Whether a model was right played no role.

Selection rule of qualitative_failures.pdf
  Same pool, legibility filters (one visible region: SAM3-Sp's mask only) and seeded shuffle.
  Read in order, each image at most once and none from qualitative.pdf: the first expressions with
  SAM3-Sp IoU < 0.5 of each of its three most frequent failure types, as many as FAILURE_TYPES says.
"""

import json
import textwrap

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from pycocotools import mask as mask_utils
from scipy import ndimage

from spatial_sam3.data import refcoco
from spatial_sam3.experiments.baseline_dev import dev_expressions
from spatial_sam3.paths import ML_ROOT, REPO_ROOT, RESULTS_DIR

MASKS = ML_ROOT / "runs/diagnose/masks.jsonl"
FIGS = REPO_ROOT / "paper/figs"
SEED = 0
FAIL, RIGHT = 0.5, 0.8
DOUBTFUL = {  # (dataset, sent_id): why
    ("refcoco", 3397): "phrase names the jacket, label is the person",
    ("refcoco", 57386): "unclear how the elephants are counted from the bottom",
    ("refcoco", 22340): "phrase names the tire, label is the front of the motorcycle",
    ("refcoco", 120007): "phrase names the plant, label includes its pot",
    ("refcoco+", 21523): "the picture shows the same plate twice, label is on one copy only",
}
FAILURE_TYPES = {"wrong instance": 3, "partial mask": 1, "miss": 1}

WIDTH = 7.0  # inches
PANEL_PX = 400
COLORS = 200  # per panel; palette images keep the PDF small
GREY, BLUE, YELLOW = "#7F7F7F", "#0072B2", "#F0E442"
LIGHT_GREY = "#E6E6E6"  # SAM 3's masks: mid grey disappears on a dimmed photograph
KEYS = ["dataset", "sent_id"]
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8.5, "pdf.fonttype": 42})


def unrle(counts: str, height: int, width: int) -> np.ndarray:
    return mask_utils.decode({"size": [height, width], "counts": counts.encode()}).astype(bool)


def one_region(mask: np.ndarray) -> bool:
    if mask.mean() < 0.01:
        return False
    labels, _ = ndimage.label(mask)
    return np.bincount(labels[mask]).max() >= 0.9 * mask.sum()


def load_pool() -> pd.DataFrame:
    dev = dev_expressions()
    dev["sent_id"] = dev["sent_id"].astype(int)
    base = pd.DataFrame(json.loads((RESULTS_DIR / "baseline_dev.json").read_text()))[[*KEYS, "num_same_category", "iou_top", "top1_bucket"]]
    ours = pd.DataFrame(json.loads((RESULTS_DIR / "sam3sp_control.json").read_text())["records"])[[*KEYS, "iou_top", "top1_bucket"]]
    with MASKS.open() as fh:
        masks = pd.DataFrame([
            {"dataset": m["dataset"], "sent_id": m["sent_id"], "sam_rle": m["sam3_top1"]["rle"], "sam_iou": m["sam3_top1"]["iou"],
             "ours_rle": m["final"]["rle"], "ours_iou": m["final"]["iou"], "route": m["final"]["route"]}
            for m in map(json.loads, fh)
        ])
    df = dev.merge(base.rename(columns={"iou_top": "sam_record"}), on=KEYS, validate="one_to_one")
    df = df.merge(ours.rename(columns={"iou_top": "ours_record", "top1_bucket": "ours_bucket"}), on=KEYS, validate="one_to_one")
    df = df.merge(masks, on=KEYS, validate="one_to_one")
    df = df[df["relation"].isin(("ordinal", "relative")) & (df["num_same_category"] >= 3)]
    print(f"ordinal + relative, >= 3 instances: {len(df)}; routes {df['route'].value_counts().to_dict()}")
    df = df[((df["ours_iou"] - df["ours_record"]).abs() < 1e-3) & ((df["sam_iou"] - df["sam_record"]).abs() < 1e-3)]
    df = df[~df["route"].str.contains("rule", case=False)]
    print(f"stored masks are SAM 3's and SAM3-Sp's own top-1: {len(df)}")
    area = [refcoco.decode_mask(r.segmentation, r.height, r.width).mean() for r in df.itertuples()]
    aspect = df["width"] / df["height"]
    df = df[(np.array(area) >= 0.02) & (df["sentence"].str.split().str.len() <= 8) & aspect.between(1.25, 1.6)]
    print(f"legible referent, sentence and image shape: {len(df)}")
    for model in ("sam", "ours"):
        df[f"{model}_visible"] = [one_region(unrle(c, r.height, r.width)) for r, c in zip(df.itertuples(), df[f"{model}_rle"])]
    return df


def shuffled(pool: pd.DataFrame) -> pd.DataFrame:
    """The pool in its fixed random order; DOUBTFUL is dropped afterwards, so the others keep their place."""
    pool = pool.sample(frac=1, random_state=SEED)
    return pool[[key not in DOUBTFUL for key in zip(pool["dataset"], pool["sent_id"])]]


def take(subset: pd.DataFrame, n: int, used: set[int]) -> list:
    """First n rows whose image is not used yet; marks their images as used."""
    chosen = []
    for r in subset.itertuples():
        if len(chosen) < n and r.image_id not in used:
            chosen.append(r)
            used.add(r.image_id)
    assert len(chosen) == n
    return chosen


def select_comparison(df: pd.DataFrame, used: set[int]) -> list:
    pool = shuffled(df[df["sam_visible"] & df["ours_visible"]])
    fixed = (pool["sam_iou"] < FAIL) & (pool["ours_iou"] >= RIGHT)
    both = (pool["sam_iou"] < FAIL) & (pool["ours_iou"] < FAIL)
    print(f"both predictions one visible region: {len(pool)}; SAM 3 wrong and SAM3-Sp right: {fixed.sum()}; both wrong: {both.sum()}")
    return [
        *take(pool[fixed & (pool["relation"] == "ordinal")], 2, used),
        *take(pool[fixed & (pool["relation"] == "relative")], 2, used),
        *take(pool[both], 1, used),
    ]


def select_failures(df: pd.DataFrame, used: set[int]) -> list:
    pool = shuffled(df[df["ours_visible"]])
    pool = pool[pool["ours_iou"] < FAIL]
    print(f"SAM3-Sp failures with one visible region: {len(pool)}: {pool['ours_bucket'].value_counts().to_dict()}")
    return [r for kind, n in FAILURE_TYPES.items() for r in take(pool[pool["ours_bucket"] == kind], n, used)]


def panel(ax, image: Image.Image, pred: np.ndarray, gt: np.ndarray, color: str) -> None:
    """Prediction = undimmed, tinted region with a coloured edge; ground truth = thin yellow line."""
    h, w = pred.shape
    size = (PANEL_PX, round(PANEL_PX * h / w))
    small = np.asarray(image.resize(size, Image.LANCZOS), dtype=float)
    inside = np.asarray(Image.fromarray(pred).resize(size, Image.NEAREST))[..., None]
    tint = np.array(matplotlib.colors.to_rgb(color)) * 255
    shown = np.where(inside, 0.6 * small + 0.4 * tint, 0.45 * small)
    shown = Image.fromarray(shown.astype(np.uint8)).quantize(COLORS, dither=Image.Dither.NONE).convert("RGB")
    ax.imshow(shown, extent=(0, w, h, 0), interpolation="none")
    for mask, edge, lw in ((pred, color, 1.6), (gt, YELLOW, 0.7)):
        padded = np.pad(mask, 1).astype(float)
        if mask.any():
            ax.contour(np.arange(w + 2) - 0.5, np.arange(h + 2) - 0.5, padded, levels=[0.5], colors=edge, linewidths=lw)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(False)


def draw(chosen: list, rows: tuple, name: str, split: float = 0, notes: list[str] | None = None) -> None:
    """One column per expression, one row per (label, label colour, mask colour, RLE field) of `rows`.
    split: extra space before the last column. notes: a line under each column."""
    n = len(chosen)
    titles = ["\n".join(textwrap.wrap(f"“{r.sentence}”", 25)) for r in chosen]
    left, gap = 0.2, 0.05
    top = 0.08 + 0.135 * max(t.count("\n") + 1 for t in titles)
    bottom = 0.18 if notes else 0
    panel_w = (WIDTH - left - gap * (n - 1) - split) / n
    panel_h = panel_w * 0.75
    height = bottom + len(rows) * (panel_h + gap) - gap + top
    fig = plt.figure(figsize=(WIDTH, height))
    for c, r in enumerate(chosen):
        image = Image.open(refcoco.image_path(r.file_name)).convert("RGB")
        gt = refcoco.decode_mask(r.segmentation, r.height, r.width)
        x = left + c * (panel_w + gap) + (split if c == n - 1 else 0)
        for k, (_, _, color, field) in enumerate(rows):
            y = bottom + (len(rows) - 1 - k) * (panel_h + gap)
            ax = fig.add_axes((x / WIDTH, y / height, panel_w / WIDTH, panel_h / height))
            panel(ax, image, unrle(getattr(r, field), r.height, r.width), gt, color)
            ax.set_aspect("auto")
        center = (x + panel_w / 2) / WIDTH
        fig.text(center, (height - top + 0.04) / height, titles[c], ha="center", va="bottom", linespacing=1.0)
        if notes:
            fig.text(center, 0.03 / height, notes[c], ha="center", va="bottom")
        print(f"  {r.dataset} {r.sent_id} image {r.image_id} {r.relation}, {r.num_same_category} instances, "
              f"IoU {r.sam_iou:.3f} ({r.top1_bucket}) -> {r.ours_iou:.3f} ({r.ours_bucket}): {r.sentence}")
    for k, (label, label_color, _, _) in enumerate(rows):
        y = bottom + (len(rows) - 1 - k) * (panel_h + gap) + panel_h / 2
        fig.text(0.09 / WIDTH, y / height, label, rotation=90, ha="center", va="center", color=label_color, weight="bold")
    out = FIGS / name
    fig.savefig(out, metadata={"CreationDate": None})
    print(f"{out} {out.stat().st_size / 1e6:.2f} MB")


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    df = load_pool()
    used: set[int] = set()
    ours = ("SAM 3-Sp", BLUE, BLUE, "ours_rle")
    draw(select_comparison(df, used), (("SAM 3", GREY, LIGHT_GREY, "sam_rle"), ours), "qualitative.pdf", split=0.12)
    failed = select_failures(df, used)
    draw(failed, (ours,), "qualitative_failures.pdf", notes=[r.ours_bucket.capitalize() for r in failed])


if __name__ == "__main__":
    main()
