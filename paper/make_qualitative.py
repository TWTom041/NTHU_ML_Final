"""Qualitative figure: SAM 3's top-1 mask against SAM3-Sp's on real dev expressions.

    CPUS=4 MEM=16G TIME=20 scripts/art2 uv run python paper/make_qualitative.py

Writes paper/figs/qualitative.pdf from the stored masks in $ML_ROOT/runs/diagnose/masks.jsonl.

Selection rule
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
  No expression was passed over by hand.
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
OUT = REPO_ROOT / "paper/figs/qualitative.pdf"
SEED = 0
FAIL, RIGHT = 0.5, 0.8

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
    ours = pd.DataFrame(json.loads((RESULTS_DIR / "sam3sp_control.json").read_text())["records"])[[*KEYS, "iou_top"]]
    with MASKS.open() as fh:
        masks = pd.DataFrame([
            {"dataset": m["dataset"], "sent_id": m["sent_id"], "sam_rle": m["sam3_top1"]["rle"], "sam_iou": m["sam3_top1"]["iou"],
             "ours_rle": m["final"]["rle"], "ours_iou": m["final"]["iou"], "route": m["final"]["route"]}
            for m in map(json.loads, fh)
        ])
    df = dev.merge(base.rename(columns={"iou_top": "sam_record"}), on=KEYS, validate="one_to_one")
    df = df.merge(ours.rename(columns={"iou_top": "ours_record"}), on=KEYS, validate="one_to_one")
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
    df = df[[all(one_region(unrle(c, r.height, r.width)) for c in (r.sam_rle, r.ours_rle)) for r in df.itertuples()]]
    print(f"both predictions one visible region: {len(df)}")
    return df.sample(frac=1, random_state=SEED)


def select(pool: pd.DataFrame) -> list:
    fixed = (pool["sam_iou"] < FAIL) & (pool["ours_iou"] >= RIGHT)
    both = (pool["sam_iou"] < FAIL) & (pool["ours_iou"] < FAIL)
    print(f"SAM 3 wrong and SAM3-Sp right: {fixed.sum()}; both wrong: {both.sum()}")
    chosen, used = [], set()
    for subset, n in ((pool[fixed & (pool["relation"] == "ordinal")], 2), (pool[fixed & (pool["relation"] == "relative")], 2), (pool[both], 1)):
        taken = 0
        for r in subset.itertuples():
            if taken == n:
                break
            if r.image_id in used:
                continue
            chosen.append(r)
            used.add(r.image_id)
            taken += 1
        assert taken == n
    return chosen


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


def main() -> None:
    chosen = select(load_pool())
    n = len(chosen)
    titles = ["\n".join(textwrap.wrap(f"“{r.sentence}”", 25)) for r in chosen]
    left, gap, split = 0.2, 0.05, 0.12  # split: extra space before the shared failure
    top = 0.08 + 0.135 * max(t.count("\n") + 1 for t in titles)
    panel_w = (WIDTH - left - gap * (n - 1) - split) / n
    panel_h = panel_w * 0.75
    height = top + 2 * panel_h + gap
    fig = plt.figure(figsize=(WIDTH, height))
    for c, r in enumerate(chosen):
        image = Image.open(refcoco.image_path(r.file_name)).convert("RGB")
        gt = refcoco.decode_mask(r.segmentation, r.height, r.width)
        x = left + c * (panel_w + gap) + (split if c == n - 1 else 0)
        for row, (counts, color) in enumerate(((r.sam_rle, LIGHT_GREY), (r.ours_rle, BLUE))):
            y = (1 - row) * (panel_h + gap)
            ax = fig.add_axes((x / WIDTH, y / height, panel_w / WIDTH, panel_h / height))
            panel(ax, image, unrle(counts, r.height, r.width), gt, color)
            ax.set_aspect("auto")
        fig.text((x + panel_w / 2) / WIDTH, (2 * panel_h + gap + 0.04) / height, titles[c], ha="center", va="bottom", linespacing=1.0)
        print(f"{r.dataset} {r.sent_id} image {r.image_id} {r.relation}, {r.num_same_category} instances, "
              f"IoU {r.sam_iou:.3f} ({r.top1_bucket}) -> {r.ours_iou:.3f}: {r.sentence}")
    for row, (label, color) in enumerate((("SAM 3", GREY), ("SAM3-Sp (ours)", BLUE))):
        y = (1 - row) * (panel_h + gap) + panel_h / 2
        fig.text(0.09 / WIDTH, y / height, label, rotation=90, ha="center", va="center", color=color, weight="bold")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, metadata={"CreationDate": None})
    print(f"{OUT} {OUT.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
