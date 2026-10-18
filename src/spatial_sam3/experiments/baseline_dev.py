"""Plain SAM3 on dev expressions, with failure buckets (SPEC §5.2, Track B).

All dev spatial expressions plus a sample of non-spatial dev expressions as a reference.
Each expression is scored two ways:

  top-1 view        the SPEC baseline prediction (highest-scoring query); bucket:
                    correct / wrong instance (another object of the referent's category) /
                    wrong object (another category) / partial mask / miss
  thresholded view  what Sam3Processor returns (score > 0.5); bucket:
                    referent only / referent + same-category others (over-selection) /
                    others only / nothing

    GPUS=1 scripts/art2 uv run python -m spatial_sam3.experiments.baseline_dev
"""

import json

import numpy as np
import pandas as pd
import torch
from PIL import Image
from pycocotools.coco import COCO

from spatial_sam3.data import refcoco, splits
from spatial_sam3.masks import upsample_mask_logits
from spatial_sam3.paths import DATA_ROOT, RESULTS_DIR
from spatial_sam3.sam3_runner import Sam3Runner

SEED = 0
NON_SPATIAL_SAMPLE = 2000
BATCH = 8
SELECT_THRESHOLD = 0.5
MATCH_IOU = 0.5
PARTIAL_IOU = 0.1
MAX_SELECTED = 50
TOP1_BUCKETS = ("correct", "wrong instance", "wrong object", "partial mask", "miss")
THRESH_BUCKETS = ("referent only", "referent + others", "others only", "nothing")
OUT_JSON = RESULTS_DIR / "baseline_dev.json"
OUT_MD = RESULTS_DIR / "baseline_dev.md"


def dev_expressions() -> pd.DataFrame:
    df = refcoco.load_expressions()
    dev = df[(df["split"] == "train") & df["image_id"].isin(splits.read_split("dev"))]
    spatial = dev[dev["relation"].notna()]
    non_spatial = dev[dev["relation"].isna()].sample(n=NON_SPATIAL_SAMPLE, random_state=SEED)
    out = pd.concat([spatial, non_spatial])
    out["relation"] = out["relation"].fillna("non-spatial")
    return out


def pairwise_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """(N, H, W) x (M, H, W) bool -> (N, M) IoU."""
    a = a.flatten(1).float()
    b = b.flatten(1).float()
    inter = a @ b.T
    union = a.sum(1)[:, None] + b.sum(1)[None, :] - inter
    return inter / union.clamp(min=1)


def evaluate_image(runner: Sam3Runner, coco: COCO, rows: pd.DataFrame) -> list[dict]:
    first = rows.iloc[0]
    h, w = int(first.height), int(first.width)
    image = Image.open(refcoco.image_path(first.file_name)).convert("RGB")
    features = runner.encode_image(image)
    anns = coco.loadAnns(coco.getAnnIds(imgIds=[int(first.image_id)]))
    device = runner.device
    inst_masks = torch.as_tensor(np.stack([coco.annToMask(a) for a in anns]), device=device).bool()
    inst_ids = [a["id"] for a in anns]
    inst_cats = [a["category_id"] for a in anns]

    records = []
    for start in range(0, len(rows), BATCH):
        chunk = rows.iloc[start : start + BATCH]
        g = runner.ground(features, list(chunk["sentence"]))
        for p, r in enumerate(chunk.itertuples(index=False)):
            scores = g.scores[p]
            top = int(scores.argmax())
            selected = torch.nonzero(scores > SELECT_THRESHOLD).flatten()
            selected = selected[scores[selected].argsort(descending=True)][:MAX_SELECTED]
            idx = torch.cat([torch.tensor([top], device=device), selected])
            masks = upsample_mask_logits(g.mask_logits[p, idx], h, w)
            gt = torch.as_tensor(refcoco.decode_mask(r.segmentation, h, w), device=device)
            gt_iou = pairwise_iou(masks, gt[None])[:, 0]
            inst_iou = pairwise_iou(masks, inst_masks)  # (1 + S, I)
            best_iou, best_inst = inst_iou.max(1)

            top_mask = masks[0]
            inter = int((top_mask & gt).sum())
            union = int((top_mask | gt).sum())
            iou_top = inter / max(union, 1)
            matched = inst_ids[int(best_inst[0])] if best_iou[0] >= MATCH_IOU else None
            if iou_top >= MATCH_IOU:
                top1 = "correct"
            elif matched is not None and inst_cats[inst_ids.index(matched)] == r.category_id:
                top1 = "wrong instance"
            elif matched is not None:
                top1 = "wrong object"
            elif iou_top >= PARTIAL_IOU:
                top1 = "partial mask"
            else:
                top1 = "miss"

            sel_gt = gt_iou[1:] >= MATCH_IOU
            sel_same_cat_other = [
                bool(best_iou[1 + k] >= MATCH_IOU)
                and inst_ids[int(best_inst[1 + k])] != r.ann_id
                and inst_cats[int(best_inst[1 + k])] == r.category_id
                and not bool(sel_gt[k])
                for k in range(len(selected))
            ]
            if len(selected) == 0:
                thresh = "nothing"
            elif bool(sel_gt.any()):
                thresh = "referent + others" if any(sel_same_cat_other) else "referent only"
            else:
                thresh = "others only"

            records.append(
                {
                    "dataset": r.dataset,
                    "relation": r.relation,
                    "sent_id": int(r.sent_id),
                    "image_id": int(r.image_id),
                    "sentence": r.sentence,
                    "iou_top": iou_top,
                    "inter": inter,
                    "union": union,
                    "score_top": float(scores[top]),
                    "presence": float(g.presence_logits[p].sigmoid()),
                    "num_selected": len(selected),
                    "num_same_category": sum(c == r.category_id for c in inst_cats),
                    "top1_bucket": top1,
                    "thresholded_bucket": thresh,
                }
            )
    return records


def summarize(records: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, relation), g in records.groupby(["dataset", "relation"]):
        row = {
            "dataset": dataset,
            "relation": relation,
            "n": len(g),
            "gIoU": g["iou_top"].mean(),
            "cIoU": g["inter"].sum() / max(g["union"].sum(), 1),
            "Acc@0.5": (g["iou_top"] >= MATCH_IOU).mean(),
        }
        row.update({f"top1: {b}": (g["top1_bucket"] == b).mean() for b in TOP1_BUCKETS})
        row.update({f"@0.5: {b}": (g["thresholded_bucket"] == b).mean() for b in THRESH_BUCKETS})
        rows.append(row)
    return pd.DataFrame(rows)


def to_markdown(summary: pd.DataFrame) -> str:
    cols = list(summary.columns)
    lines = ["| " + " | ".join(cols) + " |", "|---|---|" + "---:|" * (len(cols) - 2)]
    for _, row in summary.iterrows():
        cells = [row["dataset"], row["relation"], str(int(row["n"]))]
        cells += [f"{row[c]:.3f}" for c in cols[3:]]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    expressions = dev_expressions()
    coco = COCO(str(DATA_ROOT / "coco/annotations/instances_train2014.json"))
    runner = Sam3Runner(amp_dtype=torch.float16)
    records = []
    groups = list(expressions.groupby("image_id"))
    for i, (_, rows) in enumerate(groups):
        records.extend(evaluate_image(runner, coco, rows))
        if i % 200 == 0:
            print(f"{i}/{len(groups)} images", flush=True)
    df = pd.DataFrame(records)
    summary = summarize(df)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(records))
    OUT_MD.write_text(
        "# Plain SAM3 on dev expressions (fp16, prediction = top-1 query)\n\n" + to_markdown(summary)
    )
    print(OUT_MD.read_text())


if __name__ == "__main__":
    main()
