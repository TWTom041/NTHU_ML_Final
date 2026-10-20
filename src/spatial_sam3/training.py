"""Shared pieces of the Track B fine-tuning runs (B1(d), SAM3-Sp): training data, the
multi-positive referring loss, and the dev evaluation."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from pycocotools.coco import COCO

from spatial_sam3.data import refcoco, splits
from spatial_sam3.experiments import baseline_dev
from spatial_sam3.masks import box_iou_xyxy
from spatial_sam3.paths import DATA_ROOT

MATCH_IOU = 0.5
EXPRESSIONS_PER_STEP = 8


def train_expressions(spatial_only: bool = True) -> pd.DataFrame:
    """RefCOCO/+/g train-split expressions in synthetic-pool images (SPEC D3/D5; dev and
    eval images are excluded by construction of the split)."""
    df = refcoco.load_expressions()
    pool = splits.read_split("synth_pool")
    train = df[(df["split"] == "train") & df["image_id"].isin(pool)]
    return train[train["relation"].notna()] if spatial_only else train


def sample_step(groups: list[pd.DataFrame], rng: np.random.Generator) -> pd.DataFrame:
    """One image and up to EXPRESSIONS_PER_STEP of its expressions."""
    rows = groups[int(rng.integers(len(groups)))]
    return rows.sample(n=min(EXPRESSIONS_PER_STEP, len(rows)), random_state=int(rng.integers(1 << 31)))


def referent_boxes(rows: pd.DataFrame, device) -> torch.Tensor:
    """(P, 4) referent boxes, xyxy normalized to [0, 1]."""
    return torch.tensor(
        [[x / r.width, y / r.height, (x + w) / r.width, (y + h) / r.height]
         for r in rows.itertuples() for x, y, w, h in [r.bbox_xywh]],
        device=device,
    )


def referent_queries(g, rows: pd.DataFrame) -> torch.Tensor:
    """(P, Q) box IoU between each query and its expression's referent box."""
    gt = referent_boxes(rows, g.logits.device)
    return torch.stack([box_iou_xyxy(gt[i : i + 1], g.boxes_xyxy[i].detach())[0] for i in range(len(rows))])


def referring_loss(logits: torch.Tensor, ious: torch.Tensor, kind: str) -> torch.Tensor | None:
    """single: cross-entropy to the best-IoU query (v1).
    multi: every query with IoU >= MATCH_IOU is a positive, -log(sum of their softmax mass) (v2);
    near-duplicate queries of the referent are no longer pushed against each other."""
    pos = ious >= MATCH_IOU
    valid = pos.any(1)
    if not valid.any():
        return None
    z, ious, pos = logits[valid], ious[valid], pos[valid]
    if kind == "single":
        return F.cross_entropy(z, ious.argmax(1))
    return (torch.logsumexp(z, 1) - torch.logsumexp(z.masked_fill(~pos, float("-inf")), 1)).mean()


# Balanced so the localization term (~1.1 at SAM3 init) is about the size of the referring loss.
LOC_WEIGHTS = {"box_l1": 2.0, "box_giou": 1.0, "mask_bce": 1.0, "mask_dice": 1.0}


def localization_loss(g, rows: pd.DataFrame, ious: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
    """Box (L1 + GIoU) and mask (BCE + dice) loss on the queries matched to each referent:
    every positive (box IoU >= MATCH_IOU) and always the best-IoU query, averaged per
    expression. The referring loss shapes only the logits; without this anchor the box and
    mask outputs drift while the LoRA changes the fused memory (B1(d) v1 fusion collapse;
    SAM3-Sp first sweep: control's mask quality fell, coord collapsed)."""
    from torchvision.ops import generalized_box_iou_loss

    num = len(rows)
    sel = ious >= MATCH_IOU
    sel[torch.arange(num, device=ious.device), ious.argmax(1)] = True
    p_idx, q_idx = sel.nonzero(as_tuple=True)
    weight = 1.0 / sel.sum(1).float()[p_idx] / num  # each expression counts once

    gt_boxes = referent_boxes(rows, ious.device).float()[p_idx]
    pred_boxes = g.boxes_xyxy[p_idx, q_idx]
    l1 = (pred_boxes - gt_boxes).abs().sum(-1)
    giou = generalized_box_iou_loss(pred_boxes, gt_boxes, reduction="none")

    # GT masks at the mask-logit resolution; the logits cover the whole (stretched) image.
    size = g.mask_logits.shape[-2:]
    gt_masks = torch.stack([
        F.interpolate(torch.as_tensor(refcoco.decode_mask(r.segmentation, int(r.height), int(r.width)),
                                      dtype=torch.float32)[None, None], size=size, mode="area")[0, 0]
        for r in rows.itertuples()
    ]).to(ious.device)[p_idx]
    logits = g.mask_logits[p_idx, q_idx]
    bce = F.binary_cross_entropy_with_logits(logits, gt_masks, reduction="none").mean((1, 2))
    prob = logits.sigmoid()
    dice = 1 - (2 * (prob * gt_masks).sum((1, 2)) + 1) / (prob.sum((1, 2)) + gt_masks.sum((1, 2)) + 1)

    parts = {"box_l1": l1, "box_giou": giou, "mask_bce": bce, "mask_dice": dice}
    parts = {k: (v * weight).sum() for k, v in parts.items()}
    loss = sum(LOC_WEIGHTS[k] * v for k, v in parts.items())
    return loss, {k: float(v) for k, v in parts.items()}


def evaluate_dev(runner, partial: Path | None = None, every: int = 200) -> pd.DataFrame:
    """`baseline_dev` records for the current model on the dev set. With `partial`, finished
    images are saved every `every` images and skipped on restart (yield-safe)."""
    groups = list(baseline_dev.dev_expressions().groupby("image_id"))
    state = json.loads(partial.read_text()) if partial is not None and partial.exists() else {"done": 0, "records": []}
    records = state["records"]
    if state["done"]:
        print(f"eval: resuming after {state['done']}/{len(groups)} images", flush=True)
    coco = COCO(str(DATA_ROOT / "coco/annotations/instances_train2014.json"))
    with torch.inference_mode():
        for i in range(state["done"], len(groups)):
            records.extend(baseline_dev.evaluate_image(runner, coco, groups[i][1]))
            if partial is not None and ((i + 1) % every == 0 or i + 1 == len(groups)):
                partial.write_text(json.dumps({"done": i + 1, "records": records}))
            if i % 500 == 0:
                print(f"eval: {i}/{len(groups)} images", flush=True)
    return pd.DataFrame(records)
