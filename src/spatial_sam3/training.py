"""Shared pieces of the Track B fine-tuning runs (B1(d), SAM3-Sp): training data, the
multi-positive referring loss, and the dev evaluation."""

import json
import re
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

# Per prompt: (K, 4) target boxes (xyxy, normalized) and (K, h, w) target masks at the
# mask-logit resolution (the logits cover the whole, stretched image).
Targets = list[tuple[torch.Tensor, torch.Tensor]]


def _mask_at(mask: np.ndarray, size) -> torch.Tensor:
    return F.interpolate(torch.as_tensor(mask, dtype=torch.float32)[None, None], size=size, mode="area")[0, 0]


def referent_targets(g, rows: pd.DataFrame) -> Targets:
    """One target per expression: its referent."""
    device, size = g.logits.device, g.mask_logits.shape[-2:]
    boxes = referent_boxes(rows, device).float()
    return [
        (boxes[i : i + 1], _mask_at(refcoco.decode_mask(r.segmentation, int(r.height), int(r.width)), size)[None].to(device))
        for i, r in enumerate(rows.itertuples())
    ]


def category_instances(coco: COCO, image_id: int, category_id: int) -> list[dict]:
    """Non-crowd COCO instances of one category in one image."""
    return coco.loadAnns(coco.getAnnIds(imgIds=[int(image_id)], catIds=[int(category_id)], iscrowd=False))


def category_targets(g, rows: pd.DataFrame, coco: COCO) -> Targets:
    """All non-crowd instances of each referent's COCO category (SAM3's exhaustive concept
    target for the prompt)."""
    device, size = g.logits.device, g.mask_logits.shape[-2:]
    cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    out = []
    for r in rows.itertuples():
        if r.category_id not in cache:
            anns = category_instances(coco, r.image_id, r.category_id)
            if not any(a["id"] == r.ann_id for a in anns):  # referent annotated as crowd
                anns += coco.loadAnns([int(r.ann_id)])
            boxes = torch.tensor(
                [[x / r.width, y / r.height, (x + w) / r.width, (y + h) / r.height] for x, y, w, h in (a["bbox"] for a in anns)],
                dtype=torch.float32,
            )
            masks = torch.stack([_mask_at(coco.annToMask(a), size) for a in anns])
            cache[r.category_id] = (boxes.to(device), masks.to(device))
        out.append(cache[r.category_id])
    return out


def target_ious(g, targets: Targets) -> list[torch.Tensor]:
    """Per prompt (K, Q) box IoU between each target and each query (no gradient)."""
    return [box_iou_xyxy(boxes, g.boxes_xyxy[p].detach()) for p, (boxes, _masks) in enumerate(targets)]


def localization_loss(g, targets: Targets) -> tuple[torch.Tensor, dict[str, float]]:
    """Box (L1 + GIoU) and mask (BCE + dice) loss on the queries matched to the targets: every
    query whose best target has box IoU >= MATCH_IOU (regressed to that target) and always the
    best-IoU query of each target, averaged per prompt. The classification losses shape only
    the logits; without this anchor the box and mask outputs drift while the LoRA changes the
    fused memory (B1(d) v1 fusion collapse; SAM3-Sp first sweep: control's mask quality fell,
    coord collapsed)."""
    from torchvision.ops import generalized_box_iou_loss

    num = len(targets)
    p_all, q_all, t_box, t_mask, weight = [], [], [], [], []
    for p, ((boxes, masks), ious) in enumerate(zip(targets, target_ious(g, targets))):
        best_iou, assign = ious.max(0)  # per query: best target
        sel = best_iou >= MATCH_IOU
        forced = ious.argmax(1)  # per target: its best query, assigned to that target
        sel[forced] = True
        assign = assign.clone()
        assign[forced] = torch.arange(len(boxes), device=assign.device)
        q = sel.nonzero(as_tuple=True)[0]
        p_all.append(torch.full_like(q, p))
        q_all.append(q)
        t_box.append(boxes[assign[q]])
        t_mask.append(masks[assign[q]])
        weight.append(torch.full((len(q),), 1.0 / len(q) / num, device=q.device))
    p_idx, q_idx = torch.cat(p_all), torch.cat(q_all)
    gt_boxes, gt_masks, weight = torch.cat(t_box), torch.cat(t_mask), torch.cat(weight)

    pred_boxes = g.boxes_xyxy[p_idx, q_idx]
    l1 = (pred_boxes - gt_boxes).abs().sum(-1)
    giou = generalized_box_iou_loss(pred_boxes, gt_boxes, reduction="none")
    logits = g.mask_logits[p_idx, q_idx]
    bce = F.binary_cross_entropy_with_logits(logits, gt_masks, reduction="none").mean((1, 2))
    prob = logits.sigmoid()
    dice = 1 - (2 * (prob * gt_masks).sum((1, 2)) + 1) / (prob.sum((1, 2)) + gt_masks.sum((1, 2)) + 1)

    parts = {"box_l1": l1, "box_giou": giou, "mask_bce": bce, "mask_dice": dice}
    parts = {k: (v * weight).sum() for k, v in parts.items()}
    loss = sum(LOC_WEIGHTS[k] * v for k, v in parts.items())
    return loss, {k: float(v) for k, v in parts.items()}


def exhaustive_loss(logits: torch.Tensor, targets_ious: list[torch.Tensor]) -> torch.Tensor | None:
    """SAM3-style exhaustive concept objective: independent sigmoid per query, positive iff its
    box matches ANY target instance (IoU >= MATCH_IOU); sigmoid focal loss (alpha 0.25,
    gamma 2) normalized by the number of positives, as in DETR-family detectors. Prompts
    without positives are skipped, as in `referring_loss`."""
    from torchvision.ops import sigmoid_focal_loss

    pos = torch.stack([ious.max(0).values >= MATCH_IOU for ious in targets_ious])
    valid = pos.any(1)
    if not valid.any():
        return None
    z, pos = logits[valid], pos[valid].float()
    return (sigmoid_focal_loss(z, pos, reduction="none").sum(1) / pos.sum(1)).mean()


_SWAP = {"left": "right", "right": "left", "top": "bottom", "bottom": "top", "upper": "lower", "lower": "upper",
         "leftmost": "rightmost", "rightmost": "leftmost", "topmost": "bottommost", "bottommost": "topmost"}
_SWAP_RE = re.compile(r"\b(" + "|".join(sorted(_SWAP, key=len, reverse=True)) + r")\b")


def swap_direction(sentence: str) -> str | None:
    """The sentence with every left/right/top/bottom-type word replaced by its opposite, or
    None if it has none ("tank top" is clothing, not a direction: excluded as in the lexicon)."""
    text = sentence.lower()
    if "tank top" in text:
        return None
    swapped = _SWAP_RE.sub(lambda m: _SWAP[m.group(1)], text)
    return swapped if swapped != text else None


def counterfactual_rows(rows: pd.DataFrame, coco: COCO) -> pd.DataFrame:
    """Expressions with a swappable direction word whose referent's category has >= 2
    non-crowd instances in the image (otherwise the swapped prompt may still describe the
    referent); `sentence` replaced by the swapped prompt."""
    out = []
    for r in rows.itertuples(index=False):
        swapped = swap_direction(r.sentence)
        if swapped is not None and len(category_instances(coco, r.image_id, r.category_id)) >= 2:
            out.append({**r._asdict(), "sentence": swapped})
    return pd.DataFrame(out)


def counterfactual_loss(g, rows_cf: pd.DataFrame) -> torch.Tensor | None:
    """Unlikelihood under the swapped prompt: -log(1 - m), m = softmax mass (over the 200
    queries) of the queries whose box matches the ORIGINAL referent (IoU >= MATCH_IOU).
    Prompts without such queries, or with no other query, contribute nothing."""
    pos = referent_queries(g, rows_cf) >= MATCH_IOU
    valid = pos.any(1) & ~pos.all(1)
    if not valid.any():
        return None
    z, pos = g.logits[valid], pos[valid]
    return (torch.logsumexp(z, 1) - torch.logsumexp(z.masked_fill(pos, float("-inf")), 1)).mean()


def evaluate_dev(runner, partial: Path | None = None, every: int = 200, limit: int | None = None) -> pd.DataFrame:
    """`baseline_dev` records for the current model on the dev set. With `partial`, finished
    images are saved every `every` images and skipped on restart (yield-safe). `limit`: only
    the first images up to ~`limit` expressions (smoke runs)."""
    groups = list(baseline_dev.dev_expressions().groupby("image_id"))
    if limit is not None:
        counts = np.cumsum([len(rows) for _, rows in groups])
        groups = groups[: int(np.searchsorted(counts, limit)) + 1]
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
