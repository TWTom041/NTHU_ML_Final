"""Mask post-processing and IoU."""

import numpy as np
import torch
import torch.nn.functional as F

MATCH_IOU = 0.5  # a mask or box counts as an object from this IoU on


def upsample_mask_logits(mask_logits: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """(..., h, w) low-res logits -> (..., height, width) bool masks, as Sam3Processor does."""
    lead = mask_logits.shape[:-2]
    flat = mask_logits.reshape(-1, 1, *mask_logits.shape[-2:])
    up = F.interpolate(flat, (height, width), mode="bilinear", align_corners=False)
    return (up.sigmoid() > 0.5).reshape(*lead, height, width)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(a, b).sum() / union)


def box_iou_xyxy(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pairwise IoU between (N, 4) and (M, 4) boxes -> (N, M)."""
    lt = torch.maximum(a[:, None, :2], b[None, :, :2])
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    area_a = (a[:, 2:] - a[:, :2]).clamp(min=0).prod(-1)
    area_b = (b[:, 2:] - b[:, :2]).clamp(min=0).prod(-1)
    return inter / (area_a[:, None] + area_b[None, :] - inter).clamp(min=1e-9)
