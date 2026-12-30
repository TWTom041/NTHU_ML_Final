"""Mask and box IoU, and mask upsampling."""

import numpy as np
import pytest
import torch

from spatial_sam3.masks import box_iou_xyxy, iou, upsample_mask_logits


def rect(x0, y0, x1, y1, shape=(10, 10)):
    m = np.zeros(shape, dtype=bool)
    m[y0:y1, x0:x1] = True
    return m


def test_mask_iou():
    a = rect(0, 0, 4, 4)
    assert iou(a, a) == 1.0
    assert iou(a, rect(5, 5, 9, 9)) == 0.0
    assert iou(a, rect(2, 0, 6, 4)) == pytest.approx(8 / 24)


def test_empty_prediction_scores_zero_against_an_object():
    assert iou(rect(0, 0, 0, 0), rect(0, 0, 4, 4)) == 0.0


def test_box_iou_is_pairwise():
    a = torch.tensor([[0.0, 0.0, 0.4, 0.4], [0.5, 0.5, 0.9, 0.9]])
    b = torch.tensor([[0.0, 0.0, 0.4, 0.4], [0.2, 0.0, 0.6, 0.4], [0.5, 0.5, 0.9, 0.7]])
    expected = torch.tensor([[1.0, 1 / 3, 0.0], [0.0, 0.0, 0.5]])
    torch.testing.assert_close(box_iou_xyxy(a, b), expected)


def test_box_iou_agrees_with_mask_iou_on_rectangles():
    boxes = [(0, 0, 4, 4), (2, 1, 7, 5), (3, 3, 10, 9)]
    pairwise = box_iou_xyxy(torch.tensor(boxes).float(), torch.tensor(boxes).float())
    for i, a in enumerate(boxes):
        for j, b in enumerate(boxes):
            assert float(pairwise[i, j]) == pytest.approx(iou(rect(*a), rect(*b)))


def test_zero_area_boxes_give_zero_not_nan():
    point = torch.tensor([[0.5, 0.5, 0.5, 0.5]])
    assert float(box_iou_xyxy(point, point)) == 0.0


def test_upsampling_keeps_leading_dimensions_and_position():
    logits = torch.full((2, 3, 4, 4), -5.0)
    logits[1, 2, :, 2:] = 5.0  # right half
    masks = upsample_mask_logits(logits, 40, 80)
    assert masks.shape == (2, 3, 40, 80) and masks.dtype == torch.bool
    assert masks[1, 2, :, 45:].all() and not masks[1, 2, :, :35].any()
    assert not masks[0].any()
