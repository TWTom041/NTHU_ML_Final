"""The box and mask loss: which queries it trains, and how they are weighted. Hand-made boxes, no model."""

import math

import pytest
import torch
from torchvision.ops import box_convert

from spatial_sam3.sam3_runner import Grounding
from spatial_sam3.training import LOC_WEIGHTS, localization_loss

LEFT, RIGHT = [0.0, 0.0, 0.4, 0.4], [0.6, 0.6, 1.0, 1.0]
LEFT_SHIFTED = [0.1, 0.0, 0.5, 0.4]  # IoU 0.6 with LEFT
LEFT_FAR = [0.2, 0.0, 0.6, 0.4]  # IoU 1/3 with LEFT
MIDDLE = [0.4, 0.4, 0.6, 0.6]  # overlaps neither
SIZE = 10  # mask side


def grounding(*prompts: list) -> Grounding:
    """One list of query boxes per prompt; the mask logits are zero and receive gradients."""
    p, q = len(prompts), len(prompts[0])
    return Grounding(torch.zeros(p, q), torch.zeros(p), box_convert(torch.tensor(prompts), "xyxy", "cxcywh"),
                     torch.zeros(p, q, SIZE, SIZE, requires_grad=True))


def target(*boxes: list) -> tuple[torch.Tensor, torch.Tensor]:
    masks = torch.zeros(len(boxes), SIZE, SIZE)
    for mask, (x0, y0, x1, y1) in zip(masks, boxes):
        mask[round(y0 * SIZE) : round(y1 * SIZE), round(x0 * SIZE) : round(x1 * SIZE)] = 1
    return torch.tensor(boxes), masks


def trained_queries(g: Grounding, targets: list) -> list[tuple[int, int]]:
    """(prompt, query) pairs that receive a gradient."""
    grad, = torch.autograd.grad(localization_loss(g, targets)[0], g.mask_logits)
    return [tuple(i) for i in grad.abs().sum((2, 3)).nonzero().tolist()]


def test_every_query_on_a_target_is_trained():
    g = grounding([LEFT, LEFT_SHIFTED, LEFT_FAR, MIDDLE, RIGHT])
    assert trained_queries(g, [target(LEFT)]) == [(0, 0), (0, 1)]
    assert trained_queries(g, [target(LEFT, RIGHT)]) == [(0, 0), (0, 1), (0, 4)]


def test_the_best_query_is_trained_even_below_the_threshold():
    g = grounding([MIDDLE, LEFT_FAR, RIGHT])
    assert trained_queries(g, [target(LEFT)]) == [(0, 1)]
    assert trained_queries(g, [target(LEFT, RIGHT)]) == [(0, 1), (0, 2)]


def test_each_query_is_pulled_to_its_own_target():
    g = grounding([RIGHT, LEFT])
    boxes, masks = target(LEFT, RIGHT)
    g.mask_logits = 40 * masks.flip(0)[None] - 20  # each query outlines the object it sits on
    loss, parts = localization_loss(g, [(boxes, masks)])
    assert parts["box_l1"] == pytest.approx(0, abs=1e-6)
    assert float(loss) == pytest.approx(0, abs=1e-5)


def test_loss_value_and_term_weights():
    loss, parts = localization_loss(grounding([LEFT_SHIFTED, MIDDLE]), [target(LEFT)])
    assert parts["box_l1"] == pytest.approx(0.2)  # both x coordinates are off by 0.1
    assert parts["box_giou"] == pytest.approx(0.4)
    assert parts["mask_bce"] == pytest.approx(math.log(2))
    assert parts["mask_dice"] == pytest.approx(1 - 17 / 67)  # 16 of 100 pixels in the target, probability 0.5 everywhere
    assert float(loss) == pytest.approx(sum(LOC_WEIGHTS[k] * v for k, v in parts.items()))
    assert float(loss) == pytest.approx(2 * 0.2 + 0.4 + math.log(2) + 50 / 67)


def test_every_prompt_counts_the_same():
    """A prompt with three queries on its target weighs no more than a prompt with one."""
    many, one = [LEFT, LEFT_SHIFTED, LEFT_SHIFTED], [MIDDLE, LEFT_FAR, RIGHT]
    both, _ = localization_loss(grounding(many, one), [target(LEFT), target(LEFT)])
    alone = [localization_loss(grounding(p), [target(LEFT)])[0] for p in (many, one)]
    assert float(both) == pytest.approx(float(sum(alone)) / 2)
