"""SAM 3's own loss (one query per object), and which queries count as correct when every
instance of a category is an answer. Tiny hand-made boxes, no model."""

import pandas as pd
import pytest
import torch
from pycocotools.coco import COCO
from torchvision.ops import box_convert

from spatial_sam3.sam3_runner import Grounding
from spatial_sam3.training import (
    SAM3_WEIGHTS,
    category_targets,
    one_to_one_match,
    referring_loss,
    sam3_loss,
    target_ious,
)

LEFT, RIGHT = [0.0, 0.0, 0.4, 0.4], [0.6, 0.6, 1.0, 1.0]
LEFT_SHIFTED = [0.05, 0.0, 0.45, 0.4]  # IoU 0.78 with LEFT
MIDDLE = [0.4, 0.4, 0.6, 0.6]  # overlaps neither
SIZE = 10  # mask side


def grounding(boxes: list, logits: list[float]) -> Grounding:
    """One prompt; the logits and the presence logit can receive gradients."""
    return Grounding(
        logits=torch.tensor([logits], requires_grad=True),
        presence_logits=torch.zeros(1, requires_grad=True),
        boxes_cxcywh=box_convert(torch.tensor([boxes]), "xyxy", "cxcywh"),
        mask_logits=torch.zeros(1, len(boxes), SIZE, SIZE),
    )


def target(*boxes: list) -> tuple[torch.Tensor, torch.Tensor]:
    masks = torch.zeros(len(boxes), SIZE, SIZE)
    for mask, (x0, y0, x1, y1) in zip(masks, boxes):
        mask[round(y0 * SIZE) : round(y1 * SIZE), round(x0 * SIZE) : round(x1 * SIZE)] = 1
    return torch.tensor(boxes), masks


def match(logits: list[float]) -> dict[int, int]:
    """Query -> target for four queries and the targets LEFT (0) and RIGHT (1)."""
    q, k = one_to_one_match(torch.tensor(logits), torch.tensor([RIGHT, LEFT, MIDDLE, LEFT_SHIFTED]), torch.tensor([LEFT, RIGHT]))
    return dict(zip(q.tolist(), k.tolist()))


def test_equal_scores_match_the_best_boxes():
    assert match([0.0, 0.0, 0.0, 0.0]) == {0: 1, 1: 0}


def test_class_cost_decides_between_near_duplicates():
    # Query 3 fits LEFT slightly worse than query 1 (box cost +0.69) but has a much higher score.
    assert match([0.0, -3.0, 0.0, 3.0]) == {0: 1, 3: 0}


def test_a_high_score_does_not_outweigh_a_wrong_box():
    assert match([0.0, 0.0, 3.0, 0.0]) == {0: 1, 1: 0}


def test_sam3_loss_raises_one_query_per_object_and_lowers_its_duplicates():
    g = grounding([LEFT, LEFT, LEFT_SHIFTED, MIDDLE], [1.0, 0.0, 0.0, 0.0])
    cls, _, _ = sam3_loss(g, [target(LEFT)])
    on_logits, on_presence = torch.autograd.grad(cls, (g.logits, g.presence_logits))
    assert on_logits[0, 0] < 0  # gradient descent raises the matched query
    assert (on_logits[0, 1:] > 0).all()  # and lowers the duplicates and the background
    assert on_presence[0] < 0


def test_cls_weight_scales_only_the_classification_term():
    g = grounding([LEFT_SHIFTED, LEFT_SHIFTED, MIDDLE, RIGHT], [1.0, 0.0, 0.0, 0.0])
    cls_20, loc_20, parts_20 = sam3_loss(g, [target(LEFT, RIGHT)], cls_weight=20.0)
    cls_100, loc_100, parts_100 = sam3_loss(g, [target(LEFT, RIGHT)], cls_weight=100.0)
    presence = SAM3_WEIGHTS["presence"] * parts_20["presence"]
    assert cls_20.item() > presence > 0 and loc_20.item() > 0
    assert cls_100.item() - presence == pytest.approx(5 * (cls_20.item() - presence), rel=1e-5)
    assert torch.equal(loc_100, loc_20)
    assert parts_100 == parts_20


@pytest.fixture
def cups() -> tuple[COCO, pd.DataFrame]:
    """A 100 x 100 image with two cups, a crowd of cups and a dog; one expression per cup."""

    def ann(i: int, category: int, box: list[float], crowd: int = 0) -> dict:
        x0, y0, x1, y1 = (100 * v for v in box)
        return {"id": i, "image_id": 1, "category_id": category, "iscrowd": crowd, "area": (x1 - x0) * (y1 - y0),
                "bbox": [x0, y0, x1 - x0, y1 - y0], "segmentation": [[x0, y0, x1, y0, x1, y1, x0, y1]]}

    coco = COCO()
    coco.dataset = {
        "images": [{"id": 1, "width": 100, "height": 100}],
        "categories": [{"id": 1, "name": "cup"}, {"id": 2, "name": "dog"}],
        "annotations": [ann(1, 1, LEFT), ann(2, 1, RIGHT), ann(3, 2, MIDDLE), ann(4, 1, [0.6, 0.0, 1.0, 0.4], crowd=1)],
    }
    coco.createIndex()
    row = {"image_id": 1, "category_id": 1, "width": 100, "height": 100}
    return coco, pd.DataFrame([{**row, "ann_id": 1}, {**row, "ann_id": 2}])


def test_all_instances_objective_accepts_a_query_on_any_instance(cups):
    coco, rows = cups
    one = grounding([LEFT, RIGHT, MIDDLE], [0.0, 0.0, 0.0])
    g = Grounding(*(torch.cat([t, t]) for t in (one.logits, one.presence_logits, one.boxes_cxcywh, one.mask_logits)))
    targets = category_targets(g, rows, coco)
    for boxes, masks in targets:  # both cups for either expression; neither the dog nor the crowd
        torch.testing.assert_close(boxes, torch.tensor([LEFT, RIGHT]))
        assert masks.flatten(1).mean(1).tolist() == pytest.approx([0.16, 0.16], abs=0.02)

    ious = target_ious(g, targets)
    z = torch.zeros(2, 3, requires_grad=True)
    any_instance = torch.stack([i.max(0).values for i in ious])
    grad, = torch.autograd.grad(referring_loss(z, any_instance, "multi"), z)
    assert (grad[:, :2] < 0).all() and (grad[:, 2] > 0).all()

    referent_only = torch.stack([i[k] for k, i in enumerate(ious)])
    grad, = torch.autograd.grad(referring_loss(z, referent_only, "multi"), z)
    assert grad[0, 0] < 0 < grad[0, 1] and grad[1, 1] < 0 < grad[1, 0]  # the other cup is now wrong
