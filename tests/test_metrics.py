"""The metrics behind the paper's numbers, on hand-made masks and boxes."""

import json

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from spatial_sam3.data import refcoco
from spatial_sam3.evaluation import dev, official
from spatial_sam3.methods import Prediction
from spatial_sam3.sam3_runner import Grounding

SIZE = 40
CUP, LAPTOP = 1, 2


def square(x: int, y: int, side: int = 10) -> np.ndarray:
    m = np.zeros((SIZE, SIZE), np.uint8)
    m[y : y + side, x : x + side] = 1
    return m


# Two cups and a laptop. The expression refers to the first cup (annotation 1).
OBJECTS = {1: (CUP, square(0, 0)), 2: (CUP, square(20, 0)), 3: (LAPTOP, square(20, 20))}


class FakeCoco:
    def getAnnIds(self, imgIds):
        return list(OBJECTS)

    def loadAnns(self, ids):
        return [{"id": i, "category_id": OBJECTS[i][0]} for i in ids]

    def annToMask(self, ann):
        return OBJECTS[ann["id"]][1]


class FakeRunner:
    """Returns the given masks as queries, with the given scores."""

    device = "cpu"

    def __init__(self, queries):
        self.masks = torch.stack([torch.as_tensor(m, dtype=torch.float32) * 20 - 10 for m, _ in queries])
        self.logits = torch.logit(torch.tensor([s for _, s in queries]))

    def encode_image(self, image):
        return None

    def ground(self, features, prompts):
        n = len(prompts)
        return Grounding(self.logits.expand(n, -1), torch.full((n,), 20.0),
                         torch.zeros(n, len(self.logits), 4), self.masks.expand(n, -1, -1, -1))


@pytest.fixture
def evaluate(monkeypatch, tmp_path):
    Image.new("RGB", (SIZE, SIZE)).save(tmp_path / "image.png")
    monkeypatch.setattr(refcoco, "image_path", lambda name: tmp_path / name)
    monkeypatch.setattr(refcoco, "decode_mask", lambda segmentation, h, w: segmentation)
    row = {"file_name": "image.png", "height": SIZE, "width": SIZE, "image_id": 7, "sent_id": 1, "ann_id": 1, "category_id": CUP,
           "dataset": "refcoco", "relation": "ordinal", "sentence": "the first cup", "segmentation": OBJECTS[1][1]}
    return lambda *queries: dev.evaluate_image(FakeRunner(queries), FakeCoco(), pd.DataFrame([row]))[0]


FIRST_CUP, SECOND_CUP, LAPTOP_MASK = (OBJECTS[i][1] for i in (1, 2, 3))


@pytest.mark.parametrize(
    ("mask", "bucket"),
    [
        (FIRST_CUP, "correct"),
        (SECOND_CUP, "wrong instance"),
        (LAPTOP_MASK, "wrong object"),
        (square(0, 0, side=5), "partial mask"),  # IoU 0.25
        (square(0, 25), "miss"),  # empty table
    ],
)
def test_the_best_query_decides_the_bucket(evaluate, mask, bucket):
    assert evaluate((mask, 0.9), (FIRST_CUP, 0.3))["top1_bucket"] == bucket


def test_best_query_counts_even_below_the_threshold(evaluate):
    r = evaluate((FIRST_CUP, 0.4), (SECOND_CUP, 0.1))
    assert (r["top1_bucket"], r["thresholded_bucket"], r["num_selected"]) == ("correct", "nothing", 0)


def test_both_cups_above_the_threshold(evaluate):
    r = evaluate((FIRST_CUP, 0.9), (SECOND_CUP, 0.8))
    assert (r["thresholded_bucket"], r["num_selected"]) == ("referent + others", 2)


def test_iou_and_pixel_counts(evaluate):
    r = evaluate((square(0, 0, side=5), 0.9))
    assert (r["inter"], r["union"], r["iou_top"]) == (25, 100, 0.25)


def test_giou_averages_expressions_and_ciou_pools_pixels():
    m = official._metrics(pd.DataFrame({"iou": [1.0, 0.0, 0.5], "inter": [10, 0, 50], "union": [10, 40, 100]}), "")
    assert m["gIoU"] == pytest.approx(0.5)
    assert m["cIoU"] == pytest.approx(60 / 150)
    assert m["Acc@0.5"] == pytest.approx(2 / 3)  # exactly 0.5 counts as correct


def test_box_iou_reads_the_ground_truth_as_corner_and_size():
    assert official._box_iou([0, 0, 10, 10], (5, 0, 10, 10)) == (pytest.approx(1 / 3), 50, 150)
    assert official._box_iou([0, 0, 1, 1], (5, 5, 2, 2))[0] == 0
    assert official._box_iou(None, (0, 0, 10, 10)) == (0, 0, 100)


class FakeBenchmark:
    is_refl4, id_column = False, "sent_id"

    def __init__(self, folder):
        self.image_path = lambda name: folder / name


class FakeMethod:
    """Answers "first" with the first cup, "both" with both cups, anything else with nothing."""

    def predict_batch(self, image, sentences):
        answers = {"first": [FIRST_CUP], "both": [FIRST_CUP, SECOND_CUP]}
        empty = torch.zeros(0, SIZE, SIZE, dtype=torch.bool)
        return [
            Prediction(torch.stack([torch.as_tensor(m).bool() for m in answers[s]]) if s in answers else empty, torch.zeros(0, 4), torch.zeros(0), "fake")
            for s in sentences
        ]


def test_official_records_score_the_union_and_count_silence_as_zero(monkeypatch, tmp_path):
    Image.new("RGB", (SIZE, SIZE)).save(tmp_path / "image.png")
    monkeypatch.setattr(refcoco, "decode_mask", lambda segmentation, h, w: OBJECTS[1][1])
    rows = pd.DataFrame([{"file_name": "image.png", "height": SIZE, "width": SIZE, "image_id": 7, "sent_id": i, "relation": None,
                          "sentence": s, "segmentation": "referent"} for i, s in enumerate(("first", "both", "silent"))])
    records = official.evaluate_image(FakeMethod(), FakeBenchmark(tmp_path), rows)
    assert [(r["sent_id"], r["iou"], r["inter"], r["union"], r["n_masks"]) for r in records] == [
        (0, 1.0, 100, 100, 1), (1, 0.5, 100, 200, 2), (2, 0.0, 0, 100, 0)]


def test_a_cancelled_run_repeats_unfinished_images(tmp_path):
    lines = [json.dumps({"image_id": i, "sent_id": s}) for i, s in ((1, 10), (1, 11), (2, 20))]
    path = tmp_path / "records.jsonl"
    path.write_text("\n".join(lines) + '\n{"image_id": 2, "sent')  # image 2 was cut off
    expected = pd.Series({1: 2, 2: 2})  # expressions per image
    assert sorted(r["sent_id"] for r in official.load_records(path, expected)) == [10, 11]
