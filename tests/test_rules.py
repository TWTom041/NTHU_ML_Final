"""Geometry rules on hand-placed boxes, driven by parsed sentences."""

import pytest
import torch

from spatial_sam3.parser import parse
from spatial_sam3.rules import MAX_CANDIDATES, Candidate, candidates, select


def at(query: int, cx: float, cy: float, size: float = 0.1, score: float = 0.9) -> Candidate:
    h = size / 2
    return Candidate(query, score, torch.tensor([cx - h, cy - h, cx + h, cy + h]))


# Four objects in a row, deliberately not listed in spatial order. Left to right: 1, 3, 0, 2.
ROW = [at(0, 0.6, 0.5), at(1, 0.1, 0.5), at(2, 0.9, 0.5), at(3, 0.35, 0.5)]


@pytest.mark.parametrize(
    ("sentence", "query"),
    [
        ("the cup on the left", 1),
        ("the cup on the right", 2),
        ("leftmost cup", 1),
        ("second cup from the left", 3),
        ("second cup from the right", 0),
        ("third cup from the left", 0),
        ("last cup from the left", 2),
        ("fifth cup from the left", 2),  # more than there are: the farthest one
    ],
)
def test_absolute_and_ordinal(sentence, query):
    assert select(parse(sentence), ROW, []).query == query


def test_top_and_bottom_follow_image_coordinates():
    column = [at(0, 0.5, 0.8), at(1, 0.5, 0.2)]
    assert select(parse("top shelf"), column, []).query == 1
    assert select(parse("bottom shelf"), column, []).query == 0


@pytest.mark.xfail(strict=True, reason="known bug: 'last ... on the right' counts from the right and returns the leftmost")
def test_last_on_the_right_is_the_rightmost():
    assert select(parse("last cup on the right"), ROW, []).query == 2


def test_near_picks_the_candidate_closest_to_the_anchor():
    assert select(parse("cup next to the laptop"), ROW, [at(9, 0.8, 0.5)]).query == 2


def test_side_of_anchor_outranks_distance():
    # Query 0 is nearest to the anchor (0.55) but lies right of it.
    anchor = [at(9, 0.55, 0.5, size=0.05)]
    assert select(parse("cup left of the laptop"), ROW, anchor).query == 3


def test_above_and_below_the_anchor():
    cups = [at(0, 0.5, 0.2), at(1, 0.5, 0.9)]
    anchor = [at(9, 0.5, 0.5)]
    assert select(parse("cup above the table"), cups, anchor).query == 0
    assert select(parse("cup below the table"), cups, anchor).query == 1


def test_between_two_anchors():
    assert select(parse("cup between the plates"), ROW, [at(8, 0.2, 0.5), at(9, 0.5, 0.5)]).query == 3


def test_anchor_must_not_be_a_target_candidate():
    # "chair next to the chair": the best anchor detection is candidate 1 itself, so the next one is used.
    assert select(parse("chair next to the chair"), ROW, [at(1, 0.1, 0.5), at(9, 0.8, 0.5)]).query == 2
    assert select(parse("chair next to the chair"), ROW, [at(1, 0.1, 0.5)]) is None


def test_unresolved_expressions_return_none():
    assert select(parse("the cup on the left"), [], []) is None
    assert select(parse("cup next to the laptop"), ROW, []) is None
    assert select(parse("red cup"), ROW, []) is None


def test_candidates_are_sorted_thresholded_and_deduplicated():
    boxes = torch.tensor([
        [0.10, 0.10, 0.30, 0.30],
        [0.11, 0.10, 0.31, 0.30],  # near-duplicate of box 0 with a higher score
        [0.60, 0.60, 0.80, 0.80],
        [0.40, 0.40, 0.50, 0.50],  # below the score threshold
    ])
    kept = candidates(torch.tensor([0.7, 0.8, 0.9, 0.1]), boxes)
    assert [c.query for c in kept] == [2, 1]


def test_candidates_are_capped():
    n = MAX_CANDIDATES + 5
    x = torch.arange(n) / n
    boxes = torch.stack([x, torch.zeros(n), x + 0.5 / n, torch.ones(n)], dim=1)
    assert len(candidates(torch.full((n,), 0.9), boxes)) == MAX_CANDIDATES
