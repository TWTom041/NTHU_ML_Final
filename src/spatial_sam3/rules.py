"""Geometry-rule selector over SAM3 candidates (SPEC M2, Track A rules-only).

Candidates are SAM3 queries for the parsed target phrase above a score threshold, with
near-duplicate boxes removed. Absolute and ordinal expressions sort candidates along the
parsed direction(s); relative expressions use the highest-scoring anchor instance and a
small set of geometric relations. Anything unresolved returns None (caller falls back).
"""

from dataclasses import dataclass

import torch

from spatial_sam3.masks import box_iou_xyxy
from spatial_sam3.parser import ParsedExpression

CANDIDATE_THRESHOLD = 0.3
DEDUP_IOU = 0.7
MAX_CANDIDATES = 20
NEAR = {"next to", "beside", "besides", "near", "nearby", "closest to", "nearest to", "against"}
ABOVE = {"above", "on top of"}
BELOW = {"below", "under", "underneath", "beneath"}


@dataclass
class Candidate:
    query: int
    score: float
    box: torch.Tensor  # normalized xyxy

    @property
    def cx(self) -> float:
        return float(self.box[0] + self.box[2]) / 2

    @property
    def cy(self) -> float:
        return float(self.box[1] + self.box[3]) / 2


def candidates(
    scores: torch.Tensor,
    boxes_xyxy: torch.Tensor,
    threshold: float = CANDIDATE_THRESHOLD,
    max_candidates: int = MAX_CANDIDATES,
) -> list[Candidate]:
    """Score-sorted, de-duplicated candidates for one prompt: scores (Q,), boxes (Q, 4)."""
    order = torch.argsort(scores, descending=True)
    kept: list[Candidate] = []
    for q in order.tolist():
        if float(scores[q]) < threshold or len(kept) >= max_candidates:
            break
        box = boxes_xyxy[q]
        if kept and float(box_iou_xyxy(box[None], torch.stack([c.box for c in kept])).max()) > DEDUP_IOU:
            continue
        kept.append(Candidate(q, float(scores[q]), box))
    return kept


def _direction_key(c: Candidate, directions: list[str]) -> float:
    key = 0.0
    for d in directions:
        key += {
            "left": c.cx,
            "right": -c.cx,
            "top": c.cy,
            "bottom": -c.cy,
            "center": abs(c.cx - 0.5) + abs(c.cy - 0.5),
        }[d]
    return key


def _distance(a: Candidate, b: Candidate) -> float:
    return ((a.cx - b.cx) ** 2 + (a.cy - b.cy) ** 2) ** 0.5


def select(parsed: ParsedExpression, cands: list[Candidate], anchors: list[Candidate]) -> Candidate | None:
    if not cands:
        return None
    if parsed.relation == "absolute" and parsed.directions:
        return min(cands, key=lambda c: _direction_key(c, parsed.directions))
    if parsed.relation == "ordinal":
        ordered = sorted(cands, key=lambda c: _direction_key(c, parsed.directions or ["left"]))
        index = parsed.index if parsed.index is not None else 1
        return ordered[-1] if index == -1 else ordered[min(index, len(ordered)) - 1]
    if parsed.relation == "relative" and anchors:
        # Anchor = best anchor instance that is not itself a target candidate.
        anchor = next(
            (a for a in anchors if all(float(box_iou_xyxy(a.box[None], c.box[None])) < DEDUP_IOU for c in cands)),
            None,
        )
        if anchor is None:
            return None
        phrase = parsed.relation_phrase
        pool = cands
        if phrase in ABOVE:
            pool = [c for c in cands if c.cy < anchor.cy] or cands
        elif phrase in BELOW:
            pool = [c for c in cands if c.cy > anchor.cy] or cands
        elif phrase == "left of":
            pool = [c for c in cands if c.cx < anchor.cx] or cands
        elif phrase == "right of":
            pool = [c for c in cands if c.cx > anchor.cx] or cands
        elif phrase in {"between", "in between"} and len(anchors) >= 2:
            a, b = anchors[0], anchors[1]
            mid = Candidate(-1, 0.0, (a.box + b.box) / 2)
            return min(cands, key=lambda c: _distance(c, mid))
        return min(pool, key=lambda c: _distance(c, anchor))
    return None
