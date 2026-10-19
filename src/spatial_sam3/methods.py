"""Method registry: one interface for every segmentation pipeline (SPEC E1, P2, S2).

A method maps (image, sentence) to a `Prediction`: zero or more HxW bool masks (scored as
their union, SPEC §1), one pixel box per mask, and the route that produced them.

  predict(image, sentence, timer)          single stream: CLI, latency benchmark
  predict_batch(image, sentences, timer)   one SAM3 image encoding shared by all sentences of
                                           an image (offline evaluation); same outputs

Per-stage wall-clock times accumulate into an optional `StageTimer` (CUDA-synchronized at
stage boundaries). Stage names: `STAGES`.

Registering a pipeline = one `REGISTRY` entry whose `build` returns a `Method`; e.g. a
SAM3-Sp checkpoint is `Sam3Method(runner)` over a Sam3Runner whose model was patched with
`spatial_sam3.sam3sp.build` + `load`.
"""

import time
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import cache

import torch
from PIL import Image

from spatial_sam3.masks import upsample_mask_logits
from spatial_sam3.parser import parse
from spatial_sam3.rules import candidates, select
from spatial_sam3.sam3_runner import Sam3Runner

SAM3_BATCH = 8  # prompts per SAM3 grounding call
RULES_BATCH = 16
# load and output are timed by callers (latency benchmark); the rest inside methods.
STAGES = ("load", "parse", "encode", "ground", "rules", "postprocess", "output")


class StageTimer:
    """Accumulates seconds per pipeline stage; syncs CUDA so GPU work lands in its stage."""

    def __init__(self) -> None:
        self.seconds: dict[str, float] = defaultdict(float)
        self._cuda = torch.cuda.is_available()

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        if self._cuda:
            torch.cuda.synchronize()
        start = time.perf_counter()
        try:
            yield
        finally:
            if self._cuda:
                torch.cuda.synchronize()
            self.seconds[name] += time.perf_counter() - start


def _stage(timer: StageTimer | None, name: str):
    return nullcontext() if timer is None else timer.stage(name)


@dataclass
class Prediction:
    masks: torch.Tensor  # (N, H, W) bool; N = 0 means nothing selected
    boxes: torch.Tensor  # (N, 4) pixel xyxy
    scores: torch.Tensor  # (N,)
    route: str  # which branch produced the masks, e.g. "sam3" or "rules"

    def union(self) -> torch.Tensor:
        """(H, W) bool union of the selected masks (the scored prediction)."""
        return self.masks.any(0)

    def union_box(self) -> list[float] | None:
        """Pixel xyxy box enclosing all selected boxes, or None if nothing was selected."""
        if len(self.boxes) == 0:
            return None
        lo = self.boxes[:, :2].min(0).values
        hi = self.boxes[:, 2:].max(0).values
        return [float(v) for v in torch.cat([lo, hi])]


class Method(ABC):
    @abstractmethod
    def predict_batch(
        self, image: Image.Image, sentences: list[str], timer: StageTimer | None = None
    ) -> list[Prediction]: ...

    def predict(self, image: Image.Image, sentence: str, timer: StageTimer | None = None) -> Prediction:
        return self.predict_batch(image, [sentence], timer)[0]


def _pixel_scale(image: Image.Image, device) -> torch.Tensor:
    w, h = image.size
    return torch.tensor([w, h, w, h], device=device, dtype=torch.float32)


def sam3_top1(
    runner: Sam3Runner, features: dict, image: Image.Image, sentences: list[str], timer: StageTimer | None
) -> list[Prediction]:
    """SPEC §1 SAM3 baseline on encoded `features`: full sentence as prompt, top-1 query."""
    w, h = image.size
    scale = _pixel_scale(image, runner.device)
    out = []
    for start in range(0, len(sentences), SAM3_BATCH):
        chunk = sentences[start : start + SAM3_BATCH]
        with _stage(timer, "ground"):
            g = runner.ground(features, chunk)
        with _stage(timer, "postprocess"):
            rows = torch.arange(len(chunk), device=g.scores.device)
            top = g.scores.argmax(1)
            masks = upsample_mask_logits(g.mask_logits[rows, top], h, w)
            boxes = g.boxes_xyxy[rows, top] * scale
            scores = g.scores[rows, top]
        out += [Prediction(masks[p : p + 1], boxes[p : p + 1], scores[p : p + 1], "sam3") for p in range(len(chunk))]
    return out


class Sam3Method(Method):
    """Plain SAM3 (or any model behind a Sam3Runner): full sentence, top-1 query."""

    def __init__(self, runner: Sam3Runner):
        self.runner = runner

    @torch.inference_mode()
    def predict_batch(self, image, sentences, timer=None):
        with _stage(timer, "encode"):
            features = self.runner.encode_image(image)
        return sam3_top1(self.runner, features, image, sentences, timer)


class RulesMethod(Method):
    """Track A rules (SPEC M1 + M2, logic of experiments/rules_dev.py): parse; for
    expressions whose relation type is in `relations`, ground the target (and anchor)
    phrase, take candidates (score >= 0.3, dedup at box IoU 0.7) and apply the geometry
    rule. Other relation types and unresolved expressions fall back to plain SAM3."""

    def __init__(self, runner: Sam3Runner, relations: frozenset[str]):
        self.runner = runner
        self.relations = relations

    @torch.inference_mode()
    def predict_batch(self, image, sentences, timer=None):
        w, h = image.size
        with _stage(timer, "parse"):
            parsed = [parse(s) for s in sentences]
            routed = [p.relation in self.relations for p in parsed]
            prompts = sorted(
                {p.target for p, r in zip(parsed, routed) if r} | {p.anchor for p, r in zip(parsed, routed) if r and p.anchor}
            )
        with _stage(timer, "encode"):
            features = self.runner.encode_image(image)
        preds: list[Prediction | None] = [None] * len(sentences)
        if prompts:
            with _stage(timer, "ground"):
                groundings = [
                    self.runner.ground(features, prompts[s : s + RULES_BATCH]) for s in range(0, len(prompts), RULES_BATCH)
                ]
                scores = torch.cat([g.scores for g in groundings])
                boxes = torch.cat([g.boxes_xyxy for g in groundings])
                mask_logits = torch.cat([g.mask_logits for g in groundings])
            index = {p: i for i, p in enumerate(prompts)}
            scale = _pixel_scale(image, self.runner.device)
            for i, (p, r) in enumerate(zip(parsed, routed)):
                if not r:
                    continue
                t = index[p.target]
                with _stage(timer, "rules"):
                    cands = candidates(scores[t], boxes[t])
                    anchors = candidates(scores[index[p.anchor]], boxes[index[p.anchor]]) if p.anchor else []
                    chosen = select(p, cands, anchors)
                if chosen is None:
                    continue
                with _stage(timer, "postprocess"):
                    mask = upsample_mask_logits(mask_logits[t, chosen.query], h, w)
                    preds[i] = Prediction(
                        mask[None],
                        (chosen.box * scale)[None],
                        torch.tensor([chosen.score], device=mask.device),
                        "rules",
                    )
        fallback = [i for i, pred in enumerate(preds) if pred is None]
        if fallback:
            for i, pred in zip(fallback, sam3_top1(self.runner, features, image, [sentences[i] for i in fallback], timer)):
                preds[i] = pred
        return preds


@cache
def plain_sam3_runner() -> Sam3Runner:
    """The frozen SAM3 shared by all methods built in this process (fp16 autocast, SPEC G0)."""
    return Sam3Runner(amp_dtype=torch.float16)


@dataclass(frozen=True)
class MethodSpec:
    description: str
    build: Callable[[], Method]


REGISTRY: dict[str, MethodSpec] = {
    "sam3": MethodSpec(
        "plain SAM3: full sentence as prompt, top-1 query",
        lambda: Sam3Method(plain_sam3_runner()),
    ),
    "rules": MethodSpec(
        "parser + geometry rules for absolute/ordinal/relative expressions, SAM3 fallback",
        lambda: RulesMethod(plain_sam3_runner(), frozenset({"absolute", "ordinal", "relative"})),
    ),
    "rules-rel": MethodSpec(
        "geometry rules for relative expressions only, plain SAM3 otherwise",
        lambda: RulesMethod(plain_sam3_runner(), frozenset({"relative"})),
    ),
}
# Current best pipeline on dev; becomes the final pipeline once declared (SPEC P2).
DEFAULT_METHOD = "rules-rel"


def build(name: str) -> Method:
    if name not in REGISTRY:
        raise KeyError(f"unknown method {name!r}; registered: {', '.join(REGISTRY)}")
    return REGISTRY[name].build()
