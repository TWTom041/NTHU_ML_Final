"""Method registry: one interface for every segmentation pipeline (SPEC E1, P2, S2).

A method maps (image, sentence) to a `Prediction`: zero or more HxW bool masks (scored as
their union, SPEC §1), one pixel box per mask, and the route that produced them.

  predict(image, sentence, timer)          single stream: CLI, latency benchmark
  predict_batch(image, sentences, timer)   one SAM3 image encoding shared by all sentences of
                                           an image (offline evaluation); same outputs

Per-stage wall-clock times accumulate into an optional `StageTimer` (CUDA-synchronized at
stage boundaries). Stage names: `STAGES`.

Registering a pipeline = one `REGISTRY` entry whose `build` returns a `Method`.
"""

import io
import time
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import cache

import numpy as np
import torch
from PIL import Image

from spatial_sam3.masks import upsample_mask_logits
from spatial_sam3.parser import parse
from spatial_sam3.paths import ML_ROOT, REPO_ROOT
from spatial_sam3.rules import NEAR, candidates
from spatial_sam3.rules import select as rule_select
from spatial_sam3.sam3_runner import Sam3Runner

SAM3_BATCH = 8  # prompts per SAM3 grounding call
RULES_BATCH = 16
# load and output are timed by callers (latency benchmark); the rest inside methods.
STAGES = ("load", "parse", "encode", "ground", "rules", "render", "rerank", "postprocess", "output")
SAM3SP_CKPT_DIR = ML_ROOT / "ckpt/sam3sp"
LV_RENDER_JPEG_QUALITY = 92  # LV-ft was trained and tuned on renderings saved as JPEG q92 (lv_candidates)
LV_SENTENCE_MIN_SCORE = 0.05  # LVRerankMethod(source="sentence"): candidate floor and cap
LV_SENTENCE_MAX = 5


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


def assert_shared_vision(a: Sam3Runner, b: Sam3Runner) -> None:
    """Image features of `a` may be grounded by `b` only if their vision backbones are identical
    (true for SAM3 vs SAM3-Sp: its LoRA is on the text and fusion encoders only)."""
    pa = dict(a.model.backbone.vision_backbone.named_parameters())
    pb = dict(b.model.backbone.vision_backbone.named_parameters())
    assert pa.keys() == pb.keys() and all(torch.equal(pa[k], pb[k]) for k in pa), "vision backbones differ"


class RulesMethod(Method):
    """Track A rules (SPEC M1 + M2, logic of experiments/rules_dev.py): parse; for
    expressions whose relation type is in `relations` (relative ones only if their relation
    phrase is in `phrases`, when given), ground the target (and anchor) phrase with
    `rules_runner` (default: `runner`) on `runner`'s image encoding, take candidates (score >=
    0.3, dedup at box IoU 0.7) and apply the geometry rule. Other expressions and unresolved
    ones fall back to `runner` on the full sentence, top-1 query."""

    def __init__(
        self,
        runner: Sam3Runner,
        relations: frozenset[str],
        rules_runner: Sam3Runner | None = None,
        phrases: frozenset[str] | None = None,
    ):
        self.runner = runner
        self.rules_runner = rules_runner or runner
        if self.rules_runner is not runner:
            assert_shared_vision(runner, self.rules_runner)
        self.relations = relations
        self.phrases = phrases

    def routes(self, p) -> bool:
        if p.relation not in self.relations:
            return False
        return p.relation != "relative" or self.phrases is None or p.relation_phrase in self.phrases

    @torch.inference_mode()
    def predict_batch(self, image, sentences, timer=None):
        with _stage(timer, "parse"):
            parsed = [parse(s) for s in sentences]
        with _stage(timer, "encode"):
            features = self.runner.encode_image(image)
        preds = self.select(image, features, sentences, parsed, timer)
        return fill_fallback(self.runner, features, image, sentences, preds, timer)

    def select(self, image, features, sentences, parsed, timer=None) -> list["Prediction | None"]:
        """Rule selections for the routed expressions; None = not routed or unresolved."""
        w, h = image.size
        with _stage(timer, "parse"):
            routed = [self.routes(p) for p in parsed]
            prompts = sorted(
                {p.target for p, r in zip(parsed, routed) if r} | {p.anchor for p, r in zip(parsed, routed) if r and p.anchor}
            )
        preds: list[Prediction | None] = [None] * len(sentences)
        if prompts:
            with _stage(timer, "ground"):
                groundings = [
                    self.rules_runner.ground(features, prompts[s : s + RULES_BATCH])
                    for s in range(0, len(prompts), RULES_BATCH)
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
                    chosen = rule_select(p, cands, anchors)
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
        return preds


class LVRerankMethod(Method):
    """Track A hybrid (SPEC M4): for expressions whose relation type is in `relations`, candidate
    masks are rendered one by one and scored by the Laya Vision reranker (one `noul` question
    each); the argmax-P(true) candidate is returned (ties broken by the raw logit margin, as in
    experiments/lv_zs_dev.py). No candidates, or other relation types: `runner` on the full
    sentence, top-1 query.

    Candidate `source`:
      target    `runner`'s queries for the parsed target phrase (score >= 0.3, dedup at box IoU
                0.7, <= 20; as in experiments/lv_candidates.py, on which LV-ft was trained)
      sentence  `runner`'s queries for the full sentence (score >= LV_SENTENCE_MIN_SCORE, dedup
                at box IoU 0.7, <= LV_SENTENCE_MAX)"""

    def __init__(self, runner: Sam3Runner, reranker, relations: frozenset[str], source: str = "target"):
        from spatial_sam3.experiments.lv_candidates import render

        if source not in ("target", "sentence"):
            raise ValueError(f"unknown candidate source {source!r}")
        self.runner = runner
        self.reranker = reranker
        self.relations = relations
        self.source = source
        self._render = render

    def _jpeg(self, image: np.ndarray, mask: np.ndarray) -> bytes:
        buf = io.BytesIO()
        Image.fromarray(self._render(image, mask, self.reranker.variant)).save(
            buf, format="JPEG", quality=LV_RENDER_JPEG_QUALITY
        )
        return buf.getvalue()

    def candidate_sets(
        self, image: Image.Image, features: dict, sentences: list[str], parsed: list, timer: StageTimer | None = None
    ) -> list[tuple[list, torch.Tensor] | None]:
        """Per sentence: (candidates, (K, H, W) bool masks) if routed and K >= 1, else None."""
        w, h = image.size
        routed = [p.relation in self.relations for p in parsed]
        if self.source == "target":
            prompts = sorted({p.target for p, r in zip(parsed, routed) if r})
            keys = [p.target if r else None for p, r in zip(parsed, routed)]
            batch, kwargs = RULES_BATCH, {}
        else:
            prompts = [s for s, r in zip(sentences, routed) if r]
            keys = [s if r else None for s, r in zip(sentences, routed)]
            batch, kwargs = SAM3_BATCH, {"threshold": LV_SENTENCE_MIN_SCORE, "max_candidates": LV_SENTENCE_MAX}
        sets: list[tuple[list, torch.Tensor] | None] = [None] * len(sentences)
        if not prompts:
            return sets
        with _stage(timer, "ground"):
            groundings = [self.runner.ground(features, prompts[s : s + batch]) for s in range(0, len(prompts), batch)]
            scores = torch.cat([g.scores for g in groundings])
            boxes = torch.cat([g.boxes_xyxy for g in groundings])
            mask_logits = torch.cat([g.mask_logits for g in groundings])
        index = {p: i for i, p in enumerate(prompts)}
        for i, key in enumerate(keys):
            if key is None:
                continue
            t = index[key]
            with _stage(timer, "postprocess"):
                cands = candidates(scores[t], boxes[t], **kwargs)
                if cands:
                    sets[i] = (cands, upsample_mask_logits(mask_logits[t, [c.query for c in cands]], h, w))
        return sets

    @torch.inference_mode()
    def predict_batch(self, image, sentences, timer=None):
        with _stage(timer, "parse"):
            parsed = [parse(s) for s in sentences]
        with _stage(timer, "encode"):
            features = self.runner.encode_image(image)
        preds = self.select(image, features, sentences, parsed, timer)
        return fill_fallback(self.runner, features, image, sentences, preds, timer)

    def select(self, image, features, sentences, parsed, timer=None) -> list["Prediction | None"]:
        """Reranker picks for the routed expressions with >= 1 candidate; None otherwise."""
        preds: list[Prediction | None] = [None] * len(sentences)
        scale = _pixel_scale(image, self.runner.device)
        pixels = None
        for i, cand_set in enumerate(self.candidate_sets(image, features, sentences, parsed, timer)):
            if cand_set is None:
                continue
            cands, masks = cand_set
            if self.reranker.input == "geometry":  # text-only reranker: candidate geometry, no rendering
                with _stage(timer, "rerank"):
                    w, h = image.size
                    area = (masks.flatten(1).sum(1).float() / (w * h)).tolist()
                    geometry = [{"box_xyxy": [float(v) for v in c.box], "area_frac": a, "score": c.score}
                                for c, a in zip(cands, area)]
                    p_true, margin = self.reranker.score_geometry(sentences[i], w, h, geometry)
                route = "text"
            else:
                with _stage(timer, "render"):
                    if pixels is None:
                        pixels = np.asarray(image)
                    jpegs = [self._jpeg(pixels, m) for m in masks.cpu().numpy()]
                with _stage(timer, "rerank"):
                    p_true, margin = self.reranker.score(sentences[i], jpegs)
                route = "lv"
            k = max(range(len(cands)), key=lambda j: (p_true[j], margin[j]))
            preds[i] = Prediction(
                masks[k : k + 1],
                (cands[k].box * scale)[None],
                torch.tensor([p_true[k]], device=masks.device),
                route,
            )
        return preds


class CompositeMethod(Method):
    """Several selectors (RulesMethod / LVRerankMethod with disjoint relation types) on one
    image encoding: each expression takes the first selector's pick for its type; expressions
    no selector resolves fall back to `runner` on the full sentence, top-1 query."""

    def __init__(self, runner: Sam3Runner, selectors: list[Method]):
        assert all(s.runner is runner for s in selectors), "selectors must share the composite's runner"
        self.runner = runner
        self.selectors = selectors

    @torch.inference_mode()
    def predict_batch(self, image, sentences, timer=None):
        with _stage(timer, "parse"):
            parsed = [parse(s) for s in sentences]
        with _stage(timer, "encode"):
            features = self.runner.encode_image(image)
        preds: list[Prediction | None] = [None] * len(sentences)
        for selector in self.selectors:
            for i, pred in enumerate(selector.select(image, features, sentences, parsed, timer)):
                if preds[i] is None:
                    preds[i] = pred
        return fill_fallback(self.runner, features, image, sentences, preds, timer)


def fill_fallback(runner, features, image, sentences, preds, timer) -> list[Prediction]:
    """Replace unselected (None) predictions by plain top-1 of `runner` on the full sentence."""
    fallback = [i for i, pred in enumerate(preds) if pred is None]
    if fallback:
        for i, pred in zip(fallback, sam3_top1(runner, features, image, [sentences[i] for i in fallback], timer)):
            preds[i] = pred
    return preds


def _new_runner(device: str) -> Sam3Runner:
    """fp16 autocast on a GPU (SPEC G0), fp32 on the CPU."""
    return Sam3Runner(device, amp_dtype=None if device == "cpu" else torch.float16)


@cache
def plain_sam3_runner(device: str) -> Sam3Runner:
    """The frozen SAM3 shared by all methods built in this process."""
    return _new_runner(device)


@cache
def sam3sp_runner(name: str, device: str) -> Sam3Runner:
    """SAM3 patched and loaded with the SAM3-Sp checkpoint `$ML_ROOT/ckpt/sam3sp/<name>.pt`, or the
    committed copy `checkpoints/sam3sp_<name>.pt` when the training output is absent (one instance per
    checkpoint and process, shared by the methods that use it)."""
    from spatial_sam3 import sam3sp

    ckpt = SAM3SP_CKPT_DIR / f"{name}.pt"
    if not ckpt.exists():
        ckpt = REPO_ROOT / "checkpoints" / f"sam3sp_{name}.pt"
    runner = _new_runner(device)
    sam3sp.load(runner.model, ckpt)
    runner.model.eval()
    return runner


@cache
def lv_reranker(run: str):
    """Laya Vision over the bridge: LV-ft run name, or `zs-<variant>` for the published checkpoint."""
    from spatial_sam3.lv_bridge import LayaVisionReranker

    return LayaVisionReranker(run)


@cache
def laya_text_reranker(run: str):
    from spatial_sam3.lv_bridge import LayaTextReranker

    return LayaTextReranker(run)


@dataclass(frozen=True)
class MethodSpec:
    description: str
    build: Callable[[str], Method]  # device ("cuda" or "cpu") -> method


REGISTRY: dict[str, MethodSpec] = {
    "sam3": MethodSpec(
        "plain SAM3: full sentence as prompt, top-1 query",
        lambda device: Sam3Method(plain_sam3_runner(device)),
    ),
    "rules": MethodSpec(
        "parser + geometry rules for absolute/ordinal/relative expressions, SAM3 fallback",
        lambda device: RulesMethod(plain_sam3_runner(device), frozenset({"absolute", "ordinal", "relative"})),
    ),
    "rules-rel": MethodSpec(
        "geometry rules for relative expressions only, plain SAM3 otherwise",
        lambda device: RulesMethod(plain_sam3_runner(device), frozenset({"relative"})),
    ),
    "lv-zs": MethodSpec(
        "LV-zs: zero-shot Laya Vision (thaitea/laya-vision, `dim` rendering) argmax over SAM3 target-phrase "
        "candidates for ordinal + relative, plain SAM3 otherwise",
        lambda device: LVRerankMethod(plain_sam3_runner(device), lv_reranker("zs-dim"), frozenset({"ordinal", "relative"})),
    ),
    "lvft-ordrel": MethodSpec(
        "Track A hybrid: LV-ft reranker (dim-full-fp32head) over SAM3 candidates for ordinal + relative, plain SAM3 otherwise",
        lambda device: LVRerankMethod(plain_sam3_runner(device), lv_reranker("dim-full-fp32head"), frozenset({"ordinal", "relative"})),
    ),
    "laya-text-ft": MethodSpec(
        "Laya-text-ft (M5 ablation): text-only Laya (run text-v2-100m) on candidate geometry (box, area, SAM3 score) "
        "over SAM3 target-phrase candidates for ordinal + relative, plain SAM3 otherwise",
        lambda device: LVRerankMethod(plain_sam3_runner(device), laya_text_reranker("text-v2-100m"), frozenset({"ordinal", "relative"})),
    ),
    "hybrid": MethodSpec(
        "Track A hybrid as worded in SPEC M4: geometry rules (M2) for absolute + ordinal, LV-ft (M3) for relative, "
        "plain SAM3 when unresolved / no candidates",
        lambda device: CompositeMethod(plain_sam3_runner(device), [
            RulesMethod(plain_sam3_runner(device), frozenset({"absolute", "ordinal"})),
            LVRerankMethod(plain_sam3_runner(device), lv_reranker("dim-full-fp32head"), frozenset({"relative"})),
        ]),
    ),
    "sam3sp": MethodSpec(
        "SAM3-Sp v2 control (B4: LoRA text r1 + fusion r9, referring + localization loss): full sentence, top-1 query",
        lambda device: Sam3Method(sam3sp_runner("control", device)),
    ),
    "final": MethodSpec(
        "final pipeline (M4, results/final_select_dev.md): SAM3-Sp full sentence top-1; geometry rules over SAM3-Sp "
        "candidates for relative expressions with a near/next-to relation phrase (rules.NEAR), SAM3-Sp fallback",
        lambda device: RulesMethod(sam3sp_runner("control", device), frozenset({"relative"}), phrases=frozenset(NEAR)),
    ),
}
# The declared final pipeline (SPEC P2), selected on dev by experiments/final_select.py.
DEFAULT_METHOD = "final"


def build(name: str, device: str = "cuda") -> Method:
    """The rerankers (`lv-zs`, `lvft-ordrel`, `laya-text-ft`, `hybrid`) need a GPU."""
    if name not in REGISTRY:
        raise KeyError(f"unknown method {name!r}; registered: {', '.join(REGISTRY)}")
    return REGISTRY[name].build(device)
