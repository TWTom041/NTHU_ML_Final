"""B1(a) prompt sensitivity: does SAM3 respond to left/right (top/bottom) at all, and
at which stage does the difference between opposite relations survive?

Cases: dev images (SPEC D5) with >= 2 non-crowd COCO instances of one category whose
extreme instances are well separated along an axis. For each case and phrasing template,
three prompts are run against one image encoding: `X`, `X <first>`, `X <second>` (e.g.
"the X on the left" / "the X on the right"). GT instances are matched to queries by box IoU.

Output metrics
  top1 accuracy        spatial prompt's highest-scoring instance is the referent
  sensitivity          top-1 instance differs between the two opposite prompts (SPEC §1)
  directional gain     half the change in (s[first] - s[second]) between the two prompts;
                       > 0 means the words push scores the right way
  thresholded outcome  what Sam3Processor returns (score > 0.5) under a spatial prompt,
                       over the two extreme instances: both / referent only / other only / neither
  stage ratio          d(first, second) / d(X, first) at each stage boundary: how much of
                       the change caused by adding a relation depends on *which* relation

    GPUS=1 scripts/art2 uv run python -m spatial_sam3.experiments.b1a_prompt_sensitivity
"""

import json
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pycocotools.coco import COCO

from spatial_sam3.data import refcoco, splits
from spatial_sam3.masks import box_iou_xyxy
from spatial_sam3.paths import DATA_ROOT, RESULTS_DIR
from spatial_sam3.sam3_runner import Grounding, Sam3Runner

SEED = 0
CASES_PER_AXIS = 200
MIN_AREA_FRAC = 0.01  # instance area / image area
MIN_SEPARATION = 0.15  # center distance of the extreme instances / image extent
MATCH_IOU = 0.5
SELECT_THRESHOLD = 0.5  # Sam3Processor default confidence threshold
# Per axis: phrasing templates (first relation, second relation); {x} is the category name.
TEMPLATES = {
    "horizontal": [
        ("{x} on the left", "{x} on the right"),
        ("the {x} on the left", "the {x} on the right"),
        ("left {x}", "right {x}"),
    ],
    "vertical": [
        ("{x} at the top", "{x} at the bottom"),
        ("the {x} at the top", "the {x} at the bottom"),
        ("top {x}", "bottom {x}"),
    ],
}
OUTCOMES = ("both", "referent only", "other only", "neither")
STAGES = ("text_tokens", "fused_memory", "queries", "pooled_prompt", "scores")
OUT_JSON = RESULTS_DIR / "b1a_prompt_sensitivity.json"
OUT_MD = RESULTS_DIR / "b1a_prompt_sensitivity.md"


@dataclass
class Case:
    image_id: int
    file_name: str
    width: int
    height: int
    category: str
    axis: str
    boxes_xyxy: np.ndarray  # (N, 4) normalized, all qualifying instances
    first: int  # index of the leftmost / topmost instance
    second: int  # index of the rightmost / bottommost instance


def find_cases(coco: COCO, image_ids: list[int]) -> list[Case]:
    rng = np.random.default_rng(SEED)
    order = rng.permutation(image_ids)
    cases: dict[str, list[Case]] = {axis: [] for axis in TEMPLATES}
    for image_id in order:
        info = coco.imgs[int(image_id)]
        w, h = info["width"], info["height"]
        anns = coco.loadAnns(coco.getAnnIds(imgIds=[int(image_id)], iscrowd=False))
        by_cat: dict[int, list] = {}
        for a in anns:
            if a["area"] >= MIN_AREA_FRAC * w * h:
                by_cat.setdefault(a["category_id"], []).append(a)
        for cat_id, group in by_cat.items():
            if len(group) < 2:
                continue
            boxes = np.array(
                [[x / w, y / h, (x + bw) / w, (y + bh) / h] for x, y, bw, bh in (a["bbox"] for a in group)]
            )
            centers = {"horizontal": (boxes[:, 0] + boxes[:, 2]) / 2, "vertical": (boxes[:, 1] + boxes[:, 3]) / 2}
            for axis, c in centers.items():
                if len(cases[axis]) >= CASES_PER_AXIS:
                    continue
                first, second = int(c.argmin()), int(c.argmax())
                if c[second] - c[first] >= MIN_SEPARATION:
                    cases[axis].append(
                        Case(int(image_id), info["file_name"], w, h, coco.cats[cat_id]["name"], axis, boxes, first, second)
                    )
        if all(len(v) >= CASES_PER_AXIS for v in cases.values()):
            break
    return [c for axis in TEMPLATES for c in cases[axis]]


def instance_scores(g: Grounding, boxes: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Per prompt and instance: matched query score (0 if unmatched) and query index."""
    ious = torch.stack([box_iou_xyxy(boxes, g.boxes_xyxy[p]) for p in range(g.logits.shape[0])])  # (P, N, Q)
    best_iou, best_q = ious.max(-1)
    scores = torch.gather(g.scores, 1, best_q)  # (P, N)
    scores = torch.where(best_iou >= MATCH_IOU, scores, torch.zeros_like(scores))
    return scores.cpu().numpy(), best_q.cpu().numpy()


def cos_dist(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(1 - F.cosine_similarity(a.flatten(), b.flatten(), dim=0))


def stage_distances(g: Grounding, slot: int) -> dict[str, tuple[float, float]]:
    """For each stage: (d(first, second), d(X, first)). Prompts are ordered X, first, second."""
    s = g.stages
    valid = ~s["text_mask"]  # language_mask is True on padding
    text = torch.stack([s["text_tokens"][p][valid[p]].mean(0) for p in range(3)])
    mem = s["fused_memory"]
    queries = s["queries"][:, slot]
    pooled = s["pooled_prompt"]
    logits = g.logits
    return {
        "text_tokens": (cos_dist(text[1], text[2]), cos_dist(text[0], text[1])),
        "fused_memory": (float((mem[1] - mem[2]).norm()), float((mem[0] - mem[1]).norm())),
        "queries": (cos_dist(queries[1], queries[2]), cos_dist(queries[0], queries[1])),
        "pooled_prompt": (cos_dist(pooled[1], pooled[2]), cos_dist(pooled[0], pooled[1])),
        "scores": (float((logits[1] - logits[2]).norm()), float((logits[0] - logits[1]).norm())),
    }


def outcome(referent: float, other: float) -> str:
    r, o = referent > SELECT_THRESHOLD, other > SELECT_THRESHOLD
    return OUTCOMES[0] if r and o else OUTCOMES[1] if r else OUTCOMES[2] if o else OUTCOMES[3]


def run_case(runner: Sam3Runner, case: Case) -> list[dict]:
    image = Image.open(refcoco.image_path(case.file_name)).convert("RGB")
    features = runner.encode_image(image)
    boxes = None
    records = []
    for first_tmpl, second_tmpl in TEMPLATES[case.axis]:
        noun = case.category
        prompts = [noun, first_tmpl.format(x=noun), second_tmpl.format(x=noun)]
        g = runner.ground(features, prompts, capture=True)
        if boxes is None:
            boxes = torch.as_tensor(case.boxes_xyxy, dtype=torch.float32, device=g.logits.device)
        scores, slots = instance_scores(g, boxes)
        f, s = case.first, case.second
        top1 = scores.argmax(1)
        records.append(
            {
                "image_id": case.image_id,
                "category": noun,
                "axis": case.axis,
                "template": first_tmpl,
                "num_instances": len(case.boxes_xyxy),
                "prompts": prompts,
                "scores_first": scores[:, f].tolist(),
                "scores_second": scores[:, s].tolist(),
                "matched": bool((scores[0, [f, s]] > 0).all()),
                "top1_correct_first": bool(top1[1] == f),
                "top1_correct_second": bool(top1[2] == s),
                "top1_bare_is_first": bool(top1[0] == f),
                "sensitive": bool(top1[1] != top1[2]),
                "directional_gain": float(((scores[1, f] - scores[1, s]) - (scores[2, f] - scores[2, s])) / 2),
                "outcome_first": outcome(scores[1, f], scores[1, s]),
                "outcome_second": outcome(scores[2, s], scores[2, f]),
                "presence": g.presence_logits.sigmoid().tolist(),
                "stages": stage_distances(g, int(slots[0, f])),
            }
        )
    return records


def summarize(records: list[dict]) -> dict:
    out = {}
    for axis, templates in TEMPLATES.items():
        for first_tmpl, _ in templates:
            rs = [r for r in records if r["axis"] == axis and r["template"] == first_tmpl and r["matched"]]
            if not rs:
                continue
            ratios = {
                stage: float(np.median([r["stages"][stage][0] / max(r["stages"][stage][1], 1e-12) for r in rs]))
                for stage in STAGES
            }
            gains = np.array([r["directional_gain"] for r in rs])
            outcomes = [r["outcome_first"] for r in rs] + [r["outcome_second"] for r in rs]
            out[first_tmpl] = {
                "cases": len(rs),
                "mean_instances": float(np.mean([r["num_instances"] for r in rs])),
                "chance_top1": float(np.mean([1 / r["num_instances"] for r in rs])),
                "top1_bare_is_first": float(np.mean([r["top1_bare_is_first"] for r in rs])),
                "top1_acc_first_prompt": float(np.mean([r["top1_correct_first"] for r in rs])),
                "top1_acc_second_prompt": float(np.mean([r["top1_correct_second"] for r in rs])),
                "sensitivity": float(np.mean([r["sensitive"] for r in rs])),
                "directional_gain_mean": float(gains.mean()),
                "directional_gain_positive_rate": float((gains > 0).mean()),
                **{f"outcome_{o}": outcomes.count(o) / len(outcomes) for o in OUTCOMES},
                "presence_bare": float(np.mean([r["presence"][0] for r in rs])),
                "presence_spatial": float(np.mean([(r["presence"][1] + r["presence"][2]) / 2 for r in rs])),
                "median_stage_ratio": ratios,
            }
    return out


def to_markdown(summary: dict) -> str:
    axes = list(summary)
    rows = [
        ("cases (both extremes detected)", "cases", "{:d}"),
        ("mean instances per case", "mean_instances", "{:.2f}"),
        ("chance top-1", "chance_top1", "{:.3f}"),
        ("top-1 = first instance, bare noun", "top1_bare_is_first", "{:.3f}"),
        ("top-1 accuracy, first prompt (left/top)", "top1_acc_first_prompt", "{:.3f}"),
        ("top-1 accuracy, second prompt (right/bottom)", "top1_acc_second_prompt", "{:.3f}"),
        ("sensitivity (top-1 differs)", "sensitivity", "{:.3f}"),
        ("directional gain, mean", "directional_gain_mean", "{:+.4f}"),
        ("directional gain > 0 rate", "directional_gain_positive_rate", "{:.3f}"),
        *((f"returned @0.5: {o}", f"outcome_{o}", "{:.3f}") for o in OUTCOMES),
        ("presence, bare noun", "presence_bare", "{:.3f}"),
        ("presence, spatial prompts", "presence_spatial", "{:.3f}"),
    ]
    lines = ["| metric | " + " | ".join(axes) + " |", "|---|" + "---:|" * len(axes)]
    for label, key, fmt in rows:
        lines.append(f"| {label} | " + " | ".join(fmt.format(summary[a][key]) for a in axes) + " |")
    lines.append("")
    lines.append("Median stage ratio d(first, second) / d(X, first):")
    lines.append("")
    lines.append("| stage | " + " | ".join(axes) + " |")
    lines.append("|---|" + "---:|" * len(axes))
    for stage in STAGES:
        lines.append(f"| {stage} | " + " | ".join(f"{summary[a]['median_stage_ratio'][stage]:.3f}" for a in axes) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    coco = COCO(str(DATA_ROOT / "coco/annotations/instances_train2014.json"))
    cases = find_cases(coco, sorted(splits.read_split("dev")))
    runner = Sam3Runner(amp_dtype=torch.float16)
    records = []
    for i, case in enumerate(cases):
        records.extend(run_case(runner, case))
        if i % 50 == 0:
            print(f"{i}/{len(cases)}", flush=True)
    summary = summarize(records)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"summary": summary, "records": records}, indent=2))
    OUT_MD.write_text("# B1(a) prompt sensitivity — plain SAM3, dev split\n\n" + to_markdown(summary))
    print(OUT_MD.read_text())


if __name__ == "__main__":
    main()
