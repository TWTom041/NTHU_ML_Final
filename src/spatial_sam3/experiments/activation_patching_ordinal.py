"""Activation patching for ordinal and relative prompt pairs (routes and measures as in
`activation_patching`). The two prompts of a pair differ in one word:

  extreme          the leftmost X / the rightmost X, on the horizontal cases of `prompt_sensitivity`
  second           the second X from the left / ... right; >= 4 instances of X,
                   first / second = second-from-left / second-from-right instance
  second, plain    control: the same cases and instances with `the X on the left / right`
  relative         the X next to the A / the X next to the B; two instances of X, each clearly
                   nearest to a different single-instance category

The second-from-left instance is also left of the second-from-right one, so a model that only
reads "left" moves the `second` margin the right way too. The effect's sign therefore does not
show that the ordinal is understood; the top-1 rows do: under the two unpatched prompts, how
often is the instance under the overall top query the referent, or the extreme instance on
the named side.

    scripts/gpu_slot uv run python -m spatial_sam3.experiments.activation_patching_ordinal
"""

import argparse
import json
from collections import Counter

import numpy as np
from pycocotools.coco import COCO

from spatial_sam3.data import splits
from spatial_sam3.experiments import activation_patching as patching
from spatial_sam3.experiments import prompt_sensitivity
from spatial_sam3.experiments.activation_patching import PairCase
from spatial_sam3.paths import DATA_ROOT, RESULTS_DIR

SEED = 0
CASES_PER_KIND = 200
MIN_GAP = 0.05  # x-centre gap / image width between ranks 1-2 and 2-3, from either side
MIN_AREA_SECOND = 0.005  # referent area / image area
MIN_AREA_RELATIVE = 0.0025  # referent and anchor area / image area
NEAREST_RATIO = 0.67  # distance of the nearest X to the anchor / distance of the runner-up
EXTREME, SECOND, SECOND_PLAIN, RELATIVE = KINDS = ("extreme", "second", "second, plain left/right", "relative")
OUT = RESULTS_DIR / "activation_patching_ordinal"


def annotations(coco: COCO, image_id: int) -> dict[int, list[dict]]:
    """All annotations by category, without the categories that have a crowd region: ranks and
    single anchors need every instance outlined."""
    by_cat: dict[int, list[dict]] = {}
    for a in coco.loadAnns(coco.getAnnIds(imgIds=[image_id])):
        by_cat.setdefault(a["category_id"], []).append(a)
    return {c: g for c, g in by_cat.items() if not any(a["iscrowd"] for a in g)}


def normalized_boxes(group: list[dict], w: int, h: int) -> np.ndarray:
    return np.array([[x / w, y / h, (x + bw) / w, (y + bh) / h] for x, y, bw, bh in (a["bbox"] for a in group)])


def second_pair(boxes: np.ndarray, area: np.ndarray) -> tuple[int, int] | None:
    if len(boxes) < 4:
        return None
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    order = cx.argsort()
    gaps = np.diff(cx[order])
    first, second = int(order[1]), int(order[-2])
    separated = min(gaps[0], gaps[1], gaps[-2], gaps[-1]) >= MIN_GAP and cx[second] - cx[first] >= prompt_sensitivity.MIN_SEPARATION
    return (first, second) if separated and min(area[first], area[second]) >= MIN_AREA_SECOND else None


def relative_pair(cat_id: int, groups: dict[int, list[dict]], w: int, h: int) -> tuple[int, int, int, int] | None:
    """(first, second, anchor category of first, of second), the clearest anchor per instance."""
    group = groups[cat_id]

    def centre(a: dict) -> np.ndarray:
        x, y, bw, bh = a["bbox"]
        return np.array([x + bw / 2, y + bh / 2])

    if len(group) < 2:
        return None
    centres = np.stack([centre(a) for a in group])
    clearest: dict[int, tuple[float, int]] = {}
    for anchor_cat, anchors in groups.items():
        if anchor_cat == cat_id or len(anchors) != 1:
            continue
        distance = np.linalg.norm(centres - centre(anchors[0]), axis=1)
        nearest, runner_up = distance.argsort()[:2]
        ratio = distance[nearest] / max(distance[runner_up], 1e-9)
        if ratio <= NEAREST_RATIO and min(group[nearest]["area"], anchors[0]["area"]) >= MIN_AREA_RELATIVE * w * h:
            clearest[int(nearest)] = min(clearest.get(int(nearest), (np.inf, -1)), (float(ratio), anchor_cat))
    if len(clearest) < 2:
        return None
    first, second = sorted(clearest, key=clearest.get)[:2]
    return first, second, clearest[first][1], clearest[second][1]


def find_cases(coco: COCO, image_ids: list[int]) -> list[PairCase]:
    cases = [
        PairCase(EXTREME, c.image_id, c.file_name, c.category, (f"the leftmost {c.category}", f"the rightmost {c.category}"), c.boxes_xyxy, c.first, c.second)
        for c in prompt_sensitivity.find_cases(coco, image_ids)
        if c.axis == "horizontal"
    ]
    found: dict[str, list[PairCase]] = {k: [] for k in KINDS[1:]}
    for image_id in map(int, np.random.default_rng(SEED).permutation(image_ids)):
        info = coco.imgs[image_id]
        w, h = info["width"], info["height"]
        groups = annotations(coco, image_id)
        for cat_id, group in groups.items():
            x = coco.cats[cat_id]["name"]
            boxes = normalized_boxes(group, w, h)
            common = (image_id, info["file_name"], x)
            pair = second_pair(boxes, np.array([a["area"] / (w * h) for a in group]))
            if pair:
                found[SECOND].append(PairCase(SECOND, *common, (f"the second {x} from the left", f"the second {x} from the right"), boxes, *pair))
                found[SECOND_PLAIN].append(PairCase(SECOND_PLAIN, *common, (f"the {x} on the left", f"the {x} on the right"), boxes, *pair))
            relative = relative_pair(cat_id, groups, w, h)
            if relative:
                first, second, a, b = relative
                prompts = tuple(f"the {x} next to the {coco.cats[c]['name']}" for c in (a, b))
                found[RELATIVE].append(PairCase(RELATIVE, *common, prompts, boxes, first, second))
    return cases + [c for k in KINDS[1:] for c in found[k][:CASES_PER_KIND]]


def top_instances(case: PairCase, choice: list[int]) -> list[str]:
    """What the instance under the overall top query is, for each unpatched prompt."""
    centre = case.boxes_xyxy[:, 0] + case.boxes_xyxy[:, 2]
    out = []
    for condition, referent, opposite, extreme in (
        (patching.FIRST, case.first, case.second, int(centre.argmin())),
        (patching.SECOND, case.second, case.first, int(centre.argmax())),
    ):
        top = choice[condition]
        named_side = case.group != RELATIVE and top == extreme
        out.append(TOP1[0] if top == referent else TOP1[1] if named_side else TOP1[2] if top == opposite else TOP1[3] if top >= 0 else TOP1[4])
    return out


TOP1 = ("referent", "extreme on the named side", "referent of the other prompt", "another X", "no annotated X")
INTRO = """# Activation patching, ordinal and relative prompts — plain SAM3, dev split

Prompt pairs: extreme = `the leftmost X` / `the rightmost X`; second = `the second X from the left` / `... right` (>= 4 instances of X, margin
between the second-from-left and second-from-right instances); second, plain left/right = the same cases and instances with `the X on the left` /
`... right`; relative = `the X next to the A` / `the X next to the B`.

"""
NOTE = """
## Which instance is chosen (overall top query, unpatched, both prompts)

The second-from-left instance is also left of the second-from-right one: a right-direction effect for `second` does not show that the ordinal is
understood, only that the side word is used. These rows separate the two.

"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="smoke test on N cases per kind; prints without writing results")
    args = parser.parse_args()
    coco = COCO(str(DATA_ROOT / "coco/annotations/instances_train2014.json"))
    cases = find_cases(coco, sorted(splits.read_split("dev")))
    if args.limit:
        cases = [c for k in KINDS for c in [c for c in cases if c.group == k][: args.limit]]
    print("cases:", dict(Counter(c.group for c in cases)), flush=True)
    records, summary = patching.run(cases, None if args.limit else patching.CACHE_DIR / "b1c_ordinal.pt")
    for case, record in zip(cases, records):
        record["top1"] = top_instances(case, record["choice"])
    for kind, s in summary.items():
        rs = [r for r in records if r["group"] == kind]
        outcomes = Counter(t for r in rs for t in r["top1"])
        s["mean_instances"] = float(np.mean([r["num_instances"] for r in rs]))
        s["chance_top1"] = float(np.mean([1 / r["num_instances"] for r in rs]))
        s["top1"] = {t: outcomes[t] / (2 * len(rs)) for t in TOP1}
    rows = [("mean instances of X", lambda s: f"{s['mean_instances']:.2f}"), ("chance", lambda s: f"{s['chance_top1']:.3f}")]
    rows += [(t, lambda s, t=t: f"{s['top1'][t]:.3f}") for t in TOP1]
    markdown = INTRO + patching.to_markdown(summary) + NOTE + "\n".join(patching.table(summary, rows)) + "\n"
    if not args.limit:
        OUT.with_suffix(".json").write_text(json.dumps({"summary": summary, "records": records}, indent=2))
        OUT.with_suffix(".md").write_text(markdown)
    print(markdown)


if __name__ == "__main__":
    main()
