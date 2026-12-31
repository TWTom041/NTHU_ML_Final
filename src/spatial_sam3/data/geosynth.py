"""Templated geometric set (geosynth).

Spatial referring expressions generated from COCO instance geometry on COCO train2014 images
used by no RefCOCO/+/g split, no Ref-L4 split and not by the custom set (unused pool, image id % 10 != 0;
the custom set draws from id % 10 == 0). Ground truth = the exact COCO instance mask of the referent.
Split into dev / test by a hash of the image id (50/50, image-disjoint). Never trained on.

Ambiguity rules (all geometry on COCO boxes, image-normalized):
  * categories with a crowd annotation are skipped; otherwise EVERY non-crowd instance of the
    category (any size) competes in the checks below, while the referent (and the anchor)
    must cover >= 1% of the image; 2 to MAX_INSTANCES instances (n counts all of them);
  * absolute left/right (top/bottom): the extreme instance's box center is >= 10% of the
    image width (height) from the runner-up's; middle: 3 or 5 instances, all neighbours in x
    order >= 10% of the width apart;
  * ordinal (>= 3 instances): leftmost/rightmost as above; second from left/right: the
    second instance is >= 10% of the width from both its neighbours in x order;
  * relative to an anchor Y of another category that has exactly one instance in the image:
    near: the nearest X (box-center distance) is >= 10% of the image diagonal nearer than the
    runner-up ("closest to" / "nearest to"); "next to" / "beside" additionally need the X box
    within 5% of the diagonal of Y's box;
    left of / right of / above / below: exactly one X has its center beyond Y's box edge on
    that side, every other X has its center on the other side of Y's center, and the referent
    is >= 10% of the image size from the other X's along that axis.
The relation type of each sentence comes from the lexicon and must equal the template's.

Per split: 1,000 expressions per relation type, split evenly over the template families and
directions (shortfalls refilled within the relation type), at most 2 expressions per image
and one per (image, family); one phrasing per case. Seed 0, so the build is deterministic.

Artifacts:
  data/geosynth/expressions.csv       the set (ids, sentence, template, relation, category, n)
  data/geosynth/{dev,test}_ids.txt    image ids per split (leakage check)
  data/geosynth_summary.md            counts and examples
  $DATA_ROOT/geosynth/expressions.parquet   same rows + COCO segmentation (benchmark loader)
  results/geosynth/report.{md,csv}    per relation type / template family results

    scripts/art2 uv run python -m spatial_sam3.data.geosynth build    # + leakage check
    scripts/eval_official.sh geosynth-test,geosynth-dev sam3,rules-rel,sam3sp,lvft-ordrel
    scripts/art2 uv run python -m spatial_sam3.data.geosynth report
"""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from spatial_sam3.lexicon import RELATION_TYPES, default_lexicon
from spatial_sam3.paths import COCO_TRAIN2014, DATA_ROOT, DERIVED_DIR, RESULTS_DIR

INSTANCES_PATH = DATA_ROOT / "coco/annotations/instances_train2014.json"
GEOSYNTH_DIR = DERIVED_DIR / "geosynth"
CSV_PATH = GEOSYNTH_DIR / "expressions.csv"
PARQUET_PATH = DATA_ROOT / "geosynth/expressions.parquet"
SUMMARY_PATH = DERIVED_DIR / "geosynth_summary.md"
REPORT_DIR = RESULTS_DIR / "geosynth"
SPLITS = ("dev", "test")
SEED = 0
MIN_AREA = 0.01  # fraction of the image, for referents and anchors
MAX_INSTANCES = 8
MARGIN = 0.10  # fraction of image width / height / diagonal
ADJACENT = 0.05  # "next to" / "beside" need a box gap <= this fraction of the diagonal
PER_RELATION = 1000  # per split
MAX_PER_IMAGE = 2

# family -> (relation type, {direction: phrasings}); {x} = target category, {y} = anchor.
TEMPLATES: dict[str, tuple[str, dict[str, list[str]]]] = {
    "abs-lr": ("absolute", {
        "left": ["the {x} on the left", "{x} on the left", "the left {x}", "left {x}"],
        "right": ["the {x} on the right", "{x} on the right", "the right {x}", "right {x}"],
    }),
    "abs-tb": ("absolute", {
        "top": ["the top {x}", "the {x} at the top", "the upper {x}", "top {x}"],
        "bottom": ["the bottom {x}", "the {x} at the bottom", "the lower {x}", "bottom {x}"],
    }),
    "abs-mid": ("absolute", {
        "middle": ["the {x} in the middle", "the middle {x}", "middle {x}", "the center {x}"],
    }),
    "ord-extreme": ("ordinal", {
        "left": ["the leftmost {x}", "leftmost {x}", "the {x} on the far left", "the first {x} from the left"],
        "right": ["the rightmost {x}", "rightmost {x}", "the {x} on the far right", "the first {x} from the right"],
    }),
    "ord-second": ("ordinal", {
        "left": ["the second {x} from the left", "second {x} from left", "the 2nd {x} from the left", "the {x} second from the left"],
        "right": ["the second {x} from the right", "second {x} from right", "the 2nd {x} from the right", "the {x} second from the right"],
    }),
    "rel-near": ("relative", {
        "near": ["the {x} next to the {y}", "the {x} closest to the {y}", "the {x} nearest to the {y}", "{x} beside the {y}"],
    }),
    "rel-lr": ("relative", {
        "left": ["the {x} left of the {y}", "the {x} to the left of the {y}", "{x} left of {y}"],
        "right": ["the {x} right of the {y}", "the {x} to the right of the {y}", "{x} right of {y}"],
    }),
    "rel-tb": ("relative", {
        "above": ["the {x} above the {y}", "{x} above the {y}", "the {x} above {y}"],
        "below": ["the {x} below the {y}", "the {x} under the {y}", "{x} below the {y}"],
    }),
}
NEAR_ADJACENT_ONLY = (0, 3)  # rel-near phrasings that also require adjacency


@dataclass(frozen=True)
class Case:
    image_id: int
    family: str
    direction: str
    ann_id: int
    n: int  # instances of the target category
    anchor_ann_id: int | None = None
    adjacent: bool = True  # rel-near: referent box within ADJACENT of the anchor box


def image_split(image_id: int) -> str:
    """50/50 image-disjoint dev/test assignment by a hash of the image id."""
    return SPLITS[int(hashlib.sha1(f"geosynth:{image_id}".encode()).hexdigest(), 16) % 2]


def _centers(anns) -> tuple[np.ndarray, np.ndarray]:
    b = np.array([a["bbox"] for a in anns], dtype=float)
    return b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2


def _extremes(anns, coord: np.ndarray, size: float) -> dict[str, int]:
    """{'low': idx, 'high': idx} for extremes clearly separated from the runner-up."""
    order = np.argsort(coord)
    s = coord[order]
    out = {}
    if s[1] - s[0] >= MARGIN * size:
        out["low"] = int(order[0])
    if s[-1] - s[-2] >= MARGIN * size:
        out["high"] = int(order[-1])
    return out


def _box_gap(a, b) -> float:
    ax, ay, aw, ah = a["bbox"]
    bx, by, bw, bh = b["bbox"]
    dx = max(bx - (ax + aw), ax - (bx + bw), 0.0)
    dy = max(by - (ay + ah), ay - (by + bh), 0.0)
    return math.hypot(dx, dy)


def image_cases(image: dict, anns: list[dict]) -> list[Case]:
    """All unambiguous template cases for one image (see module docstring)."""
    w, h = image["width"], image["height"]
    diag = math.hypot(w, h)
    by_cat: dict[int, list[dict]] = defaultdict(list)
    for a in anns:
        by_cat[a["category_id"]].append(a)
    # Every non-crowd instance competes (any size); categories with a crowd region are skipped.
    usable = {
        c: sorted(group, key=lambda a: a["id"]) for c, group in by_cat.items() if not any(a["iscrowd"] for a in group)
    }
    big = lambda a: a["area"] >= MIN_AREA * w * h  # noqa: E731  referents and anchors
    anchors = {c: g[0] for c, g in usable.items() if len(g) == 1 and big(g[0])}
    iid = image["id"]
    cases = []

    def add(family, direction, ann, n, anchor=None, adjacent=True):
        if big(ann):
            cases.append(Case(iid, family, direction, ann["id"], n, anchor["id"] if anchor else None, adjacent))

    for cat, group in usable.items():
        n = len(group)
        if n < 2 or n > MAX_INSTANCES:
            continue
        cx, cy = _centers(group)
        ex, ey = _extremes(group, cx, w), _extremes(group, cy, h)
        for key, d in (("low", "left"), ("high", "right")):
            if key in ex:
                add("abs-lr", d, group[ex[key]], n)
                if n >= 3:
                    add("ord-extreme", d, group[ex[key]], n)
        for key, d in (("low", "top"), ("high", "bottom")):
            if key in ey:
                add("abs-tb", d, group[ey[key]], n)
        order = np.argsort(cx)
        gaps = np.diff(cx[order])
        if n in (3, 5) and (gaps >= MARGIN * w).all():
            add("abs-mid", "middle", group[order[n // 2]], n)
        if n >= 3:
            if gaps[0] >= MARGIN * w and gaps[1] >= MARGIN * w:
                add("ord-second", "left", group[order[1]], n)
            if gaps[-1] >= MARGIN * w and gaps[-2] >= MARGIN * w:
                add("ord-second", "right", group[order[-2]], n)
        for acat, anchor in anchors.items():
            if acat == cat:
                continue
            ax0, ay0, aw, ah = anchor["bbox"]
            acx, acy = ax0 + aw / 2, ay0 + ah / 2
            dist = np.hypot(cx - acx, cy - acy)
            o = np.argsort(dist)
            if dist[o[1]] - dist[o[0]] >= MARGIN * diag:
                add("rel-near", "near", group[o[0]], n, anchor, _box_gap(group[o[0]], anchor) <= ADJACENT * diag)
            for family, d, coord, beyond, other_side, size in (
                ("rel-lr", "left", cx, cx < ax0, cx > acx, w),
                ("rel-lr", "right", -cx, cx > ax0 + aw, cx < acx, w),
                ("rel-tb", "above", cy, cy < ay0, cy > acy, h),
                ("rel-tb", "below", -cy, cy > ay0 + ah, cy < acy, h),
            ):
                hits = np.flatnonzero(beyond)
                if len(hits) != 1:
                    continue
                t = int(hits[0])
                others = np.arange(n) != t
                if other_side[others].all() and (coord[others] - coord[t] >= MARGIN * size).all():
                    add(family, d, group[t], n, anchor)
    return cases


def unused_pool(coco_image_ids) -> list[int]:
    """COCO train2014 ids used by no RefCOCO/+/g or Ref-L4 split, with id % 10 != 0."""
    from spatial_sam3.data import refl4, splits

    used = splits.read_split("eval") | splits.read_split("dev") | splits.read_split("synth_pool")
    used |= refl4.coco_image_ids(refl4.load_expressions())
    return sorted(i for i in coco_image_ids if i not in used and i % 10 != 0)


def _sample(cases: list[Case], rng: np.random.Generator) -> list[Case]:
    """Balanced selection for one split: PER_RELATION per relation type, even over families and
    directions, refilling shortfalls within the relation type; <= MAX_PER_IMAGE per image."""
    groups: dict[tuple[str, str], list[Case]] = defaultdict(list)
    for c in cases:
        groups[(c.family, c.direction)].append(c)
    for key in groups:
        perm = rng.permutation(len(groups[key]))
        groups[key] = [groups[key][i] for i in perm]
    per_image: Counter = Counter()
    used_family: set[tuple[int, str]] = set()
    chosen: list[Case] = []
    for rel in RELATION_TYPES:
        families = [f for f, (r, _) in TEMPLATES.items() if r == rel]
        keys = [(f, d) for f in families for d in TEMPLATES[f][1]]
        # Even quota over families, then over directions within a family.
        quota = {}
        for f in families:
            dirs = list(TEMPLATES[f][1])
            for d in dirs:
                quota[(f, d)] = PER_RELATION / len(families) / len(dirs)
        taken = Counter()
        cursor = Counter()

        def take(key) -> bool:
            pool = groups.get(key, [])
            while cursor[key] < len(pool):
                c = pool[cursor[key]]
                cursor[key] += 1
                if per_image[c.image_id] < MAX_PER_IMAGE and (c.image_id, c.family) not in used_family:
                    per_image[c.image_id] += 1
                    used_family.add((c.image_id, c.family))
                    chosen.append(c)
                    taken[key] += 1
                    return True
            return False

        total = 0
        progress = True
        while total < PER_RELATION and progress:  # round-robin under quota
            progress = False
            for key in keys:
                if total < PER_RELATION and taken[key] < quota[key] and take(key):
                    total += 1
                    progress = True
        progress = True
        while total < PER_RELATION and progress:  # refill from groups with spare cases
            progress = False
            for key in sorted(keys, key=lambda k: taken[k]):
                if total < PER_RELATION and take(key):
                    total += 1
                    progress = True
                    break
        if total < PER_RELATION:
            raise RuntimeError(f"only {total} {rel} cases available")
    return chosen


def build() -> pd.DataFrame:
    from spatial_sam3.data import splits
    from spatial_sam3.data.refcoco import load_expressions

    coco = json.loads(INSTANCES_PATH.read_text())
    images = {im["id"]: im for im in coco["images"]}
    cat_names = {c["id"]: c["name"] for c in coco["categories"]}
    anns_by_image: dict[int, list[dict]] = defaultdict(list)
    for a in coco["annotations"]:
        anns_by_image[a["image_id"]].append(a)
    anns_by_id = {a["id"]: a for a in coco["annotations"]}
    pool = unused_pool(images)
    print(f"template-set pool: {len(pool)} unused COCO train2014 images (id % 10 != 0)", flush=True)

    by_split: dict[str, list[Case]] = {s: [] for s in SPLITS}
    for iid in pool:
        by_split[image_split(iid)].extend(image_cases(images[iid], anns_by_image[iid]))
    lexicon = default_lexicon()
    rng = np.random.default_rng(SEED)
    rows = []
    for split in SPLITS:
        print(f"{split}: {len(by_split[split])} candidate cases, "
              f"{dict(Counter(c.family for c in by_split[split]))}", flush=True)
        for c in _sample(by_split[split], rng):
            rel, phrasings = TEMPLATES[c.family]
            allowed = [i for i in range(len(phrasings[c.direction])) if c.adjacent or i not in NEAR_ADJACENT_ONLY]
            k = allowed[int(rng.integers(len(allowed)))]
            ann = anns_by_id[c.ann_id]
            anchor = anns_by_id[c.anchor_ann_id] if c.anchor_ann_id is not None else None
            x = cat_names[ann["category_id"]]
            y = cat_names[anchor["category_id"]] if anchor else None
            sentence = phrasings[c.direction][k].format(x=x, y=y)
            if lexicon.classify(sentence) != rel:
                raise AssertionError(f"{sentence!r}: lexicon says {lexicon.classify(sentence)}, template {rel}")
            im = images[c.image_id]
            rows.append({
                "split": split,
                "image_id": c.image_id,
                "file_name": im["file_name"],
                "height": im["height"],
                "width": im["width"],
                "ann_id": c.ann_id,
                "category_id": ann["category_id"],
                "category": x,
                "n_instances": c.n,
                "anchor_ann_id": c.anchor_ann_id,
                "anchor_category": y,
                "family": c.family,
                "direction": c.direction,
                "template_id": f"{c.family}:{c.direction}:{k}",
                "sentence": sentence,
                "relation": rel,
            })
    df = pd.DataFrame(rows).sort_values(["split", "image_id", "ann_id", "template_id"], kind="stable")
    df.insert(0, "sent_id", np.arange(len(df)))
    df["anchor_ann_id"] = df["anchor_ann_id"].astype("Int64")
    missing = [f for f in df["file_name"].unique() if not (COCO_TRAIN2014 / f).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images missing, e.g. {missing[:3]}")

    GEOSYNTH_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(CSV_PATH, index=False)
    for split in SPLITS:
        ids = sorted(set(df.loc[df["split"] == split, "image_id"]))
        (GEOSYNTH_DIR / f"{split}_ids.txt").write_text("".join(f"{i}\n" for i in ids))
    full = df.copy()
    full["dataset"] = "geosynth"
    full["bbox_xywh"] = [[float(v) for v in anns_by_id[a]["bbox"]] for a in full["ann_id"]]
    full["segmentation"] = [json.dumps(anns_by_id[a]["segmentation"]) for a in full["ann_id"]]
    PARQUET_PATH.parent.mkdir(parents=True, exist_ok=True)
    full.to_parquet(PARQUET_PATH)

    splits.check_leakage(load_expressions(), _refl4())
    print("leakage check passed (custom and template sets included)", flush=True)
    SUMMARY_PATH.write_text(summarize(df, len(pool), {s: len(by_split[s]) for s in SPLITS}))
    return df


def _refl4() -> pd.DataFrame:
    from spatial_sam3.data import refl4

    return refl4.load_expressions()


def load_expressions() -> pd.DataFrame:
    """Benchmark rows (both splits) with COCO segmentation; checked against the committed CSV."""
    if not PARQUET_PATH.exists():
        raise FileNotFoundError(f"{PARQUET_PATH} missing: run `python -m spatial_sam3.data.geosynth build`")
    df = pd.read_parquet(PARQUET_PATH)
    ref = pd.read_csv(CSV_PATH)
    cols = ["sent_id", "split", "image_id", "ann_id", "sentence", "relation"]
    if not df[cols].reset_index(drop=True).equals(ref[cols].reset_index(drop=True)):
        raise ValueError(f"{PARQUET_PATH} does not match {CSV_PATH}: rebuild")
    return df


def image_ids(split: str) -> set[int]:
    path = GEOSYNTH_DIR / f"{split}_ids.txt"
    return {int(x) for x in path.read_text().split()} if path.exists() else set()


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---:" if pd.api.types.is_numeric_dtype(df[c]) else "---" for c in cols) + "|"]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines) + "\n"


def _crosstab(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    t = df.groupby(by + ["split"]).size().unstack("split", fill_value=0).reset_index()
    t["total"] = t[list(SPLITS)].sum(axis=1)
    return t


def summarize(df: pd.DataFrame, pool_size: int, candidates: dict[str, int]) -> str:
    parts = [
        "# Templated geometric set (geosynth)",
        "",
        "Built by `python -m spatial_sam3.data.geosynth build` (seed 0, deterministic); generation rules in "
        "the module docstring of `src/spatial_sam3/data/geosynth.py`. Source: COCO train2014 images used by no "
        f"RefCOCO/+/g, Ref-L4 or custom-set split (id % 10 != 0): {pool_size} images; unambiguous candidate cases "
        f"dev {candidates['dev']} / test {candidates['test']}. GT = the referent's COCO instance mask. "
        "Image-disjoint dev/test split by sha1 of the image id; leakage check (`splits.check_leakage`) passed. "
        "Relation type = lexicon v1 classification of the sentence (always equal to the template's). "
        "No method is trained or tuned on this set. `n_instances` counts every non-crowd instance of the "
        "target category (including ones below 1% of the image, which compete in the ambiguity checks but "
        "are never referents). Families with few unambiguous cases (rel-tb, abs-mid) are refilled from the "
        "other families of the same relation type, so relation types are balanced exactly and families "
        "approximately.",
        "",
        "Files: `data/geosynth/expressions.csv` (one row per expression; join on `sent_id` within the "
        "benchmark `geosynth-dev` / `geosynth-test`), `data/geosynth/{dev,test}_ids.txt`.",
        "",
        "## Counts",
        "",
        f"Images: dev {df.loc[df.split == 'dev', 'image_id'].nunique()}, test {df.loc[df.split == 'test', 'image_id'].nunique()}; "
        f"categories: {df['category'].nunique()}.",
        "",
        "### Per relation type",
        "",
        _md_table(_crosstab(df, ["relation"])),
        "### Per template family and direction",
        "",
        _md_table(_crosstab(df, ["relation", "family", "direction"])),
        "### Per template",
        "",
        _md_table(_crosstab(df, ["template_id"]).assign(
            template=lambda t: [TEMPLATES[i.split(":")[0]][1][i.split(":")[1]][int(i.split(":")[2])] for i in t["template_id"]]
        )),
        "### Instances of the target category",
        "",
        _md_table(_crosstab(df, ["n_instances"])),
        "### Most frequent target categories",
        "",
        _md_table(_crosstab(df, ["category"]).sort_values("total", ascending=False).head(15)),
        "## Examples (first two per family in the test split)",
        "",
    ]
    ex = df[df["split"] == "test"].groupby("family", sort=False).head(2)
    parts.append(_md_table(ex[["sent_id", "image_id", "ann_id", "family", "template_id", "sentence", "n_instances"]]))
    return "\n".join(parts)


# --- results per relation type and template family -------------------------------------------

REPORT_METHODS = ("sam3", "rules-rel", "sam3sp", "lvft-ordrel")


def _bootstrap_delta(df: pd.DataFrame, a: str, b: str, rng, n_boot: int = 2000) -> tuple[float, float, float]:
    """Mean IoU difference a - b with an image-cluster bootstrap 95% interval."""
    per_image = df.groupby("image_id").agg(d=(f"iou_{a}", "sum"), d2=(f"iou_{b}", "sum"), k=("sent_id", "size"))
    diff, k = (per_image["d"] - per_image["d2"]).to_numpy(), per_image["k"].to_numpy()
    idx = rng.integers(len(diff), size=(n_boot, len(diff)))
    boots = diff[idx].sum(axis=1) / k[idx].sum(axis=1)
    return float(diff.sum() / k.sum()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def report() -> str:
    """Per relation type and template family metrics from results/official/geosynth-*/<method>.json."""
    from spatial_sam3.evaluation.official import MATCH_IOU, OUT_DIR

    ref = pd.read_csv(CSV_PATH)
    rng = np.random.default_rng(SEED)
    parts = ["# Template expressions (geosynth) — results per relation type and template family", "",
             "Official harness records (`results/official/geosynth-{dev,test}/<method>.json`) joined with "
             "`data/geosynth/expressions.csv` on (benchmark, sent_id). Prediction = union of selected masks. "
             "Δ = paired gIoU difference vs sam3 with an image-cluster bootstrap 95% interval (2,000 resamples, seed 0). "
             "Generated by `python -m spatial_sam3.data.geosynth report`.", ""]
    long = []
    for split in ("test", "dev"):
        bench = f"geosynth-{split}"
        exprs = ref[ref["split"] == split]
        merged = exprs[["sent_id", "image_id", "relation", "family"]].copy()
        buckets = ["2", "3-4", f"5-{MAX_INSTANCES}"]
        merged["instances"] = pd.cut(exprs["n_instances"], [1, 2, 4, MAX_INSTANCES], labels=buckets).astype(str)
        present = []
        for m in REPORT_METHODS:
            p = OUT_DIR / bench / f"{m}.json"
            if not p.exists():
                continue
            rec = pd.DataFrame(json.loads(p.read_text())["records"])
            rec = rec[["sent_id", "relation", "iou", "inter", "union"]].rename(
                columns={c: f"{c}_{m}" for c in ("relation", "iou", "inter", "union")})
            merged = merged.merge(rec, on="sent_id", how="left", validate="one_to_one")
            if merged[f"iou_{m}"].isna().any() or not (merged[f"relation_{m}"] == merged["relation"]).all():
                raise ValueError(f"{bench}/{m}: records do not cover / match the set")
            present.append(m)
        if not present:
            continue
        parts += [f"## {bench} (n = {len(merged)})", ""]
        if split == "test" and "sam3" in present:
            base = merged["iou_sam3"].mean()
            parts += [
                "gIoU above SAM3 on the test split: "
                + "; ".join(f"{m} {merged[f'iou_{m}'].mean():.3f} vs sam3 {base:.3f} → "
                            f"{'holds' if merged[f'iou_{m}'].mean() > base else 'fails'}" for m in present if m != "sam3"),
                "",
            ]
        levels = (("relation", ["spatial", *reversed(RELATION_TYPES)]), ("family", list(TEMPLATES)), ("instances", buckets))
        for level, groups in levels:
            rows = []
            for g in groups:
                sub = merged if g == "spatial" else merged[merged[level] == g]
                for m in present:
                    row = {level: g, "method": m, "n": len(sub),
                           "gIoU": sub[f"iou_{m}"].mean(),
                           "cIoU": sub[f"inter_{m}"].sum() / max(sub[f"union_{m}"].sum(), 1),
                           "Acc@0.5": (sub[f"iou_{m}"] >= MATCH_IOU).mean()}
                    if m != "sam3" and "sam3" in present:
                        d, lo, hi = _bootstrap_delta(sub, m, "sam3", rng)
                        row["Δ gIoU vs sam3 [95% CI]"] = f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                    else:
                        row["Δ gIoU vs sam3 [95% CI]"] = ""
                    rows.append(row)
                    long.append({"benchmark": bench, "level": level, "group": g, **{k: v for k, v in row.items() if k != level}})
            parts += [f"### per {level}", "", _md_table(pd.DataFrame(rows))]
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    md = "\n".join(parts)
    (REPORT_DIR / "report.md").write_text(md)
    pd.DataFrame(long).to_csv(REPORT_DIR / "report.csv", index=False, float_format="%.4f")
    return md


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("build", "report"))
    args = ap.parse_args()
    if args.command == "build":
        df = build()
        print(SUMMARY_PATH.read_text())
        print(f"{len(df)} expressions")
    else:
        print(report())


if __name__ == "__main__":
    main()
