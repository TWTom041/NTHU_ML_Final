"""Demo check: "the <X> on the left" on images with exactly two instances of X.

COCO has no `tree` category (and `potted plant` is not a tree), so the motivating example
is reproduced with any category: dev images (image-disjoint from evaluation) with exactly
two non-crowd instances of one category, each >= 2% of the image, whose boxes do not
overlap horizontally. CASES images are sampled with seed 0 (one case per image).

Prompts `the <name> on the left` / `the <name> on the right`. A method passes a case when
it returns only the named instance: union-mask IoU >= 0.5 with it and < 10% of the other
instance covered. Overlays of the first sampled case (the demo, chosen before running) are
written for every method, plus the GT; `gallery_left.png` shows the first GALLERY_CASES cases
(`on the left`) for the GT and every method with the pass/fail verdict.

    CPUS=4 MEM=32G TIME=30 scripts/gpu_slot uv run python -W ignore -m spatial_sam3.evaluation.demo_two_instances
"""

import json
import random

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from pycocotools.coco import COCO

from spatial_sam3 import methods
from spatial_sam3.cli import overlay
from spatial_sam3.data import refcoco, splits
from spatial_sam3.evaluation.summary import render_table
from spatial_sam3.paths import DATA_ROOT, RESULTS_DIR

SEED = 0
CASES = 30
MIN_AREA = 0.02
PASS_IOU = 0.5
MAX_OTHER_COVER = 0.1
OUT_DIR = RESULTS_DIR / "official/demo"
DEMO_MAX_SIDE = 320
GALLERY_CASES = 8
GALLERY_TILE = 220
METHODS = ("sam3", "rules", "rules-rel", "sam3sp", "lvft-ordrel", "final")


def find_cases(coco: COCO) -> list[dict]:
    dev = sorted(splits.read_split("dev"))
    cases = []
    for image_id in dev:
        info = coco.imgs[image_id]
        area = info["width"] * info["height"]
        by_cat: dict[int, list] = {}
        for a in coco.imgToAnns[image_id]:
            by_cat.setdefault(a["category_id"], []).append(a)
        for cat, anns in sorted(by_cat.items()):
            if len(anns) != 2 or any(a["iscrowd"] for a in anns) or any(a["area"] < MIN_AREA * area for a in anns):
                continue
            left, right = sorted(anns, key=lambda a: a["bbox"][0] + a["bbox"][2] / 2)
            if left["bbox"][0] + left["bbox"][2] >= right["bbox"][0]:
                continue
            cases.append({"image_id": image_id, "file_name": info["file_name"], "category": coco.cats[cat]["name"],
                          "left": left, "right": right})
            break
    random.Random(SEED).shuffle(cases)
    return cases[:CASES]


def _masks(coco: COCO, case: dict) -> dict[str, np.ndarray]:
    return {side: coco.annToMask(case[side]).astype(bool) for side in ("left", "right")}


def _judge(pred: np.ndarray, target: np.ndarray, other: np.ndarray) -> dict:
    union = (pred | target).sum()
    iou = float((pred & target).sum() / union) if union else 0.0
    cover = float((pred & other).sum() / max(other.sum(), 1))
    return {"iou": iou, "other_cover": cover, "pass": iou >= PASS_IOU and cover < MAX_OTHER_COVER}


def _small(img: Image.Image, side: int = DEMO_MAX_SIDE) -> Image.Image:
    img = img.copy()
    img.thumbnail((side, side))
    return img


def _tile(img: Image.Image, label: str) -> Image.Image:
    tile = Image.new("RGB", (GALLERY_TILE, GALLERY_TILE), "white")
    small = _small(img, GALLERY_TILE)
    tile.paste(small, ((GALLERY_TILE - small.width) // 2, 14))
    ImageDraw.Draw(tile).text((4, 1), label, fill="black")
    return tile


def write_gallery(tiles: list[list[Image.Image]]) -> None:
    """Rows = first GALLERY_CASES cases (`on the left` prompt); columns = GT, then METHODS."""
    grid = Image.new("RGB", (GALLERY_TILE * len(tiles[0]), GALLERY_TILE * len(tiles)), "white")
    for r, row in enumerate(tiles):
        for c, tile in enumerate(row):
            grid.paste(tile, (c * GALLERY_TILE, r * GALLERY_TILE))
    grid.save(OUT_DIR / "gallery_left.png", optimize=True)


def main() -> None:
    coco = COCO(str(DATA_ROOT / "coco/annotations/instances_train2014.json"))
    cases = find_cases(coco)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    built = {m: methods.build(m) for m in METHODS}
    records = []
    gallery = []
    for k, case in enumerate(cases):
        image = Image.open(refcoco.image_path(case["file_name"])).convert("RGB")
        gt = _masks(coco, case)
        if k < GALLERY_CASES:
            gallery.append([_tile(overlay(image, gt["left"]), f"GT: the {case['category']} on the left")])
        for side, other in (("left", "right"), ("right", "left")):
            prompt = f"the {case['category']} on the {side}"
            for name, method in built.items():
                pred = method.predict(image, prompt)
                mask = pred.union().cpu().numpy()
                judged = _judge(mask, gt[side], gt[other])
                records.append({"case": k, "image_id": case["image_id"], "category": case["category"], "side": side,
                                "prompt": prompt, "method": name, "route": pred.route, **judged})
                if k == 0:
                    _small(overlay(image, mask)).save(OUT_DIR / f"demo_{name}_{side}.png")
                if k < GALLERY_CASES and side == "left":
                    verdict = "PASS" if judged["pass"] else "FAIL"
                    gallery[k].append(_tile(overlay(image, mask), f"{name}: {verdict} IoU {judged['iou']:.2f}"))
        if k == 0:
            _small(overlay(image, gt["left"])).save(OUT_DIR / "demo_gt_left.png")
            _small(overlay(image, gt["right"])).save(OUT_DIR / "demo_gt_right.png")
    write_gallery(gallery)
    df = pd.DataFrame(records)
    table = (
        df.groupby(["method", "side"])
        .agg(cases=("pass", "size"), pass_rate=("pass", "mean"), mean_iou=("iou", "mean"))
        .reset_index()
    )
    table["method"] = pd.Categorical(table["method"], METHODS)
    table = table.sort_values(["side", "method"]).reset_index(drop=True)
    demo = df[df["case"] == 0][["method", "prompt", "route", "iou", "other_cover", "pass"]]
    first = cases[0]
    (OUT_DIR / "two_instances.json").write_text(json.dumps({
        "config": {"seed": SEED, "cases": len(cases), "min_area": MIN_AREA, "pass_iou": PASS_IOU,
                   "max_other_cover": MAX_OTHER_COVER, "split": "dev"},
        "demo": {"image_id": first["image_id"], "file_name": first["file_name"], "category": first["category"]},
        "summary": table.astype({"method": str}).to_dict(orient="records"),
        "records": records,
    }, indent=1))
    (OUT_DIR / "two_instances.md").write_text(
        "# Demo check — two same-category instances, `the <X> on the left/right`\n\n"
        f"{len(cases)} dev images (seed {SEED}) with exactly two non-crowd instances of one COCO category "
        f"(each ≥ {MIN_AREA:.0%} of the image, boxes horizontally disjoint). Pass = union-mask IoU ≥ {PASS_IOU} "
        f"with the named instance and < {MAX_OTHER_COVER:.0%} of the other instance covered.\n\n"
        + render_table(table)
        + f"\n## Demo case (first sampled): COCO image {first['image_id']} (`{first['file_name']}`), "
        f"category `{first['category']}`\n\nOverlays: `demo_<method>_<side>.png`, GT `demo_gt_<side>.png`; "
        f"first {GALLERY_CASES} cases (`on the left`, GT + every method): `gallery_left.png`.\n\n"
        + render_table(demo.reset_index(drop=True))
    )
    print((OUT_DIR / "two_instances.md").read_text())


if __name__ == "__main__":
    main()
