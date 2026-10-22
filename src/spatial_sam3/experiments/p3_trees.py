"""SPEC P3, literal case: two real photos with exactly two trees, `the tree on the left/right`,
through the CLI (`scripts/p3_trees.sh` runs `spatial-sam3 segment` for `final`, the CLI default, and
plain `sam3`). This module summarizes the saved masks: share of the mask inside each tree's
hand-drawn box (image pixels, xyxy) and a contact sheet of the CLI overlays.

Images (results/official/p3_demo/trees/, 960 px Wikimedia Commons thumbnails, CC BY-SA 2.0): `SOURCES`,
also written to trees.json.

    CPUS=4 MEM=24G TIME=30 scripts/gpu_slot scripts/p3_trees.sh
"""

import json

import numpy as np
from PIL import Image, ImageDraw

from spatial_sam3.cli import overlay
from spatial_sam3.paths import RESULTS_DIR

DIR = RESULTS_DIR / "official/p3_demo/trees"
IMAGES = ("two_trees_a", "two_trees_b")
METHODS = ("final", "sam3")
SIDES = ("left", "right")
SOURCES = {
    "two_trees_a": {"title": "Field with two trees (geograph.org.uk 7163349)", "author": "John H Darch", "license": "CC BY-SA 2.0",
                    "url": "https://commons.wikimedia.org/wiki/File:Field_with_two_trees_-_geograph.org.uk_-_7163349.jpg"},
    "two_trees_b": {"title": "Two trees in field (geograph.org.uk 5992204)", "author": "Trevor Littlewood", "license": "CC BY-SA 2.0",
                    "url": "https://commons.wikimedia.org/wiki/File:Two_trees_in_field_-_geograph.org.uk_-_5992204.jpg"},
}
TREE_BOXES = {  # hand-drawn tree boxes (crown + trunk), xyxy pixels
    "two_trees_a": {"left": (160, 218, 312, 352), "right": (678, 196, 857, 352)},
    "two_trees_b": {"left": (115, 110, 450, 342), "right": (528, 58, 868, 410)},
}
ONLY_SHARE = 0.9  # "only the named tree": >= 90% of the mask inside its box, and < 5% inside the other
OTHER_SHARE = 0.05
TILE = 480


def stats(mask: np.ndarray, boxes: dict) -> dict:
    area = int(mask.sum())
    inside = {}
    for side, (x0, y0, x1, y1) in boxes.items():
        inside[side] = float(mask[y0:y1, x0:x1].sum() / area) if area else 0.0
    return {"area_px": area, **{f"share in {s} tree box": v for s, v in inside.items()}}


def main() -> None:
    log = (DIR / "cli_log.txt").read_text()
    results, tiles = [], []
    for img in IMAGES:
        image = Image.open(DIR / f"{img}.jpg").convert("RGB")
        for side in SIDES:
            for method in METHODS:
                mask = np.asarray(Image.open(DIR / f"{img}_{side}_{method}_mask.png")) > 0
                s = stats(mask, TREE_BOXES[img])
                other = "right" if side == "left" else "left"
                only = s[f"share in {side} tree box"] >= ONLY_SHARE and s[f"share in {other} tree box"] < OTHER_SHARE and s["area_px"] > 0
                line = next((l for l in log.splitlines() if f"{img}_{side}_{method}_mask.png" in l), "")
                results.append({"image": img, "prompt": f"the tree on the {side}", "method": method, **s,
                                f"only the {side} tree (box check)": bool(only), "cli": line.strip()})
                ov = overlay(image, mask)
                ov.thumbnail((TILE, TILE))
                draw = ImageDraw.Draw(ov)
                draw.rectangle((0, 0, ov.width, 18), fill="white")
                draw.text((4, 3), f'{method}: "the tree on the {side}"  ({s["area_px"]} px)', fill="black")
                ov.save(DIR / f"{img}_{side}_{method}_overlay.jpg", quality=85)
                tiles.append(ov)
    cols = len(SIDES) * len(METHODS)
    rows = [tiles[i : i + cols] for i in range(0, len(tiles), cols)]
    heights = [max(t.height for t in row) + 4 for row in rows]
    sheet = Image.new("RGB", (cols * (TILE + 4), sum(heights)), "white")
    for k, row in enumerate(rows):
        for j, t in enumerate(row):
            sheet.paste(t, (j * (TILE + 4), sum(heights[:k])))
    sheet.save(DIR / "sheet.jpg", quality=85)
    (DIR / "trees.json").write_text(json.dumps({"sources": SOURCES, "tree_boxes": TREE_BOXES, "only_share": ONLY_SHARE,
                                                "other_share": OTHER_SHARE, "results": results}, indent=1))
    for r in results:
        print(json.dumps({k: v for k, v in r.items() if k != "cli"}))


if __name__ == "__main__":
    main()
