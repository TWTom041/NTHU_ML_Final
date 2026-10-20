"""Counterfactual prompt sensitivity on dev (B-G2 "prompt sensitivity"; checks whether the
counterfactual training term did what it trains for).

Dev expressions with a left/right/top/bottom-type word (`training.swap_direction`) whose
referent's category has >= 2 non-crowd instances. Each is run as written and with the
direction word(s) swapped. Per model:
    original top-1 = referent         top-1 box IoU >= 0.5 with the referent's box
    swapped top-1 = referent          the swapped prompt still returns the referent (lower is better)
    swapped top-1 = other instance    the swapped prompt moves to another instance of the category
    flip | original correct           among expressions whose original top-1 is the referent,
                                      the swapped prompt's top-1 is not the referent

    python -m spatial_sam3.experiments.sam3sp_cf_probe plain sam3sp:control sam3sp:control_cf ...
"""

import json
import sys

import pandas as pd
import torch
from PIL import Image
from pycocotools.coco import COCO

from spatial_sam3.data import refcoco
from spatial_sam3.experiments import baseline_dev
from spatial_sam3.experiments.sam3sp_mask_probe import load_model
from spatial_sam3.masks import box_iou_xyxy
from spatial_sam3.paths import DATA_ROOT, RESULTS_DIR
from spatial_sam3.training import MATCH_IOU, category_instances, referent_boxes, swap_direction

OUT_JSON = RESULTS_DIR / "sam3sp_cf_probe.json"
BATCH = 8


def eligible(coco: COCO) -> pd.DataFrame:
    dev = baseline_dev.dev_expressions()
    dev = dev.assign(swapped=dev["sentence"].map(swap_direction)).dropna(subset=["swapped"])
    many = [len(category_instances(coco, r.image_id, r.category_id)) >= 2 for r in dev.itertuples()]
    return dev[many]


def main() -> None:
    names = sys.argv[1:] or ["plain"]
    coco = COCO(str(DATA_ROOT / "coco/annotations/instances_train2014.json"))
    expressions = eligible(coco)
    print(f"{len(expressions)} eligible dev expressions", flush=True)
    results = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    for name in names:
        runner = load_model(name)
        rows_out = []
        with torch.inference_mode():
            for _, rows in expressions.groupby("image_id"):
                first = rows.iloc[0]
                features = runner.encode_image(Image.open(refcoco.image_path(first.file_name)).convert("RGB"))
                for start in range(0, len(rows), BATCH):
                    chunk = rows.iloc[start : start + BATCH]
                    g = runner.ground(features, list(chunk["sentence"]) + list(chunk["swapped"]))
                    ref = referent_boxes(chunk, runner.device).float()
                    top = g.scores.argmax(1)
                    top_boxes = g.boxes_xyxy[torch.arange(len(top)), top]
                    for p, r in enumerate(chunk.itertuples(index=False)):
                        others = [a for a in category_instances(coco, r.image_id, r.category_id) if a["id"] != r.ann_id]
                        other_boxes = torch.tensor(
                            [[x / r.width, y / r.height, (x + w) / r.width, (y + h) / r.height] for x, y, w, h in (a["bbox"] for a in others)],
                            device=runner.device,
                        )
                        orig_ref = float(box_iou_xyxy(ref[p : p + 1], top_boxes[p : p + 1])) >= MATCH_IOU
                        q = len(chunk) + p
                        swap_ref = float(box_iou_xyxy(ref[p : p + 1], top_boxes[q : q + 1])) >= MATCH_IOU
                        swap_other = bool((box_iou_xyxy(other_boxes, top_boxes[q : q + 1]) >= MATCH_IOU).any()) and not swap_ref
                        rows_out.append({"relation": r.relation, "original top-1 = referent": orig_ref,
                                         "swapped top-1 = referent": swap_ref, "swapped top-1 = other instance": swap_other})
        df = pd.DataFrame(rows_out)
        res = {k: float(df[k].mean()) for k in ("original top-1 = referent", "swapped top-1 = referent", "swapped top-1 = other instance")}
        correct = df[df["original top-1 = referent"]]
        res["flip | original correct"] = float(1 - correct["swapped top-1 = referent"].mean())
        res["n"] = len(df)
        results[name] = res
        print(name, {k: round(v, 3) for k, v in res.items()}, flush=True)
        del runner
        torch.cuda.empty_cache()
        OUT_JSON.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
