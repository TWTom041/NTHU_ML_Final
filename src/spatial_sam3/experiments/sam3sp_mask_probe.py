"""Mask/box quality probe for fine-tuned SAM3 variants (dev): does fine-tuning degrade the
localization heads independently of which query is chosen?

Per expression (150 random dev images with spatial expressions, <= 8 each): mask IoU of the
top-1 query, oracle mask IoU (best of 200 queries), mask IoU of the query whose box best
matches the referent, mean mask IoU over positives (box IoU >= 0.5), and the top-1's mask IoU
when it is a positive. Models: plain SAM3, best component_ft text / fusion LoRA, and SAM3-Sp
checkpoints `<dir>/<cond>.pt` given as `dir:cond` (dir relative to $ML_ROOT/ckpt).

    python -m spatial_sam3.experiments.sam3sp_mask_probe plain component_ft_text sam3sp_v1:control sam3sp:control
"""

import json
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image

from spatial_sam3 import sam3sp
from spatial_sam3.data import refcoco
from spatial_sam3.evaluation.dev import dev_expressions, pairwise_iou
from spatial_sam3.lora import apply_lora
from spatial_sam3.masks import box_iou_xyxy, upsample_mask_logits
from spatial_sam3.paths import ML_ROOT, RESULTS_DIR
from spatial_sam3.sam3_runner import Sam3Runner
from spatial_sam3.training import MATCH_IOU, referent_boxes

NUM_IMAGES = 150
COMPONENT_FT = {"component_ft_text": ("text", 1, "0.0003"), "component_ft_fusion": ("fusion", 9, "0.001")}
OUT_JSON = RESULTS_DIR / "sam3sp_mask_probe.json"


def load_model(name: str) -> Sam3Runner:
    runner = Sam3Runner(amp_dtype=torch.float16)
    model = runner.model
    for p in model.parameters():
        p.requires_grad_(False)
    if name in COMPONENT_FT:
        component, rank, lr = COMPONENT_FT[name]
        module = model.backbone.language_backbone if component == "text" else model.transformer.encoder
        params = apply_lora(module, rank)
        with torch.no_grad():
            for p, saved in zip(params, torch.load(ML_ROOT / f"ckpt/b1d/{component}_multi_lr{lr}.pt")):
                p.copy_(saved)
    elif name != "plain":
        directory, cond = name.split(":")
        sam3sp.load(model, ML_ROOT / "ckpt" / directory / f"{cond}.pt")
    model.eval()
    return runner


def main() -> None:
    names = sys.argv[1:] or ["plain", "component_ft_text", "component_ft_fusion"]
    dev = dev_expressions()
    groups = [g.head(8) for _, g in dev[dev["relation"] != "non-spatial"].groupby("image_id")]
    groups = [groups[i] for i in np.random.default_rng(0).choice(len(groups), NUM_IMAGES, replace=False)]
    results = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    for name in names:
        runner = load_model(name)
        rows_out = []
        with torch.inference_mode():
            for rows in groups:
                first = rows.iloc[0]
                h, w = int(first.height), int(first.width)
                image = Image.open(refcoco.image_path(first.file_name)).convert("RGB")
                g = runner.ground(runner.encode_image(image), list(rows["sentence"]))
                gt_boxes = referent_boxes(rows, runner.device).float()
                for p, row in enumerate(rows.itertuples(index=False)):
                    gt = torch.as_tensor(refcoco.decode_mask(row.segmentation, h, w), device=runner.device)
                    mask_iou = pairwise_iou(upsample_mask_logits(g.mask_logits[p], h, w), gt[None])[:, 0]
                    box_iou = box_iou_xyxy(gt_boxes[p : p + 1], g.boxes_xyxy[p])[0]
                    top = int(g.scores[p].argmax())
                    pos = box_iou >= MATCH_IOU
                    rows_out.append({
                        "top1 mask IoU": float(mask_iou[top]),
                        "oracle mask IoU": float(mask_iou.max()),
                        "best-box query mask IoU": float(mask_iou[int(box_iou.argmax())]),
                        "positives mean mask IoU": float(mask_iou[pos].mean()) if pos.any() else float("nan"),
                        "positives per expression": int(pos.sum()),
                        "top1 is positive": float(pos[top]),
                        "top1 mask IoU when positive": float(mask_iou[top]) if pos[top] else float("nan"),
                    })
        results[name] = pd.DataFrame(rows_out).mean().to_dict()
        print(name, {k: round(v, 3) for k, v in results[name].items()}, flush=True)
        del runner
        torch.cuda.empty_cache()
    OUT_JSON.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
