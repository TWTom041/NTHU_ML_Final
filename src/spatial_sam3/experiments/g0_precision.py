"""Gate G0: SAM3 fp16 autocast vs fp32 on a V100 (SPEC §5.1).

Runs plain SAM3 (full referring sentence as the prompt, prediction = highest-scoring
query) on dev expressions in both precisions and compares them.

    GPUS=1 scripts/art2 uv run python -m spatial_sam3.experiments.g0_precision
"""

import json
import time

import numpy as np
import torch
from PIL import Image

from spatial_sam3.data import refcoco, splits
from spatial_sam3.masks import iou, upsample_mask_logits
from spatial_sam3.paths import RESULTS_DIR
from spatial_sam3.sam3_runner import Sam3Runner

NUM_SAMPLES = 50
SEED = 0
OUT_PATH = RESULTS_DIR / "g0_precision.json"
# Initial expectation from SPEC §5.1.
EXPECTED_MEAN_IOU = 0.99


def sample_dev_expressions(n: int, seed: int):
    df = refcoco.load_expressions()
    dev = df[(df["split"] == "train") & df["image_id"].isin(splits.read_split("dev"))]
    return dev.sample(n=n, random_state=seed)


def predict(runner: Sam3Runner, image: Image.Image, sentence: str):
    torch.cuda.synchronize()
    start = time.perf_counter()
    feats = runner.encode_image(image)
    g = runner.ground(feats, [sentence])
    best = int(g.scores[0].argmax())
    mask = upsample_mask_logits(g.mask_logits[0, best], image.height, image.width)
    torch.cuda.synchronize()
    return mask.cpu().numpy(), best, float(g.scores[0, best]), time.perf_counter() - start


def main() -> None:
    sample = sample_dev_expressions(NUM_SAMPLES, SEED)
    runner = Sam3Runner()
    records = []
    for r in sample.itertuples(index=False):
        image = Image.open(refcoco.image_path(r.file_name)).convert("RGB")
        gt = refcoco.decode_mask(r.segmentation, r.height, r.width)
        per_precision = {}
        for name, dtype in (("fp32", None), ("fp16", torch.float16)):
            runner.amp_dtype = dtype
            predict(runner, image, r.sentence)  # warm-up for timing
            per_precision[name] = predict(runner, image, r.sentence)
        (m32, q32, s32, t32), (m16, q16, s16, t16) = per_precision["fp32"], per_precision["fp16"]
        records.append(
            {
                "sent_id": int(r.sent_id),
                "dataset": r.dataset,
                "sentence": r.sentence,
                "iou_fp16_vs_fp32": iou(m16, m32),
                "same_top_query": q16 == q32,
                "score_fp32": s32,
                "score_fp16": s16,
                "gt_iou_fp32": iou(m32, gt),
                "gt_iou_fp16": iou(m16, gt),
                "seconds_fp32": t32,
                "seconds_fp16": t16,
            }
        )
        print(json.dumps(records[-1]), flush=True)

    def mean(key):
        return float(np.mean([rec[key] for rec in records]))

    summary = {
        "num_samples": len(records),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "mean_iou_fp16_vs_fp32": mean("iou_fp16_vs_fp32"),
        "min_iou_fp16_vs_fp32": float(min(rec["iou_fp16_vs_fp32"] for rec in records)),
        "same_top_query_rate": mean("same_top_query"),
        "mean_abs_score_diff": float(np.mean([abs(rec["score_fp32"] - rec["score_fp16"]) for rec in records])),
        "gIoU_fp32": mean("gt_iou_fp32"),
        "gIoU_fp16": mean("gt_iou_fp16"),
        "median_seconds_fp32": float(np.median([rec["seconds_fp32"] for rec in records])),
        "median_seconds_fp16": float(np.median([rec["seconds_fp16"] for rec in records])),
    }
    summary["passed"] = summary["mean_iou_fp16_vs_fp32"] >= EXPECTED_MEAN_IOU
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps({"summary": summary, "records": records}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
