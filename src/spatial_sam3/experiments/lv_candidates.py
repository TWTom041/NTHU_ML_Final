"""LV-zs stage 1 (SAM3 side): candidate masks and per-candidate highlight renderings.

Expressions: every dev ordinal + relative expression of `baseline_dev.dev_expressions()`
plus a fixed random 1,000 dev absolute expressions (seed 0). `SUBSET` (300, seed 0) of them
is the variant-selection subset.

Per expression: parse -> SAM3 on the parsed target phrase -> `rules.candidates` (score >= 0.3,
de-duplicated, <= 20) -> full-resolution candidate masks (RLE) with IoU vs GT, and one
rendering per candidate and variant (see `render`) for the Laya Vision reranker (stage 2,
reranker/lv_score.py, separate uv env). Output under $ML_ROOT/lv/dev/:

    cands/<image_id>.json            per-image records (resume: existing images are skipped)
    render/<variant>/<dataset>_<sent_id>_<k>.jpg
    candidates.jsonl                 all records, written at the end

    CPUS=8 MEM=48G TIME=90 scripts/gpu_slot uv run python -W ignore -m spatial_sam3.experiments.lv_candidates
"""

import json

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from pycocotools import mask as mask_utils

from spatial_sam3.data import refcoco
from spatial_sam3.experiments import baseline_dev
from spatial_sam3.masks import upsample_mask_logits
from spatial_sam3.parser import parse
from spatial_sam3.paths import ML_ROOT
from spatial_sam3.rules import candidates
from spatial_sam3.sam3_runner import Sam3Runner

SEED = 0
ABSOLUTE_SAMPLE = 1000
SUBSET = 300
BATCH = 16
VARIANTS = ("dim", "outline")
OUT_DIR = ML_ROOT / "lv" / "dev"
RED = np.array([255, 0, 0], dtype=np.float32)


def eval_expressions() -> pd.DataFrame:
    """Dev ordinal + relative expressions and 1,000 absolute ones (seed 0), with a `subset` flag."""
    dev = baseline_dev.dev_expressions()
    ord_rel = dev[dev["relation"].isin(["ordinal", "relative"])]
    absolute = dev[dev["relation"] == "absolute"].sample(n=ABSOLUTE_SAMPLE, random_state=SEED)
    out = pd.concat([ord_rel, absolute]).reset_index(drop=True)
    out["subset"] = False
    out.loc[out.sample(n=SUBSET, random_state=SEED).index, "subset"] = True
    return out


def encode_rle(mask: np.ndarray) -> dict:
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    return {"size": list(rle["size"]), "counts": rle["counts"].decode("ascii")}


def render(image: np.ndarray, mask: np.ndarray, variant: str) -> np.ndarray:
    """HxWx3 uint8 image + HxW bool candidate mask -> highlight rendering.

    dim      outside the mask dimmed to 35%, the mask tinted 35% red, red contour
    outline  image unchanged, red contour and red bounding box of the mask
    """
    h, w = mask.shape
    thickness = max(2, round(max(h, w) / 200))
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if variant == "dim":
        img = image.astype(np.float32)
        m = mask[..., None]
        out = np.where(m, 0.65 * img + 0.35 * RED, 0.35 * img).round().astype(np.uint8)
        cv2.drawContours(out, contours, -1, (255, 0, 0), thickness)
    elif variant == "outline":
        out = image.copy()
        cv2.drawContours(out, contours, -1, (255, 0, 0), thickness)
        ys, xs = np.nonzero(mask)
        if len(xs):
            cv2.rectangle(out, (int(xs.min()), int(ys.min())), (int(xs.max()), int(ys.max())), (255, 0, 0), max(1, thickness // 2))
    else:
        raise ValueError(variant)
    return out


def process_image(runner: Sam3Runner, rows: pd.DataFrame) -> list[dict]:
    first = rows.iloc[0]
    h, w = int(first.height), int(first.width)
    pil = Image.open(refcoco.image_path(first.file_name)).convert("RGB")
    image = np.asarray(pil)
    features = runner.encode_image(pil)
    parsed = [parse(s) for s in rows["sentence"]]
    prompts = sorted({p.target for p in parsed})
    index = {p: i for i, p in enumerate(prompts)}
    scores, boxes, masks = [], [], []
    for start in range(0, len(prompts), BATCH):
        g = runner.ground(features, prompts[start : start + BATCH])
        scores.append(g.scores)
        boxes.append(g.boxes_xyxy)
        masks.append(g.mask_logits)
    scores, boxes, masks = torch.cat(scores), torch.cat(boxes), torch.cat(masks)

    records = []
    for r, p in zip(rows.itertuples(index=False), parsed):
        t = index[p.target]
        cands = candidates(scores[t], boxes[t])
        gt = refcoco.decode_mask(r.segmentation, h, w)
        gt_t = torch.as_tensor(gt, device=runner.device)
        cand_records = []
        if cands:
            cand_masks = upsample_mask_logits(masks[t, [c.query for c in cands]], h, w)
            for k, (c, m) in enumerate(zip(cands, cand_masks)):
                inter, union = int((m & gt_t).sum()), int((m | gt_t).sum())
                m_np = m.cpu().numpy()
                paths = {}
                for variant in VARIANTS:
                    path = OUT_DIR / "render" / variant / f"{r.dataset}_{int(r.sent_id)}_{k}.jpg"
                    Image.fromarray(render(image, m_np, variant)).save(path, quality=92)
                    paths[variant] = str(path.relative_to(OUT_DIR))
                cand_records.append(
                    {
                        "k": k,
                        "query": c.query,
                        "score": c.score,
                        "box_xyxy": [float(v) for v in c.box],
                        "area": int(m_np.sum()),
                        "inter": inter,
                        "union": union,
                        "iou": inter / max(union, 1),
                        "rle": encode_rle(m_np),
                        "render": paths,
                    }
                )
        records.append(
            {
                "dataset": r.dataset,
                "sent_id": int(r.sent_id),
                "image_id": int(r.image_id),
                "file_name": r.file_name,
                "height": h,
                "width": w,
                "relation": r.relation,
                "subset": bool(r.subset),
                "sentence": r.sentence,
                "target": p.target,
                "parsed_relation": p.relation,
                "anchor": p.anchor,
                "gt_area": int(gt.sum()),
                "gt_rle": encode_rle(gt),
                "candidates": cand_records,
            }
        )
    return records


def main() -> None:
    expressions = eval_expressions()
    (OUT_DIR / "cands").mkdir(parents=True, exist_ok=True)
    for variant in VARIANTS:
        (OUT_DIR / "render" / variant).mkdir(parents=True, exist_ok=True)
    groups = list(expressions.groupby("image_id"))
    todo = [(i, rows) for i, rows in groups if not (OUT_DIR / "cands" / f"{i}.json").exists()]
    print(f"{len(expressions)} expressions, {len(groups)} images, {len(todo)} to do", flush=True)
    if todo:
        runner = Sam3Runner(amp_dtype=torch.float16)
        with torch.inference_mode():
            for n, (image_id, rows) in enumerate(todo):
                records = process_image(runner, rows)
                tmp = OUT_DIR / "cands" / f"{image_id}.json.tmp"
                tmp.write_text(json.dumps(records))
                tmp.rename(OUT_DIR / "cands" / f"{image_id}.json")
                if n % 200 == 0:
                    print(f"{n} / {len(todo)} images", flush=True)
    records = [rec for image_id, _ in groups for rec in json.loads((OUT_DIR / "cands" / f"{image_id}.json").read_text())]
    with open(OUT_DIR / "candidates.jsonl", "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    n_c = np.array([len(r["candidates"]) for r in records])
    recall = np.mean([any(c["iou"] >= 0.5 for c in r["candidates"]) for r in records])
    print(
        f"{len(records)} records; candidates mean {n_c.mean():.2f}, 0: {(n_c == 0).mean():.3f}, "
        f"1: {(n_c == 1).mean():.3f}, >=2: {(n_c >= 2).mean():.3f}; candidate recall {recall:.3f}"
    )


if __name__ == "__main__":
    main()
