"""Plain SAM3 on the Ref-L4 val split (SPEC A2 baseline).

Prediction = the top-1 query (highest sigmoid(logit) * sigmoid(presence)), full caption as
the prompt (SAM3 truncates it to 32 tokens). Ref-L4 ground truth is a box, so:

  box IoU   top-1 query box vs GT box, every row (Ref-L4's own protocol is box accuracy)
  mask IoU  top-1 query mask vs the COCO instance mask, COCO-sourced rows only

All val captions are run; the spatial subset is the headline, non-spatial is a reference.
Resumable: per-image records are appended to $ML_ROOT/runs/refl4_baseline_val/records.jsonl.

    CPUS=8 MEM=32G TIME=120 scripts/gpu_slot uv run python -W ignore -m spatial_sam3.experiments.refl4_baseline
"""

import json

import numpy as np
import pandas as pd
import torch
from PIL import Image

from spatial_sam3.data import refcoco, refl4
from spatial_sam3.lexicon import RELATION_TYPES
from spatial_sam3.masks import upsample_mask_logits
from spatial_sam3.paths import ML_ROOT, RESULTS_DIR
from spatial_sam3.sam3_runner import Sam3Runner

SPLIT = "val"
BATCH = 8
MATCH_IOU = 0.5
MACC_THRESHOLDS = np.arange(0.5, 1.0, 0.05)  # Ref-L4's mAcc@0.5:0.95 (IoU > threshold)
SMALL, LARGE = 128, 256  # Ref-L4 size buckets on sqrt(box area)
RUN_DIR = ML_ROOT / "runs/refl4_baseline_val"
RECORDS_PATH = RUN_DIR / "records.jsonl"
OUT_JSON = RESULTS_DIR / "refl4_baseline_val.json"
OUT_MD = RESULTS_DIR / "refl4_baseline_val.md"


def size_bucket(bbox_xywh) -> str:
    side = float(np.sqrt(bbox_xywh[2] * bbox_xywh[3]))
    return "small" if side < SMALL else "medium" if side <= LARGE else "large"


def evaluate_image(runner: Sam3Runner, rows: pd.DataFrame) -> list[dict]:
    first = rows.iloc[0]
    h, w = int(first.height), int(first.width)
    image = Image.open(refl4.image_path(first.file_name)).convert("RGB")
    if image.size != (w, h):
        raise ValueError(f"{first.file_name}: size {image.size} != annotated {(w, h)}")
    features = runner.encode_image(image)
    device = runner.device
    scale = torch.tensor([w, h, w, h], device=device, dtype=torch.float32)
    records = []
    for start in range(0, len(rows), BATCH):
        chunk = rows.iloc[start : start + BATCH]
        g = runner.ground(features, list(chunk["sentence"]))
        tops = g.scores.argmax(1)
        for p, r in enumerate(chunk.itertuples(index=False)):
            top = int(tops[p])
            pred_box = g.boxes_xyxy[p, top] * scale
            x, y, bw, bh = (float(v) for v in r.bbox_xywh)
            gt_box = torch.tensor([x, y, x + bw, y + bh], device=device)
            wh = (torch.minimum(pred_box[2:], gt_box[2:]) - torch.maximum(pred_box[:2], gt_box[:2])).clamp(min=0)
            box_inter = float(wh.prod())
            pred_area = float((pred_box[2:] - pred_box[:2]).clamp(min=0).prod())
            box_union = pred_area + bw * bh - box_inter
            rec = {
                "dataset": "refl4",
                "split": r.split,
                "ann_id": int(r.ann_id),
                "image_id": r.image_id,
                "source": r.source,
                "relation": "non-spatial" if pd.isna(r.relation) else r.relation,
                "relation_in_context": None if pd.isna(r.relation_in_context) else r.relation_in_context,
                "truncated": bool(r.truncated),
                "num_tokens": int(r.num_tokens),
                "size": size_bucket(r.bbox_xywh),
                "sentence": r.sentence,
                "score_top": float(g.scores[p, top]),
                "presence": float(g.presence_logits[p].sigmoid()),
                "pred_box_xyxy": [round(float(v), 2) for v in pred_box],
                "box_iou": box_inter / max(box_union, 1e-9),
                "box_inter": box_inter,
                "box_union": box_union,
                "mask_iou": None,
                "mask_inter": None,
                "mask_union": None,
            }
            if not pd.isna(r.segmentation):
                mask = upsample_mask_logits(g.mask_logits[p, top], h, w)
                gt = torch.as_tensor(refcoco.decode_mask(r.segmentation, h, w), device=device)
                inter = int((mask & gt).sum())
                union = int((mask | gt).sum())
                rec.update(mask_iou=inter / max(union, 1), mask_inter=inter, mask_union=union)
            records.append(rec)
    return records


def _metrics(g: pd.DataFrame) -> dict:
    out = {
        "n": len(g),
        "box gIoU": g["box_iou"].mean(),
        "box cIoU": g["box_inter"].sum() / max(g["box_union"].sum(), 1e-9),
        "box Acc@0.5": (g["box_iou"] >= MATCH_IOU).mean(),
        "box mAcc@.5:.95": float(np.mean([(g["box_iou"] > t).mean() for t in MACC_THRESHOLDS])),
    }
    m = g[g["mask_iou"].notna()]
    out["n mask"] = len(m)
    if len(m):
        out["mask gIoU"] = m["mask_iou"].mean()
        out["mask cIoU"] = m["mask_inter"].sum() / max(m["mask_union"].sum(), 1)
        out["mask Acc@0.5"] = (m["mask_iou"] >= MATCH_IOU).mean()
    else:
        out["mask gIoU"] = out["mask cIoU"] = out["mask Acc@0.5"] = float("nan")
    return out


def summarize(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    spatial = df[df["relation"] != "non-spatial"]
    by_relation = []
    for source in ("all", "coco", "o365"):
        s = df if source == "all" else df[df["source"] == source]
        groups = [("spatial", s[s["relation"] != "non-spatial"])]
        groups += [(rel, s[s["relation"] == rel]) for rel in RELATION_TYPES]
        groups.append(("non-spatial", s[s["relation"] == "non-spatial"]))
        by_relation += [{"source": source, "subset": k, **_metrics(g)} for k, g in groups]
    slices = []
    for name, col, values in (
        ("truncated at 32 tokens", "truncated", (False, True)),
        ("relation term in SAM3 context", "relation_in_context", None),
        ("size", "size", ("small", "medium", "large")),
    ):
        if values is None:
            parts = [("yes", spatial[spatial[col].notna()]), ("no", spatial[spatial[col].isna()])]
        else:
            parts = [(str(v), spatial[spatial[col] == v]) for v in values]
        slices += [{"source": name, "subset": k, **_metrics(g)} for k, g in parts]
    return {"by_relation": pd.DataFrame(by_relation), "spatial_slices": pd.DataFrame(slices)}


def to_markdown(table: pd.DataFrame, first: str) -> str:
    cols = list(table.columns)
    lines = [
        "| " + " | ".join([first, *cols[1:]]) + " |",
        "|---|---|" + "---:|" * (len(cols) - 2),
    ]
    for _, row in table.iterrows():
        cells = [str(row[cols[0]]), str(row[cols[1]])]
        for c in cols[2:]:
            v = row[c]
            cells.append(str(int(v)) if c.startswith("n") else ("—" if pd.isna(v) else f"{v:.3f}"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def load_done() -> list[dict]:
    if not RECORDS_PATH.exists():
        return []
    return [json.loads(line) for line in RECORDS_PATH.read_text().splitlines() if line.strip()]


def main() -> None:
    expressions = refl4.load_expressions()
    expressions = expressions[expressions["split"] == SPLIT]
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    records = load_done()
    done = {r["image_id"] for r in records}
    groups = [(i, rows) for i, rows in expressions.groupby("image_id") if i not in done]
    print(f"{len(done)} images done, {len(groups)} to go", flush=True)
    if groups:
        runner = Sam3Runner(amp_dtype=torch.float16)
        with open(RECORDS_PATH, "a") as f:
            for k, (_, rows) in enumerate(groups):
                recs = evaluate_image(runner, rows)
                # One line per image keeps the file resumable after a yield/cancel.
                f.write("".join(json.dumps(r) + "\n" for r in recs))
                f.flush()
                records.extend(recs)
                if k % 200 == 0:
                    print(f"{k}/{len(groups)} images", flush=True)
    df = pd.DataFrame(records)
    if len(df) != len(expressions) or df["ann_id"].duplicated().any():
        raise RuntimeError(f"{len(df)} records for {len(expressions)} expressions")
    tables = summarize(df)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(
            {
                "config": {
                    "split": SPLIT,
                    "prediction": "top-1 query",
                    "precision": "fp16 autocast",
                    "acc_threshold": "IoU >= 0.5 (mAcc uses Ref-L4's IoU > t)",
                },
                "summary": {k: t.to_dict(orient="records") for k, t in tables.items()},
                "records": records,
            }
        )
    )
    OUT_MD.write_text(
        f"# Plain SAM3 on Ref-L4 {SPLIT} (fp16, prediction = top-1 query, full caption as prompt)\n\n"
        "Ref-L4 GT is a box: **box** metrics compare the top-1 query's box with the GT box on every "
        "row; **mask** metrics compare the top-1 mask with the COCO instance mask on COCO-sourced rows "
        "only (`n mask`). Acc@0.5 counts IoU ≥ 0.5; mAcc@.5:.95 follows Ref-L4 (IoU > t).\n\n"
        "## By relation type and image source\n\n"
        + to_markdown(tables["by_relation"], "source")
        + "\n## Spatial subset slices (all sources)\n\n"
        + to_markdown(tables["spatial_slices"], "slice")
    )
    print(OUT_MD.read_text())


if __name__ == "__main__":
    main()
