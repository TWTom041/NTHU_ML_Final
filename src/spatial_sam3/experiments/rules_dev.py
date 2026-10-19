"""Track A rules-only (parser + geometry rules over SAM3 candidates) on the dev set of
`baseline_dev`, compared per expression with plain SAM3.

Variants in the summary:
  SAM3            plain SAM3, full sentence, top-1 query (from results/baseline_dev.json)
  rules           rules for every relation type; unresolved expressions fall back to SAM3
  rules abs+ord   rules for absolute/ordinal only; relative and non-spatial use SAM3

    GPUS=1 scripts/art2 uv run python -m spatial_sam3.experiments.rules_dev
"""

import json

import pandas as pd
import torch
from PIL import Image

from spatial_sam3.data import refcoco
from spatial_sam3.experiments import baseline_dev
from spatial_sam3.masks import upsample_mask_logits
from spatial_sam3.parser import parse
from spatial_sam3.paths import RESULTS_DIR
from spatial_sam3.rules import candidates, select
from spatial_sam3.sam3_runner import Sam3Runner

BATCH = 16
OUT_JSON = RESULTS_DIR / "rules_dev.json"
OUT_MD = RESULTS_DIR / "rules_dev.md"


def evaluate_image(runner: Sam3Runner, rows: pd.DataFrame) -> list[dict]:
    first = rows.iloc[0]
    h, w = int(first.height), int(first.width)
    features = runner.encode_image(Image.open(refcoco.image_path(first.file_name)).convert("RGB"))
    parsed = [parse(s) for s in rows["sentence"]]
    prompts = sorted({p.target for p in parsed} | {p.anchor for p in parsed if p.anchor})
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
        anchors = candidates(scores[index[p.anchor]], boxes[index[p.anchor]]) if p.anchor else []
        chosen = select(p, cands, anchors)
        record = {"sent_id": int(r.sent_id), "dataset": r.dataset, "relation": r.relation, "resolved": chosen is not None}
        if chosen is not None:
            pred = upsample_mask_logits(masks[t, chosen.query], h, w)
            gt = torch.as_tensor(refcoco.decode_mask(r.segmentation, h, w), device=pred.device)
            inter, union = int((pred & gt).sum()), int((pred | gt).sum())
            record.update(inter=inter, union=union, iou=inter / max(union, 1))
        records.append(record)
    return records


def main() -> None:
    expressions = baseline_dev.dev_expressions()
    baseline = pd.DataFrame(json.loads((RESULTS_DIR / "baseline_dev.json").read_text())).set_index(["dataset", "sent_id"])
    runner = Sam3Runner(amp_dtype=torch.float16)
    records = []
    with torch.inference_mode():
        for i, (_, rows) in enumerate(expressions.groupby("image_id")):
            records.extend(evaluate_image(runner, rows))
            if i % 200 == 0:
                print(f"{i} images", flush=True)
    df = pd.DataFrame(records)
    # sent_ids repeat across datasets: align on (dataset, sent_id), then share df's index.
    base = baseline.loc[pd.MultiIndex.from_frame(df[["dataset", "sent_id"]])].set_index(df.index)
    variants = {}
    for name, use_rules in (
        ("rules", df["resolved"]),
        ("rules abs+ord", df["resolved"] & df["relation"].isin(["absolute", "ordinal"])),
    ):
        iou = df["iou"].where(use_rules, base["iou_top"])
        inter = df["inter"].where(use_rules, base["inter"])
        union = df["union"].where(use_rules, base["union"])
        variants[name] = (iou, inter, union, use_rules)
    variants["SAM3"] = (base["iou_top"], base["inter"], base["union"], pd.Series(False, index=df.index))

    rows = []
    for (dataset, relation), idx in df.groupby(["dataset", "relation"]).groups.items():
        for name, (iou, inter, union, used) in variants.items():
            rows.append(
                {
                    "dataset": dataset,
                    "relation": relation,
                    "method": name,
                    "n": len(idx),
                    "gIoU": float(iou.loc[idx].mean()),
                    "cIoU": float(inter.loc[idx].sum() / max(union.loc[idx].sum(), 1)),
                    "Acc@0.5": float((iou.loc[idx] >= 0.5).mean()),
                    "rules used": float(used.loc[idx].mean()),
                }
            )
    summary = pd.DataFrame(rows)
    OUT_JSON.write_text(json.dumps({"summary": rows, "records": df.to_dict(orient="records")}))
    lines = ["| dataset | relation | method | n | gIoU | cIoU | Acc@0.5 | rules used |", "|---|---|---|---:|---:|---:|---:|---:|"]
    for r in summary.itertuples(index=False):
        lines.append(
            f"| {r.dataset} | {r.relation} | {r.method} | {r.n} | {r.gIoU:.3f} | {r.cIoU:.3f} | {r._6:.3f} | {r._7:.3f} |"
        )
    OUT_MD.write_text("# Track A rules-only vs plain SAM3 — dev\n\n" + "\n".join(lines) + "\n")
    print(OUT_MD.read_text())


if __name__ == "__main__":
    main()
