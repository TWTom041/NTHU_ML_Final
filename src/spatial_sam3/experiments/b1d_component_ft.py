"""B1(d) component-isolated fine-tuning: which component, tuned alone with the same
parameter budget, recovers the most?

Components: text (L1, backbone.language_backbone), fusion (L2, transformer.encoder),
decoder (L3, transformer.decoder), scoring (L3, dot_prod_scoring). Each gets LoRA on its
forward()-invoked Linear layers with the rank that fits BUDGET trainable parameters.
The vision backbone is frozen. Every condition uses the same data, steps, and referring
objective (cross-entropy over the 200 queries, target = query best matching the referent's
box), so differences are attributable to *where* capacity is added.

Training: RefCOCO/+/g train-split spatial expressions in synthetic-pool images (SPEC D3/D5;
dev is untouched). Evaluation: the dev set and buckets of `baseline_dev`, so numbers compare
directly with plain SAM3.

    GPUS=1 scripts/art2 uv run python -m spatial_sam3.experiments.b1d_component_ft --component scoring
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from pycocotools.coco import COCO

from spatial_sam3.data import refcoco, splits
from spatial_sam3.experiments import baseline_dev
from spatial_sam3.lora import LoRALinear, apply_lora, rank_for_budget
from spatial_sam3.masks import box_iou_xyxy
from spatial_sam3.paths import DATA_ROOT, ML_ROOT, RESULTS_DIR
from spatial_sam3.sam3_runner import Sam3Runner

COMPONENTS = {
    "text": lambda m: m.backbone.language_backbone,
    "fusion": lambda m: m.transformer.encoder,
    "decoder": lambda m: m.transformer.decoder,
    "scoring": lambda m: m.dot_prod_scoring,
}
BUDGET = 262_144  # smallest budget that fits rank-1 LoRA on the text encoder (247,040)
STEPS = 1500
EXPRESSIONS_PER_STEP = 8
LR = 1e-3
MATCH_IOU = 0.5
SEED = 0


def train_expressions() -> pd.DataFrame:
    df = refcoco.load_expressions()
    pool = splits.read_split("synth_pool")
    return df[(df["split"] == "train") & df["image_id"].isin(pool) & df["relation"].notna()]


def referent_queries(g, rows: pd.DataFrame) -> torch.Tensor:
    """(P, Q) box IoU between each query and its expression's referent box."""
    gt = torch.tensor(
        [[x / r.width, y / r.height, (x + w) / r.width, (y + h) / r.height]
         for r in rows.itertuples() for x, y, w, h in [r.bbox_xywh]],
        device=g.logits.device,
    )
    return torch.stack([box_iou_xyxy(gt[i : i + 1], g.boxes_xyxy[i].detach())[0] for i in range(len(rows))])


def referring_loss(logits: torch.Tensor, ious: torch.Tensor, kind: str) -> torch.Tensor | None:
    """single: cross-entropy to the best-IoU query (v1).
    multi: every query with IoU >= MATCH_IOU is a positive, -log(sum of their softmax mass) (v2);
    near-duplicate queries of the referent are no longer pushed against each other."""
    pos = ious >= MATCH_IOU
    valid = pos.any(1)
    if not valid.any():
        return None
    z, ious, pos = logits[valid], ious[valid], pos[valid]
    if kind == "single":
        return F.cross_entropy(z, ious.argmax(1))
    return (torch.logsumexp(z, 1) - torch.logsumexp(z.masked_fill(~pos, float("-inf")), 1)).mean()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--component", choices=sorted(COMPONENTS), required=True)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--loss", choices=("single", "multi"), default="multi")
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--budget", type=int, default=BUDGET)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    runner = Sam3Runner(amp_dtype=torch.float16)
    model = runner.model
    for p in model.parameters():
        p.requires_grad_(False)
    component = COMPONENTS[args.component](model)
    rank = rank_for_budget(component, args.budget)
    run_name = f"{args.component}_{args.loss}_lr{args.lr:g}"
    params = apply_lora(component, rank)
    num_trainable = sum(p.numel() for p in params)
    print(f"component={args.component} rank={rank} trainable={num_trainable}", flush=True)

    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    scaler = torch.amp.GradScaler()
    train = train_expressions()
    groups = [g for _, g in train.groupby("image_id")]
    losses = []
    start = time.perf_counter()
    model.eval()  # dropout off; LoRA params still receive gradients
    for step in range(args.steps):
        rows = groups[int(rng.integers(len(groups)))]
        rows = rows.sample(n=min(EXPRESSIONS_PER_STEP, len(rows)), random_state=int(rng.integers(1 << 31)))
        image = Image.open(refcoco.image_path(rows.iloc[0].file_name)).convert("RGB")
        features = runner.encode_image(image)
        with torch.enable_grad():
            g = runner.forward_grounding(features, list(rows["sentence"]))
            loss = referring_loss(g.logits, referent_queries(g, rows), args.loss)
            if loss is None:
                continue
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        losses.append(float(loss))
        if len(losses) == 1:
            # lora_b starts at zero, so it gets a gradient iff the wrapped layer ran forward().
            unused = [n for n, m in component.named_modules() if isinstance(m, LoRALinear) and m.lora_b.grad is None]
            print(f"LoRA layers not used by grounding: {len(unused)} {unused[:10]}", flush=True)
        if step % 100 == 0:
            print(f"step {step} loss {np.mean(losses[-100:]):.4f} {time.perf_counter() - start:.0f}s", flush=True)

    ckpt_dir = ML_ROOT / "ckpt/b1d"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save([p.detach().cpu() for p in params], ckpt_dir / f"{run_name}.pt")

    expressions = baseline_dev.dev_expressions()
    coco = COCO(str(DATA_ROOT / "coco/annotations/instances_train2014.json"))
    records = []
    with torch.inference_mode():
        for _, rows in expressions.groupby("image_id"):
            records.extend(baseline_dev.evaluate_image(runner, coco, rows))
    summary = baseline_dev.summarize(pd.DataFrame(records))
    out = {
        "component": args.component,
        "loss": args.loss,
        "rank": rank,
        "trainable_params": num_trainable,
        "steps": args.steps,
        "lr": args.lr,
        "budget": args.budget,
        "train_seconds": time.perf_counter() - start,
        "final_loss": float(np.mean(losses[-100:])),
        "summary": summary.to_dict(orient="records"),
    }
    (RESULTS_DIR / f"b1d_{run_name}.json").write_text(json.dumps(out, indent=2))
    print(baseline_dev.to_markdown(summary))


if __name__ == "__main__":
    main()
