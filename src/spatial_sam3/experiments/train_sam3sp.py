"""SAM3-Sp training and dev evaluation (SPEC B2-B4).

Conditions (same data, steps, LoRA, and loss; only the architecture differs):
    control     LoRA on text (rank 1) + fusion (rank 9) encoders = B4 "SAM3 + fine-tuning only"
    coord       + coordinate-aware fusion (L2)                 see spatial_sam3.sam3sp
    bidir       + gated bidirectional text encoder (L1), identity at init
    both        + coord + gated bidir
    bidir_hard  + causal mask replaced by full attention (not identity at init; negative result)

Training: all RefCOCO/+/g train-split expressions (spatial and non-spatial) in synthetic-pool
images; 3000 steps x <= 8 expressions of one image; loss = multi-positive referring loss +
box/mask localization loss on the matched queries (spatial_sam3.training; the localization
term is a protocol change vs B1(d), added after the first sweep's mask drift / collapse);
AdamW one-cycle, lr text LoRA 3e-4, fusion LoRA 1e-3 (best B1(d) v2 lr per component),
new parameters (coord_proj, bidir gates) 1e-3; fp16 autocast + GradScaler; vision backbone
frozen. Resumable: training state every RESUME_EVERY steps and evaluation progress every 200
images live under $ML_ROOT/ckpt/sam3sp/, so a job cancelled by the yield watcher continues.

    CPUS=8 MEM=48G TIME=150 scripts/gpu_slot uv run python -W ignore \
        -m spatial_sam3.experiments.train_sam3sp --cond coord
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image

from spatial_sam3 import sam3sp
from spatial_sam3.data import refcoco
from spatial_sam3.experiments import baseline_dev
from spatial_sam3.paths import ML_ROOT, RESULTS_DIR
from spatial_sam3.sam3_runner import Sam3Runner
from spatial_sam3.training import (
    LOC_WEIGHTS,
    evaluate_dev,
    localization_loss,
    referent_queries,
    referring_loss,
    sample_step,
    train_expressions,
)

CONDITIONS = {  # name: (coord, bidir, bidir_mode)
    "control": (False, False, None),
    "coord": (True, False, None),
    "bidir": (False, True, "gated"),
    "both": (True, True, "gated"),
    "bidir_hard": (False, True, "hard"),
}
STEPS = 3000
LRS = {"text_lora": 3e-4, "fusion_lora": 1e-3, "coord": 1e-3, "bidir_gate": 1e-3}
LOSS = "multi"
SEED = 0
RESUME_EVERY = 250
LOG_EVERY = 100
CKPT_DIR = ML_ROOT / "ckpt/sam3sp"


def coord_norms(model) -> list[float]:
    return [float(layer.coord_proj.weight.norm()) for layer in model.transformer.encoder.layers if hasattr(layer, "coord_proj")]


def gate_values(model) -> list[float]:
    blocks = model.backbone.language_backbone.encoder.transformer.resblocks
    return [float(torch.tanh(b.bidir_gate)) for b in blocks if hasattr(b, "bidir_gate")]


def coord_usage(runner: Sam3Runner, rows_per_image: list[pd.DataFrame]) -> list[float]:
    """Per fusion layer: mean token norm of coord_proj(query_pos) / mean token norm of the
    content query norm2(tgt) it is added to. 0 means the positional term is unused."""
    layers = runner.model.transformer.encoder.layers
    sums = [[0.0, 0.0] for _ in layers]
    handles = []
    for i, layer in enumerate(layers):
        handles.append(layer.coord_proj.register_forward_hook(lambda _m, _a, o, i=i: sums[i].__setitem__(0, sums[i][0] + float(o.float().norm(dim=-1).mean()))))
        handles.append(layer.norm2.register_forward_hook(lambda _m, _a, o, i=i: sums[i].__setitem__(1, sums[i][1] + float(o.float().norm(dim=-1).mean()))))
    try:
        for rows in rows_per_image:
            image = Image.open(refcoco.image_path(rows.iloc[0].file_name)).convert("RGB")
            runner.ground(runner.encode_image(image), list(rows["sentence"]))
    finally:
        for h in handles:
            h.remove()
    return [a / b for a, b in sums]


def train(runner: Sam3Runner, groups_params: dict, steps: int, cond: str) -> dict:
    model = runner.model
    param_groups = [{"params": ps, "lr": LRS[k], "name": k} for k, ps in groups_params.items() if ps]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[g["lr"] for g in param_groups], total_steps=steps, pct_start=0.05
    )
    scaler = torch.amp.GradScaler()
    rng = np.random.default_rng(SEED)
    groups = [g for _, g in train_expressions(spatial_only=False).groupby("image_id")]
    print(f"train: {sum(len(g) for g in groups)} expressions in {len(groups)} images", flush=True)

    resume = CKPT_DIR / f"{cond}.resume.pt"
    log = {"curve": [], "first_step_grad_norms": None, "no_positive": 0, "nonfinite_loss": 0}
    step0, losses, parts, elapsed = 0, [], [], 0.0
    if resume.exists():
        st = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(st["state"], strict=False)
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        scaler.load_state_dict(st["scaler"])
        rng.bit_generator.state = st["rng"]
        step0, losses, parts, elapsed, log = st["step"], st["losses"], st["parts"], st["elapsed"], st["log"]
        print(f"train: resumed at step {step0}", flush=True)

    def save_resume(step: int) -> None:
        tmp = resume.with_suffix(".tmp")
        torch.save(
            {"state": sam3sp.trainable_state(model), "optimizer": optimizer.state_dict(),
             "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
             "rng": rng.bit_generator.state, "step": step, "losses": losses, "parts": parts,
             "elapsed": elapsed + time.perf_counter() - start, "log": log},
            tmp,
        )
        tmp.replace(resume)

    start = time.perf_counter()
    model.eval()  # dropout off; trainable params still receive gradients
    for step in range(step0, steps):
        if step > step0 and step % RESUME_EVERY == 0:
            save_resume(step)
        rows = sample_step(groups, rng)
        image = Image.open(refcoco.image_path(rows.iloc[0].file_name)).convert("RGB")
        features = runner.encode_image(image)
        with torch.enable_grad():
            g = runner.forward_grounding(features, list(rows["sentence"]))
            ious = referent_queries(g, rows)
            ref = referring_loss(g.logits, ious, LOSS)
            loc, loc_parts = localization_loss(g, rows, ious)
            # Without positives (box IoU >= 0.5) the referring term is undefined; the
            # localization term (always includes the best-IoU query) still trains.
            loss = loc if ref is None else ref + loc
        log["no_positive"] += ref is None
        if not torch.isfinite(loss):
            log["nonfinite_loss"] += 1
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if log["first_step_grad_norms"] is None:
            # coord_proj and the gates start at zero, so they get a gradient iff the patched forward ran.
            log["first_step_grad_norms"] = {
                pg["name"]: float(sum(p.grad.float().norm() ** 2 for p in pg["params"] if p.grad is not None) ** 0.5)
                / scaler.get_scale()
                for pg in param_groups
            }
            print(f"first-step grad norms: {log['first_step_grad_norms']}", flush=True)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        losses.append(float(loss))
        parts.append({"referring": float(ref) if ref is not None else float("nan"), **loc_parts})
        if step % LOG_EVERY == 0:
            recent = pd.DataFrame(parts[-LOG_EVERY:]).mean().to_dict()
            point = {"step": step, "loss": float(np.mean(losses[-LOG_EVERY:])), **recent,
                     "scale": scaler.get_scale(), "lr": [pg["lr"] for pg in optimizer.param_groups],
                     "coord_norm": coord_norms(model), "gates": gate_values(model)}
            log["curve"].append(point)
            print(f"step {step} loss {point['loss']:.4f} ref {recent['referring']:.4f} "
                  f"mask_dice {recent['mask_dice']:.4f} scale {point['scale']:.0f} no_positive {log['no_positive']} "
                  f"{elapsed + time.perf_counter() - start:.0f}s", flush=True)
    log["final_loss"] = float(np.mean(losses[-LOG_EVERY:]))
    log["train_seconds"] = elapsed + time.perf_counter() - start
    return log


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cond", choices=sorted(CONDITIONS), required=True)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--ablate", action="store_true",
                        help="evaluate a trained condition with its new parameters (coord_proj, bidir gates) zeroed, "
                             "i.e. the trained LoRA alone: does the trained model use the redesign?")
    args = parser.parse_args()
    tag = f"{args.cond}_ablated" if args.ablate else args.cond
    out_path = RESULTS_DIR / f"sam3sp_{tag}.json"
    if out_path.exists():
        print(f"{out_path} exists; nothing to do")
        return

    torch.manual_seed(SEED)
    runner = Sam3Runner(amp_dtype=torch.float16)
    model = runner.model
    coord, bidir, bidir_mode = CONDITIONS[args.cond]
    groups_params = sam3sp.build(model, coord=coord, bidir=bidir, bidir_mode=bidir_mode)
    sizes = {k: sum(p.numel() for p in ps) for k, ps in groups_params.items()}
    config = {"cond": args.cond, "coord": coord, "bidir": bidir, "bidir_mode": bidir_mode, "lora": True,
              "text_lora_rank": sam3sp.TEXT_LORA_RANK, "fusion_lora_rank": sam3sp.FUSION_LORA_RANK,
              "steps": args.steps, "lrs": LRS, "loss": LOSS, "loc_weights": LOC_WEIGHTS, "seed": SEED,
              "trainable_params": sizes}
    print(f"config: {config}", flush=True)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    final = CKPT_DIR / f"{args.cond}.pt"
    if final.exists():
        ckpt = torch.load(final, map_location="cpu")
        model.load_state_dict(ckpt["state"], strict=False)
        log = ckpt["config"]["train"]
        print(f"loaded trained state from {final}", flush=True)
    else:
        assert not args.ablate, f"--ablate needs a trained checkpoint {final}"
        log = train(runner, groups_params, args.steps, args.cond)
        sam3sp.save(model, final, {**config, "train": log})
        (CKPT_DIR / f"{args.cond}.resume.pt").unlink(missing_ok=True)

    if args.ablate:
        with torch.no_grad():
            for p in groups_params["coord"] + groups_params["bidir_gate"]:
                p.zero_()
        config["ablated"] = ["coord", "bidir_gate"]
    if coord and not args.ablate:
        dev = baseline_dev.dev_expressions()
        sample = [g.head(8) for _, g in dev.groupby("image_id")][:50]
        log["coord_usage_ratio"] = coord_usage(runner, sample)
        log["coord_norm"] = coord_norms(model)
        print(f"coord usage ratio per layer: {log['coord_usage_ratio']}", flush=True)
    log["gates"] = gate_values(model)

    partial = CKPT_DIR / f"{tag}.eval_partial.json"
    records = evaluate_dev(runner, partial)
    summary = baseline_dev.summarize(records)
    out = {**config, "train": log, "summary": summary.to_dict(orient="records"), "records": records.to_dict(orient="records")}
    out_path.write_text(json.dumps(out))
    partial.unlink(missing_ok=True)
    print(baseline_dev.to_markdown(summary))


if __name__ == "__main__":
    main()
