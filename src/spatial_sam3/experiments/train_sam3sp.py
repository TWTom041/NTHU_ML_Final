"""SAM3-Sp training and dev evaluation.

Conditions (same data, steps, LoRA, and localization loss unless stated):
    control       LoRA on text (rank 1) + fusion (rank 9) encoders = SAM3-Sp
    coord         + coordinate-aware fusion                      see spatial_sam3.sam3sp
    bidir         + gated bidirectional text encoder, identity at init
    both          + coord + gated bidir
    bidir_hard    + causal mask replaced by full attention (not identity at init; negative result)
  Objective (control architecture, only the classification objective differs):
    exhaustive    SAM3-style "detect all": sigmoid focal loss, positives = queries matching ANY
                  instance of the referent's COCO category; box/mask loss on those instances
  Second attempt to make the additions useful:
    *_cf          + counterfactual hard negatives: for expressions with left/right/top/bottom-type
                  words (referent category with >= 2 instances), the swapped prompt gets an
                  unlikelihood term pushing the original referent's queries down
    *_staged      new parameters alone for the first third (LoRA frozen), then joint with the
                  LoRA learning rates divided by 3
  Data control (is the gain spatial-specific?):
    control_nonspatial  control trained only on expressions without a spatial relation
  Objective controls (what in the objective matters?):
    one_sigmoid   exhaustive's per-query sigmoid focal loss, but only the referent is a target:
                  separates "which instance is correct" from the softmax competition of control
    concept       SAM3's own task on the same images: prompt = COCO category name, targets = all its
                  instances (exhaustive, without expressions whose spatial words contradict the targets)
    control_all   control's softmax loss with all instances of the referent's category as correct
                  answers: completes the loss x target comparison (control, exhaustive, one_sigmoid)
  The same comparison with SAM3's own published loss (one-to-one matching, see training.sam3_loss):
    sam3loss_names  category names, all instances: SAM3's task and SAM3's loss
    sam3loss_all    expressions, all instances of the referent's category
    sam3loss_one    expressions, only the referent
    sam3loss_*_cls100  the same three with classification weight 100, the published recipe's other option

Training: all RefCOCO/+/g train-split expressions (spatial and non-spatial) in synthetic-pool
images; 3000 steps x <= 8 expressions of one image (identical sample sequence in every
condition); loss = classification (multi-positive referring, or exhaustive) + box/mask
localization loss on the matched queries (spatial_sam3.training); AdamW one-cycle, lr text
LoRA 3e-4, fusion LoRA 1e-3, new parameters (coord_proj, bidir gates) 1e-3; fp16 autocast +
GradScaler; vision backbone frozen. Resumable: training state every RESUME_EVERY steps and
evaluation progress every 200 images live under $ML_ROOT/ckpt/sam3sp/. A run whose result file
exists is refused; --skip-existing makes that a success, for loops over many runs.

    CPUS=8 MEM=48G TIME=150 scripts/gpu_slot uv run python -W ignore \
        -m spatial_sam3.experiments.train_sam3sp --cond coord
"""

import argparse
import json
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
from PIL import Image
from pycocotools.coco import COCO

from spatial_sam3 import sam3sp
from spatial_sam3.data import refcoco
from spatial_sam3.evaluation.dev import dev_expressions, summarize, to_markdown
from spatial_sam3.paths import DATA_ROOT, ML_ROOT, RESULTS_DIR
from spatial_sam3.sam3_runner import Sam3Runner
from spatial_sam3.training import (
    LOC_WEIGHTS,
    SAM3_WEIGHTS,
    category_targets,
    counterfactual_loss,
    counterfactual_rows,
    evaluate_dev,
    exhaustive_loss,
    localization_loss,
    referent_queries,
    referent_targets,
    referring_loss,
    sam3_loss,
    sample_step,
    target_ious,
    train_expressions,
)


@dataclass(frozen=True)
class Condition:
    coord: bool = False
    bidir: bool = False
    bidir_mode: str | None = None
    # referring | referring_all | exhaustive | one_sigmoid | sam3_all | sam3_one (SAM3's loss, all instances / the referent)
    objective: str = "referring"
    counterfactual: bool = False
    staged: bool = False
    # all | nonspatial (train expressions without a lexicon relation) | concept (category names)
    train_data: str = "all"
    sam3_cls_weight: float = SAM3_WEIGHTS["cls"]


CONDITIONS = {
    "control": Condition(),
    "coord": Condition(coord=True),
    "bidir": Condition(bidir=True, bidir_mode="gated"),
    "both": Condition(coord=True, bidir=True, bidir_mode="gated"),
    "bidir_hard": Condition(bidir=True, bidir_mode="hard"),
    "exhaustive": Condition(objective="exhaustive"),
    "control_cf": Condition(counterfactual=True),
    "coord_cf": Condition(coord=True, counterfactual=True),
    "bidir_cf": Condition(bidir=True, bidir_mode="gated", counterfactual=True),
    "coord_staged": Condition(coord=True, staged=True),
    "bidir_staged": Condition(bidir=True, bidir_mode="gated", staged=True),
    "control_nonspatial": Condition(train_data="nonspatial"),
    "one_sigmoid": Condition(objective="one_sigmoid"),
    "control_all": Condition(objective="referring_all"),
    "concept": Condition(objective="exhaustive", train_data="concept"),
    "sam3loss_names": Condition(objective="sam3_all", train_data="concept"),
    "sam3loss_all": Condition(objective="sam3_all"),
    "sam3loss_one": Condition(objective="sam3_one"),
    "sam3loss_one_cls100": Condition(objective="sam3_one", sam3_cls_weight=100.0),
    "sam3loss_all_cls100": Condition(objective="sam3_all", sam3_cls_weight=100.0),
    "sam3loss_names_cls100": Condition(objective="sam3_all", train_data="concept", sam3_cls_weight=100.0),
}
STEPS = 3000
LRS = {"text_lora": 3e-4, "fusion_lora": 1e-3, "coord": 1e-3, "bidir_gate": 1e-3}
NEW_PARAMS = ("coord", "bidir_gate")
STAGE1_FRACTION = 1 / 3
STAGE2_LORA_SCALE = 1 / 3
CF_WEIGHT = 1.0
LOSS = "multi"
SEED = 0  # default --seed; other seeds write to <cond>_s<seed>
RESUME_EVERY = 250
LOG_EVERY = 100
CKPT_DIR = ML_ROOT / "ckpt/sam3sp"


def phases(cond: Condition, steps: int, lrs: dict[str, float]) -> list[tuple[int, dict[str, float]]]:
    """(steps, lr per parameter group) per training phase; groups absent from a phase are frozen."""
    if not cond.staged:
        return [(steps, lrs)]
    first = int(steps * STAGE1_FRACTION)
    stage2 = {k: v * (STAGE2_LORA_SCALE if k.endswith("_lora") else 1.0) for k, v in lrs.items()}
    return [(first, {k: lrs[k] for k in NEW_PARAMS}), (steps - first, stage2)]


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


def train(runner: Sam3Runner, groups_params: dict, cond: Condition, steps: int, lrs: dict[str, float], name: str, seed: int) -> dict:
    model = runner.model
    plan = phases(cond, steps, lrs)
    ends = np.cumsum([n for n, _ in plan])
    trainable = {id(p) for ps in groups_params.values() for p in ps}
    names = [n for n, p in model.named_parameters() if id(p) in trainable]

    def make_optimizer(phase: int):
        phase_lrs = plan[phase][1]
        for k, ps in groups_params.items():
            for p in ps:
                p.requires_grad_(k in phase_lrs)
        param_groups = [{"params": ps, "lr": phase_lrs[k], "name": k} for k, ps in groups_params.items() if ps and k in phase_lrs]
        optimizer = torch.optim.AdamW(param_groups, weight_decay=0.0)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=[g["lr"] for g in param_groups], total_steps=plan[phase][0], pct_start=0.05
        )
        return optimizer, scheduler

    scaler = torch.amp.GradScaler()
    rng = np.random.default_rng(seed)
    expressions = train_expressions(spatial_only=False)
    if cond.train_data == "nonspatial":
        expressions = expressions[expressions["relation"].isna()]
    groups = [g for _, g in expressions.groupby("image_id")]
    print(f"train: {sum(len(g) for g in groups)} expressions in {len(groups)} images; phases {plan}", flush=True)
    coco = None
    if cond.objective in ("exhaustive", "sam3_all", "referring_all") or cond.counterfactual:
        coco = COCO(str(DATA_ROOT / "coco/annotations/instances_train2014.json"))

    resume = CKPT_DIR / f"{name}.resume.pt"
    log = {"curve": [], "first_step_grad_norms": None, "no_positive": 0, "nonfinite_loss": 0, "cf_prompts": 0, "cf_steps": 0}
    step0, phase, losses, parts, elapsed = 0, 0, [], [], 0.0
    optimizer, scheduler = make_optimizer(0)
    if resume.exists():
        st = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(st["state"], strict=False)
        phase = st["phase"]
        optimizer, scheduler = make_optimizer(phase)
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        scaler.load_state_dict(st["scaler"])
        rng.bit_generator.state = st["rng"]
        step0, losses, parts, elapsed, log = st["step"], st["losses"], st["parts"], st["elapsed"], st["log"]
        print(f"train: resumed at step {step0} (phase {phase})", flush=True)

    def save_resume(step: int) -> None:
        tmp = resume.with_suffix(".tmp")
        params = dict(model.named_parameters())
        torch.save(
            {"state": {n: params[n].detach().cpu() for n in names}, "phase": phase,
             "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
             "rng": rng.bit_generator.state, "step": step, "losses": losses, "parts": parts,
             "elapsed": elapsed + time.perf_counter() - start, "log": log},
            tmp,
        )
        tmp.replace(resume)

    start = time.perf_counter()
    model.eval()  # dropout off; trainable params still receive gradients
    for step in range(step0, steps):
        current = int(np.searchsorted(ends, step, side="right"))
        if current != phase:
            phase = current
            optimizer, scheduler = make_optimizer(phase)
            print(f"step {step}: phase {phase}, lr {plan[phase][1]}", flush=True)
        if step > step0 and step % RESUME_EVERY == 0:
            save_resume(step)
        rows = sample_step(groups, rng)
        if cond.train_data == "concept":
            rows = rows.drop_duplicates("category_id")
            rows = rows.assign(sentence=[coco.cats[int(c)]["name"] for c in rows["category_id"]])
        image = Image.open(refcoco.image_path(rows.iloc[0].file_name)).convert("RGB")
        features = runner.encode_image(image)
        with torch.enable_grad():
            g = runner.forward_grounding(features, list(rows["sentence"]))
            if cond.objective == "referring":
                cls = referring_loss(g.logits, referent_queries(g, rows), LOSS)
                loc, loc_parts = localization_loss(g, referent_targets(g, rows))
            elif cond.objective == "referring_all":
                targets = category_targets(g, rows, coco)
                best = torch.stack([ious.max(0).values for ious in target_ious(g, targets)])
                cls = referring_loss(g.logits, best, LOSS)
                loc, loc_parts = localization_loss(g, targets)
            elif cond.objective.startswith("sam3"):
                targets = referent_targets(g, rows) if cond.objective == "sam3_one" else category_targets(g, rows, coco)
                cls, loc, loc_parts = sam3_loss(g, targets, cond.sam3_cls_weight)
            else:
                targets = referent_targets(g, rows) if cond.objective == "one_sigmoid" else category_targets(g, rows, coco)
                cls = exhaustive_loss(g.logits, target_ious(g, targets))
                loc, loc_parts = localization_loss(g, targets)
            # Without positives (box IoU >= 0.5) the classification term is undefined; the
            # localization term (always includes the best-IoU query) still trains.
            loss = loc if cls is None else cls + loc
        log["no_positive"] += cls is None
        if not torch.isfinite(loss):
            log["nonfinite_loss"] += 1
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if log["first_step_grad_norms"] is None:
            # coord_proj and the gates start at zero, so they get a gradient iff the patched forward ran.
            log["first_step_grad_norms"] = {
                pg["name"]: float(sum(p.grad.float().norm() ** 2 for p in pg["params"] if p.grad is not None) ** 0.5)
                / scaler.get_scale()
                for pg in optimizer.param_groups
            }
            print(f"first-step grad norms: {log['first_step_grad_norms']}", flush=True)
        cf = None
        if cond.counterfactual:
            rows_cf = counterfactual_rows(rows, coco)
            if len(rows_cf):
                with torch.enable_grad():  # separate graph and backward: peak memory as without counterfactuals
                    cf = counterfactual_loss(runner.forward_grounding(features, list(rows_cf["sentence"])), rows_cf)
                if cf is not None:
                    scaler.scale(CF_WEIGHT * cf).backward()
                    log["cf_prompts"] += len(rows_cf)
                    log["cf_steps"] += 1
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        total = float(loss) + (CF_WEIGHT * float(cf) if cf is not None else 0.0)
        losses.append(total)
        parts.append({"cls": float(cls) if cls is not None else float("nan"),
                      "cf": float(cf) if cf is not None else float("nan"), **loc_parts})
        if step % LOG_EVERY == 0:
            recent = pd.DataFrame(parts[-LOG_EVERY:]).mean().to_dict()
            point = {"step": step, "loss": float(np.mean(losses[-LOG_EVERY:])), **recent,
                     "scale": scaler.get_scale(), "lr": [pg["lr"] for pg in optimizer.param_groups],
                     "coord_norm": coord_norms(model), "gates": gate_values(model)}
            log["curve"].append(point)
            print(f"step {step} loss {point['loss']:.4f} cls {recent['cls']:.4f} cf {recent['cf']:.4f} "
                  f"mask_dice {recent['mask_dice']:.4f} scale {point['scale']:.0f} no_positive {log['no_positive']} "
                  f"{elapsed + time.perf_counter() - start:.0f}s", flush=True)
    for ps in groups_params.values():
        for p in ps:
            p.requires_grad_(True)
    log["final_loss"] = float(np.mean(losses[-LOG_EVERY:]))
    log["train_seconds"] = elapsed + time.perf_counter() - start
    return log


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cond", choices=sorted(CONDITIONS), required=True)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--seed", type=int, default=SEED, help="LoRA init and sample sequence")
    parser.add_argument("--lr-scale", type=float, default=1.0,
                        help="multiplies every learning rate; other than 1 writes to <cond>_lr<scale>")
    parser.add_argument("--ablate", action="store_true",
                        help="evaluate a trained condition with its new parameters (coord_proj, bidir gates) zeroed, "
                             "i.e. the trained LoRA alone: does the trained model use the redesign?")
    parser.add_argument("--skip-existing", action="store_true",
                        help="if the result file exists, exit successfully instead of with an error")
    args = parser.parse_args()
    lrs = {k: v * args.lr_scale for k, v in LRS.items()}
    run = args.cond if args.lr_scale == 1 else f"{args.cond}_lr{args.lr_scale:g}"
    if args.seed != SEED:
        run += f"_s{args.seed}"
    tag = f"{run}_ablated" if args.ablate else run
    out_path = RESULTS_DIR / f"sam3sp_{tag}.json"
    if out_path.exists():
        if not args.skip_existing:
            raise SystemExit(f"error: {out_path} exists, nothing was trained. Move or delete it to run this condition again, "
                             "or pass --skip-existing.")
        print(f"skipped: {out_path} exists")
        return

    torch.manual_seed(args.seed)
    runner = Sam3Runner(amp_dtype=torch.float16)
    model = runner.model
    cond = CONDITIONS[args.cond]
    groups_params = sam3sp.build(model, coord=cond.coord, bidir=cond.bidir, bidir_mode=cond.bidir_mode)
    sizes = {k: sum(p.numel() for p in ps) for k, ps in groups_params.items()}
    config = {"cond": args.cond, **asdict(cond), "lora": True,
              "text_lora_rank": sam3sp.TEXT_LORA_RANK, "fusion_lora_rank": sam3sp.FUSION_LORA_RANK,
              "steps": args.steps, "lrs": lrs, "phases": phases(cond, args.steps, lrs), "loss": LOSS,
              "loc_weights": LOC_WEIGHTS, "cf_weight": CF_WEIGHT if cond.counterfactual else None, "seed": args.seed,
              "trainable_params": sizes}
    print(f"config: {config}", flush=True)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    final = CKPT_DIR / f"{run}.pt"
    if final.exists():
        ckpt = torch.load(final, map_location="cpu")
        model.load_state_dict(ckpt["state"], strict=False)
        log = ckpt["config"]["train"]
        print(f"loaded trained state from {final}", flush=True)
    else:
        assert not args.ablate, f"--ablate needs a trained checkpoint {final}"
        log = train(runner, groups_params, cond, args.steps, lrs, run, args.seed)
        sam3sp.save(model, final, {**config, "train": log})
        (CKPT_DIR / f"{run}.resume.pt").unlink(missing_ok=True)

    if args.ablate:
        with torch.no_grad():
            for p in groups_params["coord"] + groups_params["bidir_gate"]:
                p.zero_()
        config["ablated"] = list(NEW_PARAMS)
    if cond.coord and not args.ablate:
        dev = dev_expressions()
        sample = [g.head(8) for _, g in dev.groupby("image_id")][:50]
        log["coord_usage_ratio"] = coord_usage(runner, sample)
        log["coord_norm"] = coord_norms(model)
        print(f"coord usage ratio per layer: {log['coord_usage_ratio']}", flush=True)
    log["gates"] = gate_values(model)

    partial = CKPT_DIR / f"{tag}.eval_partial.json"
    records = evaluate_dev(runner, partial)
    summary = summarize(records)
    out = {**config, "train": log, "summary": summary.to_dict(orient="records"), "records": records.to_dict(orient="records")}
    out_path.write_text(json.dumps(out))
    partial.unlink(missing_ok=True)
    print(to_markdown(summary))


if __name__ == "__main__":
    main()
