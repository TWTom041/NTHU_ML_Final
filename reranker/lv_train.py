"""LV-ft: fine-tune Laya Vision on SAM3 candidates of RefCOCO/+/g train expressions (SPEC M3).

Data: $ML_ROOT/lv/train/candidates.jsonl (stage 1, `lv_candidates --split train`: train-split
spatial expressions in synth_pool images only). One `noul` example per candidate rendering, with the
same question as at inference (lv_common.QUESTION); label true iff the candidate's IoU with the GT
referent is >= 0.5. `HOLDOUT_IMAGES` images (seed 0) are held out for temperature fitting and
validation; dev is never read here.

Objective, sampler and freezing are laya's own: `laya.vlm_train.vlm_loss` (RLCD: proper-scoring-rule
policy gradient over noisy logits + soft cross-entropy), `ItemStream` (shuffled options),
`set_trainable`. `laya.vlm_train.train` and `collect_logits` hard-code bf16 autocast, which V100
lacks, so this loop re-implements them with fp16 autocast over fp32 master weights and a GradScaler;
otherwise as laya: AdamW (wd 0.01), linear warmup then cosine to 10% on wall-clock progress, grad
clip 1.0. Calibration: `fit_temperatures_from` on held-out logits (only the `noul` temperature is
replaced). Resumable: state.pt every SAVE_MINUTES; a finished run (final/) is skipped.

    CPUS=8 MEM=48G TIME=200 scripts/gpu_slot reranker/run.sh python -W ignore reranker/lv_train.py \
        --run dim-full --variant dim --minutes 150
"""

import argparse
import functools
import json
import math
import random
import time

import numpy as np
import torch

from laya.common import QTYPES
from laya.vlm import VLMAgent, set_trainable
from laya.vlm_train import (ItemStream, _collate_eval, _collate_train, _EvalItems, _forward, _single_thread_worker,
                            _to, fit_temperatures_from, metrics_from, vlm_loss)
from lv_common import CKPT_DIR, RESULTS_DIR, TRAIN_DIR, VARIANTS, fp32_readout, load_agent, question, read_jsonl

SEED = 0
HOLDOUT_IMAGES = 500
SAVE_MINUTES = 15
NOUL = QTYPES["noul"]


def examples_from(records: list[dict], variant: str) -> list[dict]:
    out = []
    for r in records:
        q = VLMAgent._to_internal(question(variant, r["sentence"]))
        for c in r["candidates"]:
            y = int(c["iou"] >= 0.5)
            out.append({"state": {"image": str(TRAIN_DIR / c["render"][variant])}, "q": q, "target": [1.0 - y, float(y)],
                        "label": y, "dataset": r["relation"], "id": f"{r['dataset']}_{r['sent_id']}_{c['k']}",
                        "expr": f"{r['dataset']}_{r['sent_id']}"})
    return out


@torch.no_grad()
def collect(model, processor, examples: list[dict], batch_size: int, num_workers: int) -> list[dict]:
    """`laya.vlm_train.collect_logits` (identity option order) under fp16 autocast."""
    model.eval()
    device = next(model.parameters()).device
    loader = torch.utils.data.DataLoader(
        _EvalItems(processor, examples, [(i, [0, 1]) for i in range(len(examples))]), batch_size=batch_size,
        num_workers=num_workers, collate_fn=functools.partial(_collate_eval, pad_id=processor.tokenizer.pad_token_id),
        worker_init_fn=_single_thread_worker)
    logits = {}
    for batch in loader:
        b = _to(batch, device, model.encoder.dtype)
        with torch.autocast("cuda", dtype=torch.float16):
            z, _ = _forward(model, b)
        z = z.float().cpu()
        for r, i in enumerate(batch["index"]):
            logits[i] = z[r, :2]
    return [{"logits": logits[i], "target": torch.tensor(ex["target"]), "qtype": NOUL, "label": ex["label"],
             "dataset": ex["dataset"], "expr": ex["expr"]} for i, ex in enumerate(examples)]


def ranking(records: list[dict]) -> dict:
    """Within-expression pairwise AUC and argmax selection accuracy (expressions with a positive)."""
    by = {}
    for r in records:
        by.setdefault(r["expr"], []).append((float(r["logits"][1] - r["logits"][0]), r["label"], r["dataset"]))
    out = {}
    for rel in ("all", "absolute", "ordinal", "relative"):
        wins = pairs = hit = n = 0
        for rows in by.values():
            if rel != "all" and rows[0][2] != rel:
                continue
            m = np.array([x[0] for x in rows])
            y = np.array([x[1] for x in rows])
            if y.any():
                n += 1
                hit += int(y[m.argmax()])
            pos, neg = m[y == 1], m[y == 0]
            wins += float((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum())
            pairs += len(pos) * len(neg)
        out[rel] = {"pairwise_auc": wins / pairs if pairs else float("nan"), "selection_acc": hit / n if n else float("nan"),
                    "n_expressions_with_positive": n}
    return out


def validate(model, processor, examples, temps, args) -> dict:
    recs = collect(model, processor, examples, args.eval_batch_size, args.workers)
    fitted = fit_temperatures_from(recs)[NOUL]
    t = [1.0, 1.0, 1.0]
    out = {"ranking": ranking(recs), "noul_temperature_fitted": fitted,
           "metrics_checkpoint_T": metrics_from(recs, temps), "metrics_fitted_T": metrics_from(recs, t[:NOUL] + [fitted])}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--variant", choices=VARIANTS, default="dim")
    ap.add_argument("--minutes", type=float, default=150.0, help="training wall-clock budget (across resumes)")
    ap.add_argument("--freeze", choices=("head", "last_n", "full"), default="full")
    ap.add_argument("--n-last", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--eval-batch-size", type=int, default=32)
    ap.add_argument("--lr-head", type=float, default=1e-4)
    ap.add_argument("--lr-backbone", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--fp32-readout", action="store_true",
                    help="decision head outside fp16 autocast (fix for fp16 overflow / saturation in the head)")
    args = ap.parse_args()

    run_dir = CKPT_DIR / args.run
    if (run_dir / "lv_ft.json").exists():
        print(f"{run_dir}/lv_ft.json exists (finished run); nothing to do")
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    records = read_jsonl(TRAIN_DIR / "candidates.jsonl")
    images = sorted({r["image_id"] for r in records})
    holdout = set(random.Random(SEED).sample(images, HOLDOUT_IMAGES))
    train_ex = examples_from([r for r in records if r["image_id"] not in holdout], args.variant)
    val_ex = examples_from([r for r in records if r["image_id"] in holdout], args.variant)
    pos = np.mean([e["label"] for e in train_ex])
    print(f"{len(train_ex)} training candidates ({pos:.3f} positive), {len(val_ex)} held-out", flush=True)

    agent = load_agent()
    model, processor = agent.model, agent.processor
    if args.fp32_readout:
        fp32_readout(model)
    device = next(model.parameters()).device
    state_path = run_dir / "state.pt"
    resume = torch.load(state_path, map_location="cpu", weights_only=False) if state_path.exists() else None
    info = resume["info"] if resume else {"args": vars(args), "n_train": len(train_ex), "n_val": len(val_ex),
                                          "train_positive_rate": float(pos)}
    if "val_before" not in info:
        info["val_before"] = validate(model, processor, val_ex, agent.temperature, args)
        print("before:", json.dumps(info["val_before"]["ranking"]), flush=True)

    n_train = set_trainable(model, args.freeze, n_last=args.n_last)
    enc = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("encoder.")]
    head = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("encoder.")]
    groups = [{"params": head, "lr": args.lr_head}] + ([{"params": enc, "lr": args.lr_backbone}] if enc else [])
    base_lrs = [g["lr"] for g in groups]
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")
    step, losses, elapsed, skipped, margins = 0, [], 0.0, 0, []
    if resume:
        model.load_state_dict(resume["model"])
        opt.load_state_dict(resume["opt"])
        scaler.load_state_dict(resume["scaler"])
        step, losses, elapsed, skipped = resume["step"], resume["losses"], resume["elapsed_s"], resume.get("skipped", 0)
        print(f"resuming at step {step}, {elapsed / 60:.1f} min spent", flush=True)
    del resume
    torch.manual_seed(SEED + step)
    stream = ItemStream(processor, train_ex, seed=SEED + step, balance_key="dataset", size_alpha=1.0)
    loader = torch.utils.data.DataLoader(
        stream, batch_size=args.batch_size, num_workers=args.workers,
        collate_fn=functools.partial(_collate_train, pad_id=processor.tokenizer.pad_token_id), pin_memory=True,
        persistent_workers=True, worker_init_fn=_single_thread_worker, prefetch_factor=4)
    print(f"training {n_train} params (freeze={args.freeze}), batch {args.batch_size}, fp16 autocast + GradScaler", flush=True)

    def save_state():
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "step": step,
                    "losses": losses, "elapsed_s": elapsed, "skipped": skipped, "info": info}, str(state_path) + ".tmp")
        (run_dir / "state.pt.tmp").rename(state_path)

    budget = args.minutes * 60
    model.train()
    t_start, t_saved = time.time() - elapsed, time.time()
    for batch in loader:
        elapsed = time.time() - t_start
        progress = elapsed / budget
        if progress >= 1.0:
            break
        f = min(1.0, (step + 1) / args.warmup) * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))
        for g, lr in zip(groups, base_lrs):
            g["lr"] = lr * f
        b = _to(batch, device, model.encoder.dtype)
        with torch.autocast("cuda", dtype=torch.float16):
            logits, act = _forward(model, b)
        loss, reward = vlm_loss(logits, b["target"], b["qtype"], b["marker_mask"])
        loss = loss + 0.0 * act.float().sum()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
        scale = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        skipped += int(scaler.get_scale() < scale)  # the scale drops exactly when inf/NaN grads skip the step
        losses.append(float(loss))
        margins.append(float((logits[:, 1] - logits[:, 0]).detach().abs().float().mean()))
        step += 1
        if step % 200 == 0:
            print(f"step {step} | {elapsed / 60:.1f} min | loss {np.mean(losses[-200:]):.4f} | reward {float(reward):.3f} | "
                  f"lr {groups[0]['lr']:.2e} | scale {scaler.get_scale():.0f} | skipped {skipped} | "
                  f"|margin| {np.mean(margins[-200:]):.2f} | {step * args.batch_size / max(elapsed, 1):.1f} ex/s", flush=True)
        if time.time() - t_saved > SAVE_MINUTES * 60:
            save_state()
            t_saved = time.time()
    model.eval()
    info.update(steps=step, train_minutes=elapsed / 60, examples_seen=step * args.batch_size,
                passes=step * args.batch_size / len(train_ex), final_loss_avg200=float(np.mean(losses[-200:])),
                skipped_steps=skipped)
    save_state()

    info["val_after"] = validate(model, processor, val_ex, agent.temperature, args)
    temps = list(agent.temperature)
    temps[NOUL] = info["val_after"]["noul_temperature_fitted"]
    agent.temperature = temps
    info["temperature"] = temps
    info["variant"] = args.variant
    print("after:", json.dumps(info["val_after"]["ranking"]), flush=True)
    agent.save(str(run_dir / "final"))
    (run_dir / "lv_ft.json").write_text(json.dumps(info, indent=1))
    (RESULTS_DIR / f"lv_ft_train_{args.run}.json").write_text(json.dumps(info, indent=1))
    state_path.unlink()


if __name__ == "__main__":
    main()
