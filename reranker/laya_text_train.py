"""Laya-text-ft: fine-tune text-only Laya (convaiinnovations/laya, English) on candidate geometry (SPEC M5).

Same training candidates, labels (IoU >= 0.5 -> true) and held-out split (`lv_train.SEED`,
`HOLDOUT_IMAGES` images) as LV-ft; one `noul` example per candidate whose state is the JSON geometry of
ALL candidates of the expression (laya_text_common.state_for), no pixels.

Objective: laya's RLCD loss (`laya.vlm_train.vlm_loss`, the text notebooks' proper-scoring-rule policy
gradient + soft cross-entropy) on laya's text `DecisionModel`, sequences from `laya.common.build_sequence`
with the two noul options shuffled per example (as laya's samplers do). The laya-vision package ships only
the text runtime, not its trainer, so the loop is the LV-ft one: fp16 autocast over fp32 master weights +
GradScaler (V100, no bf16), AdamW wd 0.01, linear warmup then cosine to 10% on wall-clock progress, grad clip
1.0, everything trainable (ModernBERT-large + head). Calibration: `fit_temperatures_from` on the held-out
logits; the noul temperature (and its `noul:2` bucket, which the runtime prefers) is replaced.
Resumable (state.pt every SAVE_MINUTES); a finished run (laya_text_ft.json) is skipped.

    CPUS=8 MEM=48G TIME=120 scripts/gpu_slot reranker/run.sh python -W ignore reranker/laya_text_train.py \
        --run text-60m --minutes 60
"""

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from laya.common import QTYPES, build_sequence, collate_items, temp_bucket
from laya.vlm_train import fit_temperatures_from, metrics_from, vlm_loss
from laya_text_common import (CKPT_DIR, MAX_LEN, STATE_FORMATS, checkpoint_dir, load_agent, question, record_geometry,
                              state_for)
from lv_common import RESULTS_DIR, TRAIN_DIR, read_jsonl
from lv_train import HOLDOUT_IMAGES, SAVE_MINUTES, SEED, ranking

NOUL = QTYPES["noul"]


def examples_from(records: list[dict], fmt: str) -> list[dict]:
    out = []
    for r in records:
        cands, aspect = record_geometry(r)
        for c in r["candidates"]:
            y = int(c["iou"] >= 0.5)
            out.append({"state": state_for(cands, c["k"], aspect, fmt), "q": question(c["k"], r["sentence"]),
                        "target": [1.0 - y, float(y)], "label": y, "dataset": r["relation"],
                        "expr": f"{r['dataset']}_{r['sent_id']}"})
    return out


class Items(torch.utils.data.Dataset):
    """Tokenized examples; `shuffle` permutes the two noul options (target permuted to marker order)."""

    def __init__(self, agent, examples, shuffle: bool, seed: int = 0):
        self.tok, self.examples, self.shuffle, self.seed = agent.tok, examples, shuffle, seed
        self.head_max_len = agent.cfg.get("head_max_len", 192)
        self.epoch = 0

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        from laya.agent import Agent

        ex = self.examples[i]
        order = [0, 1]
        if self.shuffle and random.Random(hash((self.seed, self.epoch, i))).random() < 0.5:
            order = [1, 0]
        ids, markers = build_sequence(self.tok, ex["state"], Agent._to_internal(ex["q"]), MAX_LEN, self.head_max_len,
                                      option_order=order)
        return {"ids": ids, "markers": markers, "qtype": NOUL, "target": [ex["target"][j] for j in order],
                "order": order, "index": i}


def collate(items, pad_id):
    b = collate_items([items], pad_id)
    b["order"] = [it["order"] for it in items]
    b["index"] = [it["index"] for it in items]
    return b


def forward(model, b, device):
    return model(*(b[k].to(device) for k in ("input_ids", "attention_mask", "marker_pos", "marker_mask", "qtype")))


@torch.no_grad()
def collect(agent, examples, batch_size, workers) -> list[dict]:
    agent.model.eval()
    loader = torch.utils.data.DataLoader(Items(agent, examples, shuffle=False), batch_size=batch_size,
                                         num_workers=workers, collate_fn=lambda x: collate(x, agent.tok.pad_token_id))
    logits = {}
    for b in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            z, _ = forward(agent.model, b, agent.device)
        z = z.float().cpu()
        for r, i in enumerate(b["index"]):
            logits[i] = z[r, :2]
    return [{"logits": logits[i], "target": torch.tensor(ex["target"]), "qtype": NOUL, "label": ex["label"],
             "dataset": ex["dataset"], "expr": ex["expr"]} for i, ex in enumerate(examples)]


def validate(agent, examples, args) -> dict:
    recs = collect(agent, examples, args.eval_batch_size, args.workers)
    fitted = fit_temperatures_from(recs)[NOUL]
    t = list(agent.temperature)
    t_ckpt = t[:NOUL] + [agent.temperature_by_options.get(temp_bucket(NOUL, 2), t[NOUL])]
    return {"ranking": ranking(recs), "noul_temperature_fitted": fitted, "metrics_checkpoint_T": metrics_from(recs, t_ckpt),
            "metrics_fitted_T": metrics_from(recs, [1.0, 1.0, fitted])}


def save(agent, src: Path, out: Path, temperature: float) -> None:
    """Upstream checkpoint layout (rl_agent_config.json, tokenizer/, encoder/, model.safetensors)."""
    out.mkdir(parents=True, exist_ok=True)
    for sub in ("tokenizer", "encoder"):
        shutil.copytree(src / sub, out / sub, dirs_exist_ok=True)
    cfg = dict(agent.cfg)
    cfg["temperature"] = list(cfg["temperature"])
    cfg["temperature"][NOUL] = temperature
    cfg["temperature_by_options"] = dict(cfg.get("temperature_by_options", {}), **{temp_bucket(NOUL, 2): temperature})
    cfg["max_len"] = MAX_LEN
    cfg["state_format"] = agent.state_format
    (out / "rl_agent_config.json").write_text(json.dumps(cfg, indent=2))
    save_file({k: v.detach().cpu().contiguous() for k, v in agent.model.state_dict().items()}, str(out / "model.safetensors"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--minutes", type=float, default=60.0, help="training wall-clock budget (across resumes)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--eval-batch-size", type=int, default=64)
    ap.add_argument("--lr-head", type=float, default=1e-4)
    ap.add_argument("--lr-backbone", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--state-format", choices=STATE_FORMATS, default="v2")
    args = ap.parse_args()

    run_dir = CKPT_DIR / args.run
    if (run_dir / "laya_text_ft.json").exists():
        print(f"{run_dir}/laya_text_ft.json exists (finished run); nothing to do")
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    records = [r for r in read_jsonl(TRAIN_DIR / "candidates.jsonl")]
    images = sorted({r["image_id"] for r in records})
    holdout = set(random.Random(SEED).sample(images, HOLDOUT_IMAGES))  # identical to lv_train's split
    train_ex = examples_from([r for r in records if r["image_id"] not in holdout], args.state_format)
    val_ex = examples_from([r for r in records if r["image_id"] in holdout], args.state_format)
    pos = float(np.mean([e["label"] for e in train_ex]))
    print(f"{len(train_ex)} training candidates ({pos:.3f} positive), {len(val_ex)} held-out", flush=True)

    agent = load_agent(state_format=args.state_format)
    src = checkpoint_dir()  # zero-shot checkpoint layout copied into the fine-tuned run
    model, device = agent.model, agent.device
    state_path = run_dir / "state.pt"
    resume = torch.load(state_path, map_location="cpu", weights_only=False) if state_path.exists() else None
    info = resume["info"] if resume else {"args": vars(args), "n_train": len(train_ex), "n_val": len(val_ex),
                                          "train_positive_rate": pos, "checkpoint": str(src)}
    if "val_before" not in info:
        info["val_before"] = validate(agent, val_ex, args)
        print("before:", json.dumps(info["val_before"]["ranking"]), flush=True)

    for p in model.parameters():
        p.requires_grad = True
    enc = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    head = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    groups = [{"params": head, "lr": args.lr_head}, {"params": enc, "lr": args.lr_backbone}]
    base_lrs = [g["lr"] for g in groups]
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")
    step, losses, elapsed, skipped, margins = 0, [], 0.0, 0, []
    if resume:
        model.load_state_dict(resume["model"])
        opt.load_state_dict(resume["opt"])
        scaler.load_state_dict(resume["scaler"])
        step, losses, elapsed, skipped = resume["step"], resume["losses"], resume["elapsed_s"], resume["skipped"]
        print(f"resuming at step {step}, {elapsed / 60:.1f} min spent", flush=True)
    del resume
    torch.manual_seed(SEED + step)
    data = Items(agent, train_ex, shuffle=True, seed=SEED + step)
    sampler = torch.utils.data.RandomSampler(data, replacement=True, num_samples=10**8,
                                             generator=torch.Generator().manual_seed(SEED + step))
    loader = torch.utils.data.DataLoader(data, batch_size=args.batch_size, sampler=sampler, num_workers=args.workers,
                                         collate_fn=lambda x: collate(x, agent.tok.pad_token_id), pin_memory=True,
                                         prefetch_factor=4, persistent_workers=True)
    n_train = sum(p.numel() for p in model.parameters())
    print(f"training {n_train} params, batch {args.batch_size}, fp16 autocast + GradScaler", flush=True)

    def save_state():
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "step": step,
                    "losses": losses, "elapsed_s": elapsed, "skipped": skipped, "info": info}, str(state_path) + ".tmp")
        (run_dir / "state.pt.tmp").rename(state_path)

    budget = args.minutes * 60
    model.train()
    t_start, t_saved = time.time() - elapsed, time.time()
    for b in loader:
        elapsed = time.time() - t_start
        progress = elapsed / budget
        if progress >= 1.0:
            break
        f = min(1.0, (step + 1) / args.warmup) * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))
        for g, lr in zip(groups, base_lrs):
            g["lr"] = lr * f
        target = b["target"].to(device)
        with torch.autocast("cuda", dtype=torch.float16):
            logits, act = forward(model, b, device)
        loss, reward = vlm_loss(logits, target, b["qtype"].to(device), b["marker_mask"].to(device))
        loss = loss + 0.0 * act.float().sum()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scale = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        skipped += int(scaler.get_scale() < scale)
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

    info["val_after"] = validate(agent, val_ex, args)
    temp = info["val_after"]["noul_temperature_fitted"]
    info["temperature_noul"] = temp
    print("after:", json.dumps(info["val_after"]["ranking"]), flush=True)
    save(agent, src, run_dir / "final", temp)
    (run_dir / "laya_text_ft.json").write_text(json.dumps(info, indent=1))
    (RESULTS_DIR / f"laya_text_ft_train_{args.run}.json").write_text(json.dumps(info, indent=1))
    state_path.unlink()


if __name__ == "__main__":
    main()
