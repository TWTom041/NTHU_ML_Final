"""LV stage 2 (Laya Vision env): one `noul` question per SAM3 candidate rendering.

Reads $ML_ROOT/lv/dev/candidates.jsonl (stage 1, spatial_sam3.experiments.lv_candidates) and
appends one line per expression to $ML_ROOT/lv/dev/scores_<variant>_<amp>.jsonl (LV-zs) or
scores_ft-<run>_<amp>.jsonl (LV-ft run `--run`, whose variant comes from its lv_ft.json) with each
candidate's P(true), raw logit margin, and predict() latency. Resumable: expressions already in
the output are skipped. The first WARMUP calls of a run are flagged and excluded from latency.

    CPUS=8 MEM=32G TIME=90 scripts/gpu_slot reranker/run.sh python -W ignore reranker/lv_score.py \
        --variant dim --subset
"""

import argparse
import json

import torch
from PIL import Image

from lv_common import CKPT_DIR, LV_DIR, VARIANTS, load_agent, p_true, read_jsonl

WARMUP = 3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=VARIANTS)
    ap.add_argument("--run", help="LV-ft run name (reranker/lv_train.py); default: zero-shot checkpoint")
    ap.add_argument("--amp", choices=("fp16", "fp32"), default="fp16")
    ap.add_argument("--subset", action="store_true", help="only the 300-expression variant-selection subset")
    args = ap.parse_args()
    if args.run:
        args.variant = json.loads((CKPT_DIR / args.run / "lv_ft.json").read_text())["variant"]
    elif args.variant is None:
        ap.error("--variant or --run is required")

    records = read_jsonl(LV_DIR / "candidates.jsonl")
    if args.subset:
        records = [r for r in records if r["subset"]]
    tag = f"ft-{args.run}" if args.run else args.variant
    out_path = LV_DIR / f"scores_{tag}_{args.amp}.jsonl"
    done = {(r["dataset"], r["sent_id"]) for r in read_jsonl(out_path)}
    todo = [r for r in records if r["candidates"] and (r["dataset"], r["sent_id"]) not in done]
    print(f"{len(records)} expressions, {len(todo)} to score ({tag}, {args.variant}, {args.amp})", flush=True)
    if not todo:
        return
    agent = load_agent(run=args.run)
    gpu = torch.cuda.get_device_name()
    print(gpu, flush=True)
    calls = 0
    with open(out_path, "a") as f:
        for n, r in enumerate(todo):
            scored = []
            for c in r["candidates"]:
                image = Image.open(LV_DIR / c["render"][args.variant]).convert("RGB")
                p, margin, dt, truncated = p_true(agent, image, args.variant, r["sentence"], args.amp)
                scored.append({"k": c["k"], "p_true": p, "margin": margin, "seconds": dt,
                               "warmup": calls < WARMUP, "truncated": truncated})
                calls += 1
            f.write(json.dumps({"dataset": r["dataset"], "sent_id": r["sent_id"], "gpu": gpu, "scores": scored}) + "\n")
            f.flush()
            if n % 200 == 0:
                print(f"{n} / {len(todo)}", flush=True)


if __name__ == "__main__":
    main()
