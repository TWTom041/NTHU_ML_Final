"""Laya-text-ft stage 2: P(true) per dev candidate from geometry only (all candidates of an expression in one
forward pass). Writes $ML_ROOT/lv/dev/scores_text-<run>_fp16.jsonl in lv_score.py's schema (per candidate
`seconds` = the expression's forward time / number of candidates; `expr_seconds` per line). Resumable; the
first WARMUP expressions are flagged and excluded from latency. `--run` omitted: zero-shot checkpoint
(tag `text-zs`).

    CPUS=8 MEM=32G TIME=60 scripts/gpu_slot reranker/run.sh python -W ignore reranker/laya_text_score.py --run text-60m
"""

import argparse
import json

import torch

from laya_text_common import load_agent, record_geometry, score_set
from lv_common import LV_DIR, read_jsonl

WARMUP = 3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    args = ap.parse_args()
    tag = f"text-{args.run}" if args.run else "text-zs"
    out_path = LV_DIR / f"scores_{tag}_fp16.jsonl"
    records = read_jsonl(LV_DIR / "candidates.jsonl")
    done = {(r["dataset"], r["sent_id"]) for r in read_jsonl(out_path)}
    todo = [r for r in records if r["candidates"] and (r["dataset"], r["sent_id"]) not in done]
    print(f"{len(records)} expressions, {len(todo)} to score ({tag})", flush=True)
    if not todo:
        return
    agent = load_agent(run=args.run)
    gpu = torch.cuda.get_device_name()
    with open(out_path, "a") as f:
        for n, r in enumerate(todo):
            cands, aspect = record_geometry(r)
            p, m, dt, truncated = score_set(agent, cands, aspect, r["sentence"])
            scores = [{"k": c["k"], "p_true": pk, "margin": mk, "seconds": dt / len(cands), "warmup": n < WARMUP,
                       "truncated": truncated} for c, pk, mk in zip(r["candidates"], p, m)]
            f.write(json.dumps({"dataset": r["dataset"], "sent_id": r["sent_id"], "gpu": gpu, "expr_seconds": dt,
                                "scores": scores}) + "\n")
            if n % 500 == 0:
                print(f"{n} / {len(todo)}", flush=True)


if __name__ == "__main__":
    main()
