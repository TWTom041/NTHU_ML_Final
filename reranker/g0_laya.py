"""G0 (SPEC 5.1): Laya Vision fp16 (autocast over fp32 weights) vs fp32 on 50 dev candidate sets.

50 stage-1 expressions with >= 2 candidates (seed 0), both rendering/prompt variants. Decision =
argmax-P(true) candidate (ties broken by the raw logit margin). Expectation: decision agreement
>= 98%. Writes results/g0_laya.json.

    CPUS=8 MEM=32G TIME=30 scripts/gpu_slot reranker/run.sh python -W ignore reranker/g0_laya.py
"""

import json
import random
import statistics

import numpy as np
import torch
from PIL import Image

import laya
import transformers
from lv_common import (CHECKPOINT, LAYA_COMMIT, LV_DIR, QUESTION, RESULTS_DIR, REVISION, VARIANTS, load_agent, p_true,
                       read_jsonl)

N = 50
SEED = 0
OUT = RESULTS_DIR / "g0_laya.json"


def main() -> None:
    records = [r for r in read_jsonl(LV_DIR / "candidates.jsonl") if len(r["candidates"]) >= 2]
    sample = random.Random(SEED).sample(records, N)
    agent = load_agent()
    # warm both paths before timing
    warm = Image.open(LV_DIR / sample[0]["candidates"][0]["render"]["dim"]).convert("RGB")
    for amp in ("fp32", "fp16"):
        for _ in range(3):
            p_true(agent, warm, "dim", sample[0]["sentence"], amp)

    out = {"checkpoint": CHECKPOINT, "revision": REVISION, "gpu": torch.cuda.get_device_name(),
           "torch": torch.__version__, "transformers": transformers.__version__,
           "laya": laya.__version__, "laya_commit": LAYA_COMMIT, "n_sets": N, "seed": SEED,
           "fp16": "torch.autocast(float16) over fp32 weights", "variants": {}}
    for variant in VARIANTS:
        sets = []
        for r in sample:
            res = {amp: [] for amp in ("fp32", "fp16")}
            for c in r["candidates"]:
                image = Image.open(LV_DIR / c["render"][variant]).convert("RGB")
                for amp in ("fp32", "fp16"):
                    res[amp].append(p_true(agent, image, variant, r["sentence"], amp))
            pick = {amp: int(np.lexsort(([m for _, m, _, _ in v], [p for p, _, _, _ in v]))[-1]) for amp, v in res.items()}
            sets.append({
                "dataset": r["dataset"], "sent_id": r["sent_id"], "n_candidates": len(r["candidates"]),
                "p_true_fp32": [p for p, _, _, _ in res["fp32"]], "p_true_fp16": [p for p, _, _, _ in res["fp16"]],
                "margin_fp32": [m for _, m, _, _ in res["fp32"]], "margin_fp16": [m for _, m, _, _ in res["fp16"]],
                "sec_fp32": [s for _, _, s, _ in res["fp32"]], "sec_fp16": [s for _, _, s, _ in res["fp16"]],
                "pick_fp32": pick["fp32"], "pick_fp16": pick["fp16"],
            })
        dp = [abs(a - b) for s in sets for a, b in zip(s["p_true_fp32"], s["p_true_fp16"])]
        dm = [abs(a - b) for s in sets for a, b in zip(s["margin_fp32"], s["margin_fp16"])]
        out["variants"][variant] = {
            "question": QUESTION[variant],
            "n_candidates": len(dp),
            "decision_agreement": float(np.mean([s["pick_fp32"] == s["pick_fp16"] for s in sets])),
            "mean_abs_p_true_diff": float(np.mean(dp)),
            "max_abs_p_true_diff": float(np.max(dp)),
            "mean_abs_margin_diff": float(np.mean(dm)),
            "max_abs_margin_diff": float(np.max(dm)),
            "median_sec_per_candidate_fp32": statistics.median(x for s in sets for x in s["sec_fp32"]),
            "median_sec_per_candidate_fp16": statistics.median(x for s in sets for x in s["sec_fp16"]),
            "sets": sets,
        }
        summary = {k: v for k, v in out["variants"][variant].items() if k != "sets"}
        print(variant, json.dumps(summary, indent=1), flush=True)
    out["decision_agreement_min"] = min(v["decision_agreement"] for v in out["variants"].values())
    out["pass"] = out["decision_agreement_min"] >= 0.98
    OUT.write_text(json.dumps(out, indent=1))
    print("pass" if out["pass"] else "FAIL", out["decision_agreement_min"])


if __name__ == "__main__":
    main()
