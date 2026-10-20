"""Laya Vision (thaitea/laya-vision) loading and per-candidate `noul` scoring.

V100 has no bf16: the checkpoint is fp32 (`vlm_agent_config.json` dtype "fp32"); fp16 runs
as torch.autocast(float16) over the fp32 weights, like SAM3 (results/g0_laya.json).
LV-ft checkpoints (reranker/lv_train.py) live under `CKPT_DIR/<run>/final`.
"""

import json
import os
import time
from contextlib import nullcontext
from pathlib import Path

import torch

CHECKPOINT = "thaitea/laya-vision"
REVISION = "f2fe3c12cb6d04c59d8a190250bf3fb40fc828dc"  # Hub commit, 2026-10-19
ML_ROOT = Path(os.environ.get("ML_ROOT", "/var/tmp/twtom/ml_final"))
LAYA_COMMIT = "9e1e2419d855ad3e1a2af4d4bd1ef6be5418842c"  # github.com/r33drichards/laya-vision, pinned in pyproject.toml
LV_DIR = ML_ROOT / "lv" / "dev"
TRAIN_DIR = ML_ROOT / "lv" / "train"
CKPT_DIR = ML_ROOT / "lv" / "ckpt"
REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"

# Prompt/rendering variants (SPEC M3 LV-zs; at most two tried on a 300-expression dev subset).
#   dim      candidate tinted red + red contour, rest of the image dimmed
#   outline  full-brightness image, red contour + red bounding box around the candidate
VARIANTS = ("dim", "outline")
QUESTION = {
    "dim": 'Does the highlighted region show: "{expr}"?',
    "outline": 'Is the object outlined in red the one described as "{expr}"?',
}


def fp32_readout(model) -> None:
    """Run the decision head (`VLMDecisionModel._readout`: head transformer, scorer, act head) outside fp16
    autocast. LV-ft fix for fp16 overflow in the head (see reranker/lv_train.py --fp32-readout)."""
    inner = model._readout

    def readout(*args, **kwargs):
        with torch.autocast("cuda", enabled=False):
            return inner(*args, **kwargs)

    model._readout = readout


def load_agent(device: str = "cuda", run: str | None = None):
    """The published checkpoint (pinned revision), or LV-ft run `run` (CKPT_DIR/<run>/final)."""
    import laya

    if run:
        agent = laya.load_vlm(str(CKPT_DIR / run / "final"), device=device, dtype="fp32")
        if json.loads((CKPT_DIR / run / "lv_ft.json").read_text())["args"].get("fp32_readout"):
            fp32_readout(agent.model)
        return agent
    return laya.load_vlm(CHECKPOINT, revision=REVISION, device=device, dtype="fp32")


def precision(amp: str):
    """'fp16' -> autocast float16 over fp32 weights; 'fp32' -> plain fp32."""
    if amp == "fp16":
        return torch.autocast("cuda", dtype=torch.float16)
    if amp == "fp32":
        return nullcontext()
    raise ValueError(amp)


def question(variant: str, expression: str) -> dict:
    return {"type": "noul", "instructions": QUESTION[variant].format(expr=expression)}


def p_true(agent, image, variant: str, expression: str, amp: str) -> tuple[float, float, float, bool]:
    """(P(true), true-minus-false logit margin, seconds for the predict call incl. preprocessing,
    truncated?) for one rendering. `noul` is rounded to 4 decimals by laya; the raw margin (before
    the checkpoint temperature, monotonic in P(true)) breaks ties when ranking candidates."""
    raw: dict = {}
    with precision(amp):
        t0 = time.perf_counter()
        out = agent.predict({"image": image}, {"q": question(variant, expression)}, _raw_logits=raw)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    a = out["answers"]["q"]
    z = raw["q"]
    return float(a["noul"]), float(z[1] - z[0]), dt, "truncated" in a


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
