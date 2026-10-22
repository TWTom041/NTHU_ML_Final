"""Laya-text-ft (SPEC M5 ablation): text-only Laya (convaiinnovations/laya, English ModernBERT-large
checkpoint) answering one `noul` question per SAM3 candidate from the candidates' geometry only.

State (compact JSON text, no pixels): image aspect ratio, number of candidates, the candidate under
question, and per candidate (index = SAM3 score order, as in lv_candidates):
    cx, cy, w, h   normalized box, percent of image width / height (integers 0-100)
    area           mask area, percent of the image (1 decimal)
    score          SAM3 score, percent (integer)
    rank_x, rank_y 1-based rank of the box center from the left / from the top
Question: QUESTION.format(k=..., expr=...), so the candidate index is in both.

State formats (`STATE_FORMATS`; a run records its own in rl_agent_config.json "state_format"):
    v1  question_candidate = index only; the model must find that row in the candidate list
    v2  question_candidate = {"i": k, <that row's fields>} first, then the list (no binding needed)

Runs with laya's own text runtime from the pinned laya-vision package (`laya.agent.Agent`,
`laya.common.build_sequence` / `DecisionModel`), which loads the upstream `rl_agent_config.json`
checkpoint format; on a V100 (sm70) `Agent` autocasts fp16.
"""

import json
import os
import time
from pathlib import Path

import numpy as np
import torch

CHECKPOINT = "convaiinnovations/laya"  # English checkpoint (repo root)
REVISION = "7b928d828b7b0e022f929d9bd2e44165aa270148"  # Hub commit, 2026-10-22
ML_ROOT = Path(os.environ.get("ML_ROOT", "/var/tmp/twtom/ml_final"))
CKPT_DIR = ML_ROOT / "lv" / "ckpt"
MAX_LEN = 1024  # checkpoint: 512; ModernBERT has 8,192 positions; 20 candidates need ~520 state tokens
QUESTION = 'Is candidate {k} the object described as "{expr}"?'


def geometry(box_xyxy, area_frac: float, score: float) -> dict:
    x0, y0, x1, y1 = (min(max(float(v), 0.0), 1.0) for v in box_xyxy)
    return {"cx": (x0 + x1) / 2, "cy": (y0 + y1) / 2, "w": x1 - x0, "h": y1 - y0, "area": area_frac, "score": score}


FIELDS = ["i", "cx", "cy", "w", "h", "area", "score", "rank_x", "rank_y"]
STATE_FORMATS = ("v1", "v2")


def state_for(cands: list[dict], k: int, aspect: float, fmt: str = "v2") -> str:
    """cands: [{"cx","cy","w","h","area","score"}] (fractions) in SAM3 score order; k: candidate under question.
    Columnar JSON (field names once, one row per candidate): ~25 tokens per candidate instead of ~54."""
    rx = np.argsort(np.argsort([c["cx"] for c in cands], kind="stable"), kind="stable") + 1
    ry = np.argsort(np.argsort([c["cy"] for c in cands], kind="stable"), kind="stable") + 1
    rows = [[i, round(100 * c["cx"]), round(100 * c["cy"]), round(100 * c["w"]), round(100 * c["h"]),
             round(100 * c["area"], 1), round(100 * c["score"]), int(rx[i]), int(ry[i])] for i, c in enumerate(cands)]
    if fmt == "v1":
        qc = k
    elif fmt == "v2":
        qc = dict(zip(FIELDS, rows[k]))
    else:
        raise ValueError(fmt)
    return json.dumps({"image_aspect": round(aspect, 2), "n_candidates": len(cands), "question_candidate": qc,
                       "fields": FIELDS, "candidates": rows}, separators=(",", ":"))


def record_geometry(r: dict) -> tuple[list[dict], float]:
    """Stage-1 record (lv_candidates) -> candidate geometry list, image aspect."""
    hw = r["height"] * r["width"]
    return [geometry(c["box_xyxy"], c["area"] / hw, c["score"]) for c in r["candidates"]], r["width"] / r["height"]


def question(k: int, expression: str) -> dict:
    return {"type": "noul", "instructions": QUESTION.format(k=k, expr=expression)}


def checkpoint_dir() -> Path:
    """Local snapshot of the pinned English checkpoint (repo root only, not the bundled subfolders)."""
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(CHECKPOINT, revision=REVISION,
                                  allow_patterns=["*.json", "model.safetensors", "tokenizer/*", "encoder/*"]))


def load_agent(run: str | None = None, device: str = "cuda", state_format: str = "v1"):
    """Zero-shot English Laya (pinned revision; `state_format` as given), or Laya-text-ft run `run`
    (CKPT_DIR/<run>/final; the run's recorded state format, "v1" for runs before the field existed)."""
    from laya.agent import Agent

    agent = Agent(str(CKPT_DIR / run / "final" if run else checkpoint_dir()), device=device)
    agent.cfg["max_len"] = MAX_LEN
    agent.state_format = agent.cfg.get("state_format", "v1") if run else state_format
    return agent


def score_set(agent, cands: list[dict], aspect: float, expression: str) -> tuple[list[float], list[float], float, bool]:
    """All candidates of one expression in one forward pass (one noul question per candidate):
    (P(true), raw true-minus-false logit margin, seconds, any truncation)."""
    from laya.common import QTYPES, build_sequence, collate_items, temp_bucket

    t0 = time.perf_counter()
    items, truncated = [], False
    for k in range(len(cands)):
        q = agent._to_internal(question(k, expression))
        report = {}
        seq, markers = build_sequence(agent.tok, state_for(cands, k, aspect, agent.state_format), q, agent.cfg["max_len"],
                                      agent.cfg.get("head_max_len", 192), report=report)
        truncated |= any(report.values())
        items.append({"ids": seq, "markers": markers, "qtype": QTYPES["noul"]})
    b = collate_items([items], agent.tok.pad_token_id)
    with torch.no_grad(), torch.autocast("cuda", dtype=agent.dtype):
        logits, _ = agent.model(*(b[name].to(agent.device) for name in ("input_ids", "attention_mask", "marker_pos",
                                                                        "marker_mask", "qtype")))
    z = logits.float().cpu().numpy()[:, :2]
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    t = float(agent.temperature_by_options.get(temp_bucket(QTYPES["noul"], 2), agent.temperature[QTYPES["noul"]]))
    margin = z[:, 1] - z[:, 0]
    p = 1.0 / (1.0 + np.exp(-margin / max(1e-3, t)))
    return [float(x) for x in p], [float(x) for x in margin], dt, truncated
