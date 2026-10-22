"""Laya-text-ft reranker service for the main environment (method `laya-text-ft`). Same framing as
lv_serve.py (4-byte little-endian length + JSON), but no image bytes: the request carries the candidates'
geometry only.

    $ML_ROOT/lv-venv/bin/python reranker/laya_text_serve.py <Laya-text-ft run>

ready   {"ready": true, "run": ..., "gpu": ...}
request {"sentence": str, "width": int, "height": int,
         "candidates": [{"box_xyxy": [x0, y0, x1, y1] normalized to [0, 1], "area_frac": mask pixels / (W*H),
                         "score": SAM3 score}, ...]}   # in SAM3 score order (rules.candidates order)
reply   {"p_true": [...], "margin": [...]}            # per candidate; select argmax (p_true, margin)
"""

import json
import os
import struct
import sys

import torch

from laya_text_common import geometry, load_agent, score_set


def main() -> None:
    run = sys.argv[1]
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # keep the protocol channel clean of library prints
    sys.stdout = sys.stderr
    inp = sys.stdin.buffer

    def send(obj: dict) -> None:
        data = json.dumps(obj).encode()
        out.write(struct.pack("<I", len(data)) + data)
        out.flush()

    agent = load_agent(run=run)
    send({"ready": True, "run": run, "gpu": torch.cuda.get_device_name()})
    while True:
        head = inp.read(4)
        if len(head) < 4:
            return
        req = json.loads(inp.read(struct.unpack("<I", head)[0]))
        cands = [geometry(c["box_xyxy"], c["area_frac"], c["score"]) for c in req["candidates"]]
        p, margin, _, _ = score_set(agent, cands, req["width"] / req["height"], req["sentence"])
        send({"p_true": p, "margin": margin})


if __name__ == "__main__":
    main()
