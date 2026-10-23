"""Laya Vision reranker service for the main environment (spatial_sam3.lv_bridge, method
`lvft-ordrel`). Started by the bridge with this venv's python; speaks length-prefixed JSON
frames on stdin/stdout (see spatial_sam3/lv_bridge.py). Library output goes to stderr.

    $ML_ROOT/lv-venv/bin/python reranker/lv_serve.py <LV-ft run> [fp16|fp32]
"""

import io
import json
import os
import struct
import sys

import torch
from PIL import Image

from lv_common import CKPT_DIR, load_agent, p_true


def main() -> None:
    run = sys.argv[1]
    amp = sys.argv[2] if len(sys.argv) > 2 else "fp16"
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # keep the protocol channel clean of library prints
    sys.stdout = sys.stderr
    inp = sys.stdin.buffer

    def send(obj: dict) -> None:
        data = json.dumps(obj).encode()
        out.write(struct.pack("<I", len(data)) + data)
        out.flush()

    if run.startswith("zs-"):  # zero-shot published checkpoint (LV-zs), rendering variant after the prefix
        variant, agent = run.removeprefix("zs-"), load_agent(run=None)
    else:
        variant = json.loads((CKPT_DIR / run / "lv_ft.json").read_text())["variant"]
        agent = load_agent(run=run)
    send({"ready": True, "variant": variant, "gpu": torch.cuda.get_device_name()})
    while True:
        head = inp.read(4)
        if len(head) < 4:
            return
        req = json.loads(inp.read(struct.unpack("<I", head)[0]))
        images = [Image.open(io.BytesIO(inp.read(n))).convert("RGB") for n in req["sizes"]]
        scored = [p_true(agent, im, variant, req["sentence"], amp) for im in images]
        send({"p_true": [s[0] for s in scored], "margin": [s[1] for s in scored]})


if __name__ == "__main__":
    main()
