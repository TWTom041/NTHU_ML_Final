"""Bridges to the Laya rerankers, which live in their own uv environment (reranker/, venv
$ML_ROOT/lv-venv: numpy 2 / transformers 5, incompatible with sam3's numpy<2 pin).

Each reranker is a child process started once on the same GPU, talking over stdin/stdout
pipes: per expression one request, one reply with P(true) and the raw logit margin per
candidate. The child loads its model before reporting ready, so model load stays outside any
timed region; the pipe round trip is part of the method's `rerank` stage.

  LayaVisionReranker  reranker/lv_serve.py: Laya Vision on JPEG candidate renderings
                      (input "image"; LV-zs / LV-ft)
  LayaTextReranker    reranker/laya_text_serve.py: text-only Laya on candidate geometry
                      (input "geometry"; Laya-text-ft)

Frames: 4-byte little-endian length + JSON header; a Laya Vision request header is followed by
the JPEG bytes whose sizes it lists.
"""

import atexit
import json
import os
import struct
import subprocess

from spatial_sam3.paths import ML_ROOT, REPO_ROOT

LV_PYTHON = ML_ROOT / "lv-venv/bin/python"
RERANKER_DIR = REPO_ROOT / "reranker"


class _ChildReranker:
    def __init__(self, script: str, *args: str):
        # The child must not inherit the main venv's activation.
        env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME")}
        self.proc = subprocess.Popen(
            [str(LV_PYTHON), "-W", "ignore", str(RERANKER_DIR / script), *args],
            cwd=RERANKER_DIR,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
        )
        atexit.register(self.close)
        self.ready = self._recv()
        self.gpu = self.ready["gpu"]

    def _recv(self) -> dict:
        head = self.proc.stdout.read(4)
        if len(head) < 4:
            raise RuntimeError(f"reranker server exited (code {self.proc.poll()}); see its stderr")
        return json.loads(self.proc.stdout.read(struct.unpack("<I", head)[0]))

    def _request(self, header: dict, payload: bytes = b"") -> tuple[list[float], list[float]]:
        data = json.dumps(header).encode()
        self.proc.stdin.write(struct.pack("<I", len(data)) + data + payload)
        self.proc.stdin.flush()
        reply = self._recv()
        return reply["p_true"], reply["margin"]

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()


class LayaVisionReranker(_ChildReranker):
    """LV-ft run name, or `zs-<variant>` for the published zero-shot checkpoint."""

    input = "image"

    def __init__(self, run: str, amp: str = "fp16"):
        super().__init__("lv_serve.py", run, amp)
        self.run, self.variant = run, self.ready["variant"]

    def score(self, sentence: str, jpegs: list[bytes]) -> tuple[list[float], list[float]]:
        """(P(true), logit margin) per candidate rendering for `sentence`."""
        return self._request({"sentence": sentence, "sizes": [len(b) for b in jpegs]}, b"".join(jpegs))


class LayaTextReranker(_ChildReranker):
    """Text-only Laya fine-tuned on candidate geometry (run under $ML_ROOT/lv/ckpt/<run>/final)."""

    input = "geometry"

    def __init__(self, run: str):
        super().__init__("laya_text_serve.py", run)
        self.run = run

    def score_geometry(self, sentence: str, width: int, height: int, cands: list[dict]) -> tuple[list[float], list[float]]:
        """cands: {"box_xyxy" (normalized), "area_frac", "score"} per candidate, in candidate order."""
        return self._request({"sentence": sentence, "width": width, "height": height, "candidates": cands})
