"""Bridge to the Laya Vision reranker, which lives in its own uv environment (reranker/,
venv $ML_ROOT/lv-venv: numpy 2 / transformers 5, incompatible with sam3's numpy<2 pin).

`LayaVisionReranker` starts `reranker/lv_serve.py` once as a child process on the same GPU and
talks to it over stdin/stdout pipes: per expression, one request with the sentence and the
JPEG-encoded candidate renderings, one reply with P(true) and the raw logit margin per
candidate. The child loads the model before reporting ready, so model load stays outside any
timed region; the pipe round trip is part of the method's `rerank` stage.

Frames: 4-byte little-endian length + JSON header; a request header is followed by the JPEG
bytes whose sizes it lists.
"""

import atexit
import json
import os
import struct
import subprocess

from spatial_sam3.paths import ML_ROOT, REPO_ROOT

LV_PYTHON = ML_ROOT / "lv-venv/bin/python"
SERVER = REPO_ROOT / "reranker/lv_serve.py"


class LayaVisionReranker:
    def __init__(self, run: str, amp: str = "fp16"):
        # The child must not inherit the main venv's activation.
        env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME")}
        self.proc = subprocess.Popen(
            [str(LV_PYTHON), "-W", "ignore", str(SERVER), run, amp],
            cwd=SERVER.parent,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
        )
        atexit.register(self.close)
        ready = self._recv()
        self.run, self.variant, self.gpu = run, ready["variant"], ready["gpu"]

    def _recv(self) -> dict:
        head = self.proc.stdout.read(4)
        if len(head) < 4:
            raise RuntimeError(f"Laya Vision server exited (code {self.proc.poll()}); see its stderr")
        return json.loads(self.proc.stdout.read(struct.unpack("<I", head)[0]))

    def score(self, sentence: str, jpegs: list[bytes]) -> tuple[list[float], list[float]]:
        """(P(true), logit margin) per candidate rendering for `sentence`."""
        header = json.dumps({"sentence": sentence, "sizes": [len(b) for b in jpegs]}).encode()
        self.proc.stdin.write(struct.pack("<I", len(header)) + header + b"".join(jpegs))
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
