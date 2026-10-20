"""SAM3 Agent baseline: the official `sam3.agent.agent_core` loop, unchanged, wired to the
local vLLM server (agent_server/) and to our V100-patched SAM3 in fp16.

SAM3 calls are serialized with a lock so several agent sessions can share one model while
vLLM batches their MLLM requests.
"""

import json
import threading
import time
import urllib.request
from functools import partial
from pathlib import Path

import numpy as np
import torch
from pycocotools import mask as mask_utils

from spatial_sam3.sam3_runner import Sam3Runner

DEFAULT_MODEL = "Qwen/Qwen3-VL-8B-Thinking"
MAX_TOKENS = 4096  # sam3.agent.client_llm default
# Must match the sam3 git rev in pyproject.toml.
SAM3_COMMIT = "7f473cfd983d5eb43040ff608f66bff0d7bdcb53"
SYSTEM_PROMPTS = ("system_prompt.txt", "system_prompt_iterative_checking.txt")


def ensure_system_prompts() -> None:
    """The sam3 wheel does not package sam3/agent/system_prompts/*.txt, which agent_core
    reads next to its own file. Fetch them once from the pinned commit."""
    import sam3.agent

    target = Path(sam3.agent.__file__).parent / "system_prompts"
    target.mkdir(exist_ok=True)
    for name in SYSTEM_PROMPTS:
        path = target / name
        if not path.exists():
            url = f"https://raw.githubusercontent.com/facebookresearch/sam3/{SAM3_COMMIT}/sam3/agent/system_prompts/{name}"
            with urllib.request.urlopen(url) as response:
                path.write_bytes(response.read())


class AgentRunner:
    def __init__(self, runner: Sam3Runner, server_url: str, model: str = DEFAULT_MODEL):
        from sam3.agent.client_llm import send_generate_request
        from sam3.agent.client_sam3 import call_sam_service
        from sam3.model.sam3_image_processor import Sam3Processor

        ensure_system_prompts()
        self._send = partial(
            send_generate_request, server_url=server_url, model=model, api_key="EMPTY", max_tokens=MAX_TOKENS
        )
        self._call_sam_service = call_sam_service
        self.processor = Sam3Processor(runner.model, confidence_threshold=0.5)
        self._sam_lock = threading.Lock()

    def _call_sam(self, image_path: str, text_prompt: str, output_folder_path: str) -> str:
        with self._sam_lock, torch.autocast("cuda", dtype=torch.float16):
            return self._call_sam_service(
                self.processor,
                image_path=image_path,
                text_prompt=text_prompt,
                output_folder_path=output_folder_path,
            )

    def run(self, image_path: str, prompt: str, work_dir: Path) -> dict:
        """One agent session. Returns final masks (list of HxW bool) plus call statistics."""
        from sam3.agent.agent_core import agent_inference

        call_seconds: list[float] = []

        def generate(messages):
            start = time.perf_counter()
            out = self._send(messages)
            call_seconds.append(time.perf_counter() - start)
            return out

        sam_seconds: list[float] = []

        def call_sam(image_path: str, text_prompt: str, output_folder_path: str) -> str:
            # Includes waiting for the shared-SAM3 lock when sessions run concurrently.
            start = time.perf_counter()
            try:
                return self._call_sam(image_path, text_prompt, output_folder_path)
            finally:
                sam_seconds.append(time.perf_counter() - start)

        work_dir.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        try:
            history, final, _ = agent_inference(
                image_path,
                prompt,
                send_generate_request=generate,
                call_sam_service=call_sam,
                output_dir=str(work_dir),
            )
            status = "ok"
        except Exception as e:  # the agent loop raises on malformed MLLM output; that is a recorded outcome
            history, final, status = None, None, f"error: {type(e).__name__}: {e}"[:300]
        seconds = time.perf_counter() - start

        masks = []
        if final is not None:
            masks = decode_final_masks(final)
            (work_dir / "final.json").write_text(json.dumps(final))
        if history is not None:
            (work_dir / "history.json").write_text(json.dumps(history))
        return {
            "status": status,
            "masks": masks,
            "num_mllm_calls": len(call_seconds),
            "mllm_seconds": float(np.sum(call_seconds)),
            "num_sam3_calls": len(sam_seconds),
            "sam3_seconds": float(np.sum(sam_seconds)),
            "seconds": seconds,
        }


def decode_final_masks(final: dict) -> list[np.ndarray]:
    """Masks of an agent's final output (`select_masks_and_return`) as HxW bool arrays."""
    h, w = final["orig_img_h"], final["orig_img_w"]
    return [
        mask_utils.decode({"size": [h, w], "counts": c.encode() if isinstance(c, str) else c}).astype(bool)
        for c in final["pred_masks"]
    ]
