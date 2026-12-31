"""SAM3 image grounding with raw per-query outputs and stage features.

Unlike `Sam3Processor`, this keeps all 200 queries (no confidence threshold), batches
several prompts against one image encoding, and can capture the features at each stage
boundary of the text path (B1 diagnosis):

    text_tokens   language_features after the text encoder + resizer   (P, T, d), mask (P, T)
    fused_memory  fusion-encoder output over image tokens               (P, HW, d)
    queries       last decoder layer query embeddings                   (P, Q, d)
    pooled_prompt prompt vector used by DotProductScoring               (P, d)
"""

from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field

import torch
from PIL import Image
from torchvision.transforms import v2

from spatial_sam3.paths import SAM3_CKPT

RESOLUTION = 1008


@dataclass
class Grounding:
    logits: torch.Tensor  # (P, Q) per-query logits
    presence_logits: torch.Tensor  # (P,)
    boxes_cxcywh: torch.Tensor  # (P, Q, 4), normalized to [0, 1]
    mask_logits: torch.Tensor  # (P, Q, h, w), low resolution
    stages: dict[str, torch.Tensor] = field(default_factory=dict)

    @property
    def scores(self) -> torch.Tensor:
        """Query probability as used by Sam3Processor: sigmoid(logit) * sigmoid(presence)."""
        return self.logits.sigmoid() * self.presence_logits.sigmoid()[:, None]

    @property
    def boxes_xyxy(self) -> torch.Tensor:
        cx, cy, w, h = self.boxes_cxcywh.unbind(-1)
        return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)


def _unfused_vit_mlp_forward(self, x):
    """sam3.model.vitdet.Mlp.forward without the bf16-only fused addmm+GELU.

    Upstream always runs fc1+GELU in bf16 at inference (sam3/perflib/fused.py), which
    breaks fp32 inference and has no native kernel on V100 (sm70). This is the same
    computation in the ambient precision.
    """
    x = self.act(self.fc1(x))
    x = self.drop1(x)
    x = self.norm(x)
    x = self.fc2(x)
    return self.drop2(x)


@contextmanager
def _lazy_coordinate_caches() -> Iterator[None]:
    """Build SAM3 without its two coordinate caches, which upstream allocates on "cuda" whatever
    the requested device. The model then fills them on first use, on the device of its input."""
    from sam3.model.decoder import TransformerDecoder
    from sam3.model.position_encoding import PositionEmbeddingSine

    original = {TransformerDecoder: TransformerDecoder.__init__, PositionEmbeddingSine: PositionEmbeddingSine.__init__}

    def without(init, name):
        return lambda self, *args, **kwargs: init(self, *args, **{**kwargs, name: None})

    TransformerDecoder.__init__ = without(original[TransformerDecoder], "resolution")
    PositionEmbeddingSine.__init__ = without(original[PositionEmbeddingSine], "precompute_resolution")
    try:
        yield
    finally:
        for cls, init in original.items():
            cls.__init__ = init


class Sam3Runner:
    """`device="cpu"` needs `amp_dtype=None` (fp32)."""

    def __init__(self, device: str = "cuda", amp_dtype: torch.dtype | None = None):
        from sam3 import build_sam3_image_model
        from sam3.model import vitdet

        vitdet.Mlp.forward = _unfused_vit_mlp_forward

        self.device = device
        self.amp_dtype = amp_dtype
        with _lazy_coordinate_caches() if device == "cpu" else nullcontext():
            self.model = build_sam3_image_model(
                device=device, checkpoint_path=str(SAM3_CKPT), load_from_HF=False
            )
        if device == "cpu":
            # Box prompts, which this class never passes, are pooled through a pinned tensor, and
            # pinning needs a GPU even for the zero boxes of a text prompt.
            self.model.geometry_encoder.boxes_pool_project = None
        self.transform = v2.Compose(
            [
                v2.ToDtype(torch.uint8, scale=True),
                v2.Resize(size=(RESOLUTION, RESOLUTION)),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )

    def _autocast(self):
        if self.amp_dtype is None:
            return nullcontext()
        return torch.autocast("cuda", dtype=self.amp_dtype)

    @torch.no_grad()  # not inference_mode: training graphs may consume these features
    def encode_image(self, image: Image.Image) -> dict:
        pixels = self.transform(v2.functional.to_image(image.convert("RGB")).to(self.device))
        with self._autocast():
            return self.model.backbone.forward_image(pixels.unsqueeze(0))

    @torch.inference_mode()
    def ground(self, image_features: dict, prompts: list[str], capture: bool = False) -> Grounding:
        return self.forward_grounding(image_features, prompts, capture)

    def forward_grounding(self, image_features: dict, prompts: list[str], capture: bool = False) -> Grounding:
        """Grounding for `prompts` on one encoded image; differentiable when grad is enabled."""
        from sam3.model.data_misc import FindStage

        model = self.model
        n = len(prompts)
        find_input = FindStage(
            img_ids=torch.zeros(n, device=self.device, dtype=torch.long),
            text_ids=torch.arange(n, device=self.device, dtype=torch.long),
            input_boxes=None,
            input_boxes_mask=None,
            input_boxes_label=None,
            input_points=None,
            input_points_mask=None,
        )
        captured: dict[str, torch.Tensor] = {}
        handles = []
        if capture:
            handles.append(
                model.transformer.decoder.register_forward_hook(
                    lambda _m, _a, out: captured.__setitem__("hs", out[0])
                )
            )
            handles.append(
                model.dot_prod_scoring.register_forward_pre_hook(
                    lambda _m, args: captured.__setitem__("scoring_args", args)
                )
            )
        try:
            with self._autocast():
                backbone_out = dict(image_features)
                backbone_out.update(model.backbone.forward_text(prompts, device=self.device))
                out = model.forward_grounding(
                    backbone_out=backbone_out,
                    find_input=find_input,
                    find_target=None,
                    geometric_prompt=model._get_dummy_prompt(num_prompts=n),
                )
                stages = {}
                if capture:
                    stages = self._stages(backbone_out, out, captured)
        finally:
            for h in handles:
                h.remove()
        return Grounding(
            logits=out["pred_logits"].squeeze(-1).float(),
            presence_logits=out["presence_logit_dec"].reshape(n).float(),
            boxes_cxcywh=out["pred_boxes"].float(),
            mask_logits=out["pred_masks"].float(),
            stages=stages,
        )

    def _stages(self, backbone_out: dict, out: dict, captured: dict) -> dict[str, torch.Tensor]:
        scoring = self.model.dot_prod_scoring
        _hs, prompt, prompt_mask = captured["scoring_args"]
        prompt_feats = scoring.prompt_mlp(prompt) if scoring.prompt_mlp is not None else prompt
        pooled = scoring.prompt_proj(scoring.mean_pool_text(prompt_feats, prompt_mask))
        # Decoder returns seq-first intermediate states: (layers, Q, P, d).
        queries = captured["hs"][-1].transpose(0, 1)
        return {
            "text_tokens": backbone_out["language_features"].transpose(0, 1).float(),
            "text_mask": backbone_out["language_mask"],
            "fused_memory": out["encoder_hidden_states"].transpose(0, 1).float(),
            "queries": queries.float(),
            "pooled_prompt": pooled.float(),
        }
