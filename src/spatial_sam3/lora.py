"""Minimal LoRA for nn.Linear layers that are invoked through their forward().

Attention modules (torch's nn.MultiheadAttention and sam3's own MultiheadAttention) read
`out_proj.weight` directly inside their functional forward, so wrapping out_proj would
silently do nothing; those layers are skipped.
"""

import math

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float | None = None):
        super().__init__()
        self.base = base
        self.rank = rank
        self.scale = (alpha if alpha is not None else rank) / rank
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Under autocast both matmuls run in fp16; otherwise everything stays fp32.
        return self.base(x) + (x @ self.lora_a.T @ self.lora_b.T) * self.scale


def lora_targets(module: nn.Module) -> list[tuple[nn.Module, str, nn.Linear]]:
    """(parent, attribute, linear) for every forward()-invoked Linear under `module`."""
    targets = []
    for parent in module.modules():
        is_attention = hasattr(parent, "in_proj_weight")
        for name, child in parent.named_children():
            if isinstance(child, nn.Linear) and not (is_attention and name == "out_proj"):
                targets.append((parent, name, child))
    return targets


def rank_for_budget(module: nn.Module, budget: int) -> int:
    """Largest LoRA rank whose trainable parameter count stays within `budget` (min 1)."""
    per_rank = sum(lin.in_features + lin.out_features for _, _, lin in lora_targets(module))
    return max(1, budget // per_rank)


def apply_lora(module: nn.Module, rank: int) -> list[nn.Parameter]:
    """Replace targets in-place with LoRALinear; returns the new trainable parameters."""
    params = []
    for parent, name, lin in lora_targets(module):
        wrapped = LoRALinear(lin, rank).to(lin.weight.device)
        setattr(parent, name, wrapped)
        params += [wrapped.lora_a, wrapped.lora_b]
    return params
