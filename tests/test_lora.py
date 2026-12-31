"""The LoRA layer on a small network: the adapter starts as a no-op, and setting its `lora_b`
to zero gives the original model back exactly."""

import pytest
import torch
from torch import nn

from spatial_sam3 import sam3sp
from spatial_sam3.lora import LoRALinear, apply_lora, lora_targets, rank_for_budget


class Block(nn.Module):
    """Self-attention and an MLP, the layer types of SAM 3's text and fusion encoders."""

    def __init__(self):
        super().__init__()
        self.attn = nn.MultiheadAttention(8, 2, batch_first=True)
        self.linear1 = nn.Linear(8, 16)
        self.linear2 = nn.Linear(16, 8)

    def forward(self, x):
        x = x + self.attn(x, x, x, need_weights=False)[0]
        return x + self.linear2(torch.relu(self.linear1(x)))


@pytest.fixture
def block():
    torch.manual_seed(0)
    return Block().eval()


@pytest.fixture
def x():
    return torch.randn(2, 5, 8, generator=torch.Generator().manual_seed(1))


@torch.no_grad()
def test_a_new_adapter_changes_nothing(block, x):
    before = block(x)
    apply_lora(block, rank=2)
    assert isinstance(block.linear1, LoRALinear)
    assert torch.equal(block(x), before)


def test_zeroing_a_trained_adapter_restores_the_model(block, x):
    with torch.no_grad():  # the attention takes a different code path when gradients are on
        before = block(x)
    params = apply_lora(block, rank=2)
    optimizer = torch.optim.SGD(params, lr=0.1)
    for _ in range(3):  # lora_a gets no gradient until lora_b has moved away from zero
        optimizer.zero_grad()
        block(x).square().mean().backward()
        optimizer.step()
    with torch.no_grad():
        assert not torch.allclose(block(x), before)
        for module in block.modules():
            if isinstance(module, LoRALinear):
                module.lora_b.zero_()
        assert torch.equal(block(x), before)


def test_attention_out_proj_is_skipped(block):
    # The attention reads out_proj.weight itself, so a wrapper around out_proj would never be called.
    assert {name for _, name, _ in lora_targets(block)} == {"linear1", "linear2"}
    out_proj = block.attn.out_proj
    apply_lora(block, rank=1)
    assert block.attn.out_proj is out_proj


@pytest.mark.parametrize(("budget", "rank"), [(96, 2), (95, 1), (144, 3), (10, 1)])
def test_rank_for_budget(block, budget, rank):
    # One rank costs (8 + 16) + (16 + 8) = 48 parameters; the minimum rank is 1.
    assert rank_for_budget(block, budget) == rank
    assert sum(p.numel() for p in apply_lora(block, rank)) == 48 * rank


class TinySam3(nn.Module):
    """The two parts of SAM 3 that SAM 3-Sp adapts, under the same names."""

    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.language_backbone = Block()
        self.transformer = nn.Module()
        self.transformer.encoder = Block()

    def forward(self, x):
        return self.transformer.encoder(self.backbone.language_backbone(x))


def tiny_sam3() -> TinySam3:
    torch.manual_seed(0)
    return TinySam3().eval()


@torch.no_grad()
def test_a_saved_adapter_loads_into_a_fresh_model(x, tmp_path):
    model, config = tiny_sam3(), {"coord": False, "bidir": False}
    groups = sam3sp.build(model, **config)
    for p in groups["text_lora"] + groups["fusion_lora"]:
        p.normal_()
    sam3sp.save(model, tmp_path / "adapter.pt", config)
    fresh = tiny_sam3()
    before = fresh(x)
    assert sam3sp.load(fresh, tmp_path / "adapter.pt") == config
    assert torch.equal(fresh(x), model(x))
    assert not torch.allclose(fresh(x), before)


def test_a_checkpoint_with_unknown_parameters_is_rejected(tmp_path):
    model, config = tiny_sam3(), {"coord": False, "bidir": False}
    sam3sp.build(model, **config)
    torch.save({"config": config, "state": sam3sp.trainable_state(model) | {"decoder.lora_a": torch.zeros(1)}}, tmp_path / "bad.pt")
    with pytest.raises(AssertionError, match="decoder.lora_a"):
        sam3sp.load(tiny_sam3(), tmp_path / "bad.pt")


def test_a_checkpoint_without_part_of_the_adapter_is_rejected(tmp_path):
    model, config = tiny_sam3(), {"coord": False, "bidir": False}
    sam3sp.build(model, **config)
    state = sam3sp.trainable_state(model)
    dropped = next(iter(state))
    del state[dropped]
    torch.save({"config": config, "state": state}, tmp_path / "partial.pt")
    with pytest.raises(AssertionError, match=dropped):
        sam3sp.load(tiny_sam3(), tmp_path / "partial.pt")
