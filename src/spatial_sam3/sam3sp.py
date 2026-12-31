"""SAM3-Sp: the LoRA and two architectural changes on the path from text encoder to fusion encoder.

coord (coordinate-aware fusion). In each fusion-encoder layer
(`model.transformer.encoder.layers`, `TransformerEncoderLayer.forward_pre`), image tokens
(`tgt`) cross-attend to the text (`memory`) with `pos_enc_at_cross_attn_queries=False`:
an image token's query carries no explicit position. We add a learnable `Linear(d, d)` of
the image positional encoding (`query_pos`) to that query. Weight and bias start at zero,
so the model is exactly SAM3 at initialization.

bidir (bidirectional text encoder). SAM3's CLIP-style `TextTransformer`
(`model.backbone.language_backbone.encoder`) is causal: a word cannot see the words after
it ("the tree on the left": "tree" never sees "left"). Full attention is over the valid
tokens of each prompt: keys after the EOT token (the tokenizer zero-fills the context, pad
id 0) are masked per sample, so valid tokens never attend to padding. Two variants:
  hard   the causal mask is replaced by full attention (changes SAM3 at initialization).
  gated  every text layer computes both attentions and mixes them,
         a = a_causal + tanh(g_l) * (a_full - a_causal), with one learnable scalar g_l per
         layer initialized to 0 (gate closed): exactly SAM3 at initialization.

Both changes are per-instance patches (no site-packages edits). Apply LoRA *before*
`apply`, or `lora_targets` would also wrap the new `coord_proj` layers.

    python -m spatial_sam3.sam3sp   # identity / padding checks on dev images (GPU)
"""

import json
import types
from pathlib import Path

import torch
from torch import nn

from spatial_sam3.lora import apply_lora

TEXT_LORA_RANK = 1  # as in component_ft, text (247,040 params)
FUSION_LORA_RANK = 9  # as in component_ft, fusion (248,832 params)


def _coord_forward_pre(
    self,
    tgt,
    memory,
    dac=False,
    tgt_mask=None,
    memory_mask=None,
    tgt_key_padding_mask=None,
    memory_key_padding_mask=None,
    pos=None,
    query_pos=None,
):
    """sam3.model.encoder.TransformerEncoderLayer.forward_pre (pre-norm) with
    `coord_proj(query_pos)` added to the image->text cross-attention query."""
    if dac:
        raise NotImplementedError("dac is a decoder option; the fusion encoder never uses it")
    tgt2 = self.norm1(tgt)
    q = k = tgt2 + query_pos if self.pos_enc_at_attn else tgt2
    tgt2 = self.self_attn(q, k, value=tgt2, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask)[0]
    tgt = tgt + self.dropout1(tgt2)
    tgt2 = self.norm2(tgt)
    tgt2 = self.cross_attn_image(
        query=tgt2 + self.coord_proj(query_pos),
        key=memory + pos if self.pos_enc_at_cross_attn_keys else memory,
        value=memory,
        attn_mask=memory_mask,
        key_padding_mask=memory_key_padding_mask,
    )[0]
    tgt = tgt + self.dropout2(tgt2)
    tgt2 = self.norm3(tgt)
    tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt2))))
    return tgt + self.dropout3(tgt2)


def padding_mask(text: torch.Tensor) -> torch.Tensor:
    """(B, L) True at padding: positions after the EOT token. EOT (49407) is the largest id,
    so argmax finds it; truncated prompts end in EOT and have no padding. Position-based
    rather than `text == 0`, because id 0 is also the BPE token "!"."""
    positions = torch.arange(text.shape[1], device=text.device)
    return positions[None, :] > text.argmax(dim=-1, keepdim=True)


def _text_forward(self, text, attn_mask):
    """sam3.model.text_encoder_ve.TextTransformer.forward with a caller-chosen attention mask."""
    from sam3.model.text_encoder_ve import text_global_pool

    x = self.token_embedding(text) + self.positional_embedding[: text.shape[1]]
    x = self.transformer(x, attn_mask=attn_mask)
    x = self.ln_final(x)
    pooled, tokens = text_global_pool(x, text, pool_type=self.pool_type)
    if self.text_projection is not None:
        if isinstance(self.text_projection, nn.Linear):
            pooled = self.text_projection(pooled)
        else:
            pooled = pooled @ self.text_projection
    if self.output_tokens:
        return pooled, tokens
    return pooled


def _full_attention_mask(self, text):
    """bool (B * heads, L, L), True = not allowed: every query sees all valid keys, no padding.
    Batch-major, as nn.MultiheadAttention expects for 3-D masks."""
    batch, seq_len = text.shape
    pad = padding_mask(text)
    return pad[:, None, None, :].expand(batch, self.heads, seq_len, seq_len).reshape(-1, seq_len, seq_len)


def _hard_bidir_text_forward(self, text):
    return _text_forward(self, text, _full_attention_mask(self, text))


def _gated_bidir_text_forward(self, text):
    # Transformer/ResidualAttentionBlock only pass attn_mask through to `attention`.
    seq_len = text.shape[1]
    return _text_forward(self, text, (self.attn_mask[:seq_len, :seq_len], _full_attention_mask(self, text)))


def _gated_attention(self, q_x, k_x=None, v_x=None, attn_mask=None):
    """ResidualAttentionBlock.attention computing the causal attention exactly as upstream and
    the full attention, mixed by tanh(bidir_gate). tanh(0) = 0 adds an exact zero."""
    causal, full = attn_mask
    k_x = k_x if k_x is not None else q_x
    v_x = v_x if v_x is not None else q_x
    a_causal = self.attn(q_x, k_x, v_x, need_weights=False, attn_mask=causal.to(q_x.dtype))[0]
    a_full = self.attn(q_x, k_x, v_x, need_weights=False, attn_mask=full)[0]
    return a_causal + torch.tanh(self.bidir_gate) * (a_full - a_causal)


def _apply_coord(model: nn.Module) -> list[nn.Parameter]:
    params = []
    for layer in model.transformer.encoder.layers:
        assert layer.pre_norm and not layer.pos_enc_at_cross_attn_queries
        layer.coord_proj = nn.Linear(layer.d_model, layer.d_model).to(layer.norm2.weight.device)
        nn.init.zeros_(layer.coord_proj.weight)
        nn.init.zeros_(layer.coord_proj.bias)
        layer.forward_pre = types.MethodType(_coord_forward_pre, layer)
        params += list(layer.coord_proj.parameters())
    return params


def _apply_bidir(model: nn.Module, mode: str) -> list[nn.Parameter]:
    encoder = model.backbone.language_backbone.encoder
    assert encoder.attn_mask is not None, "text encoder is already non-causal"
    if mode == "hard":
        encoder.forward = types.MethodType(_hard_bidir_text_forward, encoder)
        return []
    assert mode == "gated", mode
    params = []
    for block in encoder.transformer.resblocks:
        block.bidir_gate = nn.Parameter(torch.zeros((), device=encoder.positional_embedding.device))
        block.attention = types.MethodType(_gated_attention, block)
        params.append(block.bidir_gate)
    encoder.forward = types.MethodType(_gated_bidir_text_forward, encoder)
    return params


def apply(model: nn.Module, coord: bool, bidir: bool, bidir_mode: str = "gated") -> list[nn.Parameter]:
    """Patch `model` in place; returns the new trainable parameters (coord_proj layers, and
    the per-layer gates for gated bidir)."""
    return (_apply_coord(model) if coord else []) + (_apply_bidir(model, bidir_mode) if bidir else [])


def build(model: nn.Module, coord: bool, bidir: bool, bidir_mode: str = "gated", lora: bool = True) -> dict[str, list[nn.Parameter]]:
    """SAM3-Sp from a plain SAM3 model: freeze everything, add the LoRA on the text
    and fusion encoders, then the architectural changes. Returns the trainable parameters
    by group (text_lora, fusion_lora, coord, bidir_gate)."""
    for p in model.parameters():
        p.requires_grad_(False)
    groups = {"text_lora": [], "fusion_lora": []}
    if lora:
        groups["text_lora"] = apply_lora(model.backbone.language_backbone, TEXT_LORA_RANK)
        groups["fusion_lora"] = apply_lora(model.transformer.encoder, FUSION_LORA_RANK)
    groups["coord"] = _apply_coord(model) if coord else []
    groups["bidir_gate"] = _apply_bidir(model, bidir_mode) if bidir else []
    return groups


def trainable_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}


def load_trainable_state(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    """Load exactly the trained parameters; the frozen SAM3 weights are not part of `state`."""
    mismatch = set(state) ^ {n for n, p in model.named_parameters() if p.requires_grad}
    assert not mismatch, f"checkpoint and model differ in: {sorted(mismatch)[:5]}"
    model.load_state_dict(state, strict=False)


def save(model: nn.Module, path: Path, config: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": config, "state": trainable_state(model)}, path)


def load(model: nn.Module, path: Path) -> dict:
    """Rebuild a saved SAM3-Sp condition on a plain SAM3 model; returns its config."""
    ckpt = torch.load(path, map_location="cpu")
    config = ckpt["config"]
    build(model, coord=config["coord"], bidir=config["bidir"], bidir_mode=config.get("bidir_mode", "hard"),
          lora=config.get("lora", True))
    load_trainable_state(model, ckpt["state"])
    return config


# ---------------------------------------------------------------- numerical checks


def _check() -> None:
    """Identity at init (coord, gated bidir) vs plain SAM3, and padding isolation of the
    full-attention paths, on dev images."""
    from PIL import Image

    from spatial_sam3.data import refcoco
    from spatial_sam3.evaluation.dev import dev_expressions
    from spatial_sam3.paths import RESULTS_DIR
    from spatial_sam3.sam3_runner import Sam3Runner

    num_images, prompts_per_image = 8, 6
    expressions = dev_expressions()
    groups = [g.head(prompts_per_image) for _, g in expressions.groupby("image_id") if len(g) >= 3][:num_images]
    runner = Sam3Runner(amp_dtype=torch.float16)
    model = runner.model
    model.eval()
    precisions = {"fp16": torch.float16, "fp32": None}
    images = {k: [] for k in precisions}  # per precision: (image features, prompts)
    for rows in groups:
        image = Image.open(refcoco.image_path(rows.iloc[0].file_name)).convert("RGB")
        for name, amp in precisions.items():
            runner.amp_dtype = amp
            images[name].append((runner.encode_image(image), list(rows["sentence"])))
    prompts = [s for rows in groups for s in rows["sentence"]]

    def run_all(name):
        runner.amp_dtype = precisions[name]
        return [runner.ground(f, p) for f, p in images[name]]

    def diff(a, b):
        pairs = list(zip(a, b))
        return {
            "max_abs_logit": max(float((x.logits - y.logits).abs().max()) for x, y in pairs),
            "mean_abs_logit": sum(float((x.logits - y.logits).abs().sum()) for x, y in pairs)
            / sum(x.logits.numel() for x in a),
            "max_abs_presence_logit": max(float((x.presence_logits - y.presence_logits).abs().max()) for x, y in pairs),
            "max_abs_box": max(float((x.boxes_cxcywh - y.boxes_cxcywh).abs().max()) for x, y in pairs),
            "max_abs_mask_logit": max(float((x.mask_logits - y.mask_logits).abs().max()) for x, y in pairs),
            "same_top1": sum(int((x.scores.argmax(1) == y.scores.argmax(1)).sum()) for x, y in pairs) / len(prompts),
        }

    out: dict = {"images": len(groups), "prompts": len(prompts)}
    plain = {k: run_all(k) for k in precisions}
    out["plain_vs_plain_rerun"] = {k: diff(plain[k], run_all(k)) for k in precisions}

    apply(model, coord=True, bidir=False)
    out["coord_init_vs_plain"] = {k: diff(plain[k], run_all(k)) for k in precisions}
    gates = apply(model, coord=False, bidir=True, bidir_mode="gated")  # coord_proj still zero
    out["coord_plus_gated_bidir_init_vs_plain"] = {k: diff(plain[k], run_all(k)) for k in precisions}

    # Padding isolation at the text encoder: replace every padding id by a random non-special
    # token and compare the valid-token features.
    encoder = model.backbone.language_backbone.encoder
    tokenizer = model.backbone.language_backbone.tokenizer
    text = tokenizer(prompts, context_length=model.backbone.language_backbone.context_length).to(runner.device)
    pad = padding_mask(text)
    assert bool((text[pad] == 0).all()), "padding positions are not zero-filled"
    gen = torch.Generator(device="cpu").manual_seed(0)
    perturbed = text.clone()
    perturbed[pad] = torch.randint(1, tokenizer.sot_token_id, (int(pad.sum()),), generator=gen).to(runner.device)

    gated_attention = [b.__dict__["attention"] for b in encoder.transformer.resblocks]

    def set_blocks(gated: bool) -> None:
        """Gated blocks take a (causal, full) mask pair; the other paths need upstream blocks."""
        for b, a in zip(encoder.transformer.resblocks, gated_attention):
            if gated:
                b.attention = a
            else:
                b.__dict__.pop("attention", None)

    def set_gates(value: float) -> None:
        with torch.no_grad():
            for g in gates:
                g.fill_(value)

    def full_attention_no_pad_mask(t):  # sensitivity control: bidirectional, padding not masked
        x = encoder.token_embedding(t) + encoder.positional_embedding[: t.shape[1]]
        x = encoder.ln_final(encoder.transformer(x, attn_mask=None))
        return x, x

    paths = {  # name: (forward, gated blocks)
        "causal": (lambda t: type(encoder).forward(encoder, t), False),  # upstream
        "full_attention_unmasked": (full_attention_no_pad_mask, False),
        "hard_bidir": (lambda t: _hard_bidir_text_forward(encoder, t), False),
        "gated_bidir_open": (lambda t: _gated_bidir_text_forward(encoder, t), True),  # gates tanh(1) = 0.76
    }
    padding = {"pad_id": 0, "padding_tokens": int(pad.sum()), "valid_tokens": int((~pad).sum())}
    set_gates(1.0)
    for name, amp in precisions.items():
        ctx = torch.autocast("cuda", dtype=amp) if amp else torch.autocast("cuda", enabled=False)
        with ctx, torch.inference_mode():
            features = {}
            for label, (forward, gated) in paths.items():
                set_blocks(gated)
                features[label] = forward(text)[1]
                d = (features[label] - forward(perturbed)[1])[~pad]
                padding[f"{label}_{name}"] = float(d.abs().max())
            causal = features["causal"][~pad].float()
            for label in ("hard_bidir", "gated_bidir_open"):
                changed = features[label][~pad].float()
                padding[f"{label}_vs_causal_rel_change_{name}"] = float(((changed - causal).norm(dim=-1) / causal.norm(dim=-1)).mean())
    set_blocks(True)
    padding["prompts_with_bang_token_id0"] = int(((text == 0) & ~pad).any(1).sum())
    out["padding_isolation_max_abs_valid_token_diff"] = padding

    out["gated_bidir_open_vs_plain"] = {k: diff(plain[k], run_all(k)) for k in precisions}  # gate live
    set_gates(0.0)
    set_blocks(False)
    encoder.forward = types.MethodType(_hard_bidir_text_forward, encoder)  # full attention in every layer
    out["hard_bidir_init_vs_plain"] = {k: diff(plain[k], run_all(k)) for k in precisions}

    path = RESULTS_DIR / "sam3sp_checks.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    _check()
