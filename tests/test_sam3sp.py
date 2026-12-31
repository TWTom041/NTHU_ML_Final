"""The two architectural additions, on tiny instances of SAM 3's own layers (random weights):
both leave the model unchanged when they are added, and padding never reaches the words."""

from types import SimpleNamespace

import pytest
import torch
from sam3.model.encoder import TransformerEncoderLayer
from sam3.model.model_misc import MultiheadAttentionWrapper
from sam3.model.text_encoder_ve import TextTransformer

from spatial_sam3 import sam3sp

DIM = 16
START, END = 48, 49  # the end token is the largest id, as in SAM 3's tokenizer
PROMPTS = torch.tensor([[START, 5, 6, 7, END, 0, 0, 0], [START, 5, 0, 8, 9, 10, 11, END]])  # id 0: padding, but also "!"
WORDS = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0], [1] * 8], dtype=torch.bool)


@pytest.fixture
def model():
    """The parts of SAM 3 that `sam3sp.apply` patches."""
    torch.manual_seed(0)

    def attention():
        return MultiheadAttentionWrapper(num_heads=2, dropout=0.1, embed_dim=DIM, batch_first=True)

    layer = TransformerEncoderLayer(  # options as in sam3.model_builder
        activation="relu", d_model=DIM, dim_feedforward=32, dropout=0.1, pos_enc_at_attn=True, pos_enc_at_cross_attn_keys=False,
        pos_enc_at_cross_attn_queries=False, pre_norm=True, self_attention=attention(), cross_attention=attention()).eval()
    text = TextTransformer(context_length=8, vocab_size=50, width=DIM, heads=2, layers=2, output_dim=DIM, output_tokens=True).eval()
    torch.nn.init.normal_(text.positional_embedding)
    torch.nn.init.normal_(text.text_projection)
    return SimpleNamespace(transformer=SimpleNamespace(encoder=SimpleNamespace(layers=[layer])),
                           backbone=SimpleNamespace(language_backbone=SimpleNamespace(encoder=text)))


@torch.no_grad()
def test_position_input_is_the_identity_until_trained(model):
    layer, = model.transformer.encoder.layers
    image, text, position = torch.randn(2, 9, DIM), torch.randn(2, 4, DIM), torch.randn(2, 9, DIM)
    before = layer(image, text, query_pos=position)
    params = sam3sp.apply(model, coord=True, bidir=False)
    assert torch.equal(layer(image, text, query_pos=position), before)
    params[0].normal_()
    assert not torch.allclose(layer(image, text, query_pos=position), before)


@torch.no_grad()
def test_gated_bidirectional_text_is_the_identity_until_trained(model):
    encoder = model.backbone.language_backbone.encoder
    before = encoder(PROMPTS)
    gates = sam3sp.apply(model, coord=False, bidir=True)
    assert all(torch.equal(a, b) for a, b in zip(encoder(PROMPTS), before))
    for gate in gates:
        gate.fill_(1.0)
    assert not torch.allclose(encoder(PROMPTS)[1][WORDS], before[1][WORDS])


@torch.no_grad()
@pytest.mark.parametrize("mode", ["gated", "hard"])
def test_words_see_later_words_but_not_padding(model, mode):
    encoder = model.backbone.language_backbone.encoder
    for gate in sam3sp.apply(model, coord=False, bidir=True, bidir_mode=mode):
        gate.fill_(1.0)
    tokens = encoder(PROMPTS)[1]

    other_padding = PROMPTS.masked_fill(~WORDS, 13)
    assert torch.equal(encoder(other_padding)[1][WORDS], tokens[WORDS])

    other_word = PROMPTS.clone()
    other_word[0, 3] = 20
    assert not torch.allclose(encoder(other_word)[1][0, 1], tokens[0, 1])


def test_padding_starts_after_the_end_token():
    assert torch.equal(sam3sp.padding_mask(PROMPTS), ~WORDS)
