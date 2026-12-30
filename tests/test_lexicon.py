"""Spatial lexicon: which relation type an expression gets (data/spatial_lexicon.txt)."""

import pytest

from spatial_sam3.lexicon import default_lexicon, parse_lexicon


@pytest.mark.parametrize(
    ("sentence", "relation"),
    [
        ("the tree on the left", "absolute"),
        ("Bottom RIGHT corner", "absolute"),
        ("second from left horse", "ordinal"),  # ordinal outranks the absolute word "left"
        ("leftmost cup", "ordinal"),
        ("the cup next to the laptop", "relative"),
        ("second cup left of the laptop", "relative"),  # relative outranks ordinal and absolute
        ("man in a red shirt", None),
    ],
)
def test_relation_type_and_priority(sentence, relation):
    assert default_lexicon().classify(sentence) == relation


@pytest.mark.parametrize("sentence", ["laptop", "a bright yellow bus", "undershirt", "the stopped car"])
def test_spatial_words_inside_other_words_do_not_count(sentence):
    assert default_lexicon().classify(sentence) is None


@pytest.mark.parametrize("clothing", ["tank top", "tube top", "crop top", "top hat"])
def test_clothing_is_not_a_direction(clothing):
    classify = default_lexicon().classify
    assert classify(f"woman in a white {clothing}") is None
    # Only the clothing phrase is ignored; a real spatial word next to it still counts.
    assert classify(f"woman in a {clothing} on the left") == "absolute"


def test_unknown_relation_type_in_lexicon_file_is_rejected(tmp_path):
    path = tmp_path / "lexicon.txt"
    path.write_text("# comment\nabsolute\tleft\nsideways\tleft\n")
    with pytest.raises(ValueError, match="sideways"):
        parse_lexicon(path)
