"""Rule-based parser: target phrase, relation, directions, ordinal index and anchor."""

import pytest

from spatial_sam3.parser import parse


@pytest.mark.parametrize(
    ("sentence", "target", "directions"),
    [
        ("the tree on the left", "tree", ["left"]),
        ("upper right window", "window", ["top", "right"]),
        ("woman in tank top on left", "woman", ["left"]),
        ("the middle zebra", "zebra", ["center"]),
    ],
)
def test_absolute(sentence, target, directions):
    p = parse(sentence)
    assert (p.relation, p.target, p.directions) == ("absolute", target, directions)
    assert p.anchor is None and p.index is None


@pytest.mark.parametrize(
    ("sentence", "target", "directions", "index"),
    [
        ("second from left horse", "horse", ["left"], 2),
        ("3rd person from the right", "person", ["right"], 3),
        ("the leftmost cup", "cup", ["left"], 1),
        ("far right guy", "guy", ["right"], 1),
    ],
)
def test_ordinal(sentence, target, directions, index):
    p = parse(sentence)
    assert (p.relation, p.target, p.directions, p.index) == ("ordinal", target, directions, index)


@pytest.mark.parametrize(
    ("sentence", "target", "phrase", "anchor"),
    [
        ("the red cup next to the laptop", "red cup", "next to", "laptop"),
        ("tree to the left of the house", "tree", "left of", "house"),
        ("dog on top of the couch", "dog", "on top of", "couch"),
    ],
)
def test_relative(sentence, target, phrase, anchor):
    p = parse(sentence)
    assert (p.relation, p.target, p.relation_phrase, p.anchor) == ("relative", target, phrase, anchor)


def test_expression_without_a_noun_still_gives_a_prompt():
    assert parse("far left").target  # SAM 3 needs a non-empty prompt
