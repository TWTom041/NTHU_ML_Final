"""Rule-based referring-expression parser (SPEC M1).

Splits an expression into the target noun phrase to send to SAM3, the relation type
(lexicon priority: relative > ordinal > absolute), absolute direction(s), ordinal index,
and for relative expressions the relation phrase and anchor noun phrase.
"""

import re
from dataclasses import dataclass, field

from spatial_sam3.lexicon import default_lexicon

DIRECTIONS = {
    "left": "left",
    "right": "right",
    "top": "top",
    "upper": "top",
    "bottom": "bottom",
    "lower": "bottom",
    "center": "center",
    "centre": "center",
    "middle": "center",
}
EXTREMES = {  # single-word or two-word ordinal extremes -> direction
    "leftmost": "left",
    "left most": "left",
    "far left": "left",
    "rightmost": "right",
    "right most": "right",
    "far right": "right",
    "topmost": "top",
    "bottommost": "bottom",
}
ORDINALS = {
    "first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3,
    "fourth": 4, "4th": 4, "fifth": 5, "5th": 5, "last": -1,
}
FILLER = {
    "the", "a", "an", "on", "in", "at", "of", "to", "from", "side", "corner", "part", "most",
    "far", "picture", "pic", "image", "photo", "is", "that", "which", "one",
}


@dataclass
class ParsedExpression:
    text: str
    target: str
    relation: str | None
    directions: list[str] = field(default_factory=list)
    index: int | None = None  # 1-based ordinal; -1 = last
    relation_phrase: str | None = None
    anchor: str | None = None


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _noun_phrase(words: list[str]) -> str:
    kept = [w for w in words if w not in FILLER and w not in DIRECTIONS and w not in ORDINALS]
    return " ".join(kept)


def parse(text: str) -> ParsedExpression:
    lexicon = default_lexicon()
    relation = lexicon.classify(text)
    lowered = " ".join(_tokens(text))
    if lexicon.exclude is not None:
        lowered = " ".join(lexicon.exclude.sub(" ", lowered).split())

    relation_phrase = anchor = None
    head = lowered
    if relation == "relative":
        m = lexicon.patterns["relative"].search(lowered)
        relation_phrase = m.group(0)
        head, tail = lowered[: m.start()], lowered[m.end() :]
        anchor = _noun_phrase(tail.split()) or None

    directions: list[str] = []
    index = None
    for phrase, direction in sorted(EXTREMES.items(), key=lambda kv: -len(kv[0])):
        if re.search(rf"\b{phrase}\b", head):
            directions.append(direction)
            index = 1
            head = re.sub(rf"\b{phrase}\b", " ", head)
    words = head.split()
    for w in words:
        if w in ORDINALS and index is None:
            index = ORDINALS[w]
        if w in DIRECTIONS and DIRECTIONS[w] not in directions:
            directions.append(DIRECTIONS[w])
    if index == -1 and directions and "from" not in words:
        index = 1  # "last on the right" is the rightmost one, "last from the right" the leftmost

    target = _noun_phrase(words) or _noun_phrase(lowered.split()) or lowered
    return ParsedExpression(
        text=text,
        target=target,
        relation=relation,
        directions=directions,
        index=index,
        relation_phrase=relation_phrase,
        anchor=anchor,
    )
