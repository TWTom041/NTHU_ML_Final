"""Spatial-expression detection from the versioned lexicon (data/spatial_lexicon.txt)."""

import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from spatial_sam3.paths import DERIVED_DIR

RELATION_TYPES = ("relative", "ordinal", "absolute")  # priority order
LEXICON_PATH = DERIVED_DIR / "spatial_lexicon.txt"


@dataclass(frozen=True)
class Lexicon:
    patterns: dict[str, re.Pattern]  # relation type -> alternation of its phrases
    exclude: re.Pattern | None  # non-spatial phrases stripped before matching

    def classify(self, sentence: str) -> str | None:
        """Highest-priority relation type present in `sentence`, or None if not spatial."""
        text = sentence.lower()
        if self.exclude is not None:
            text = self.exclude.sub(" ", text)
        for rel in RELATION_TYPES:
            if self.patterns[rel].search(text):
                return rel
        return None


def _alternation(phrases: list[str]) -> re.Pattern:
    # Longest first so multi-word phrases win over their prefixes.
    alternation = "|".join(re.escape(p) for p in sorted(phrases, key=len, reverse=True))
    return re.compile(rf"\b(?:{alternation})\b")


def parse_lexicon(path: Path) -> Lexicon:
    phrases: dict[str, list[str]] = {rel: [] for rel in (*RELATION_TYPES, "exclude")}
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        rel, phrase = line.split("\t")
        if rel not in phrases:
            raise ValueError(f"unknown relation type {rel!r} in {path}")
        phrases[rel].append(phrase.strip().lower())
    exclude = _alternation(phrases.pop("exclude")) if phrases["exclude"] else None
    return Lexicon({rel: _alternation(items) for rel, items in phrases.items()}, exclude)


@cache
def default_lexicon() -> Lexicon:
    return parse_lexicon(LEXICON_PATH)
