"""Parser accuracy (SPEC M1, gate A-G1) on hand-labeled dev expressions.

Gold set: `data/parser_gold.csv`, 120 RefCOCO/+/g dev spatial expressions (training-split rows
on `data/splits/dev_images.txt` images, as in `baseline_dev`), 40 per lexicon relation type,
seed 0. The labels were written by the assistant (Claude) from the sentence, looking at the
image only where the sentence was ambiguous; they are not user-verified.

    scripts/art2 uv run python -m spatial_sam3.experiments.parser_eval sample   # once
    scripts/art2 uv run python -m spatial_sam3.experiments.parser_eval

Labeling rules
--------------
R1 target       The referent's noun phrase as written (typos kept), without determiners
                (the/a/an/this/other/another), keeping its non-spatial modifiers: colour,
                attributes (incl. "partial", "cut off"), clothing, actions, part-of and
                possessive phrases ("legs of the person", "bike in the reflection"). Removed:
                the spatial phrase (direction/ordinal/extreme words, "side", "of the
                picture/screen"), depth and viewer phrases (front, back, in background, closer,
                closest to us/camera), framing and noise ("partial picture of", "this is the",
                intensifiers "dead"/"directly"), negations ("not the mirror"), and for relative
                expressions the relation phrase and the anchor. Pronoun-only referents
                ("the top one", "far right", "third from left") get an empty target.
R2 head         Head noun of the target. `|` lists accepted alternatives where the noun a
                segmenter needs differs from the syntactic head ("pile of broccoli" ->
                broccoli|pile), for compounds ("tree|palm tree") and typos ("woamn|woman").
                Clothing-only descriptions use the clothing noun (metonym for the person).
R3 relation     absolute: the referent is located by image-frame position words (left, right,
                top, bottom, center/middle, combinations). A direction word that modifies the
                referent noun counts even in the object's own frame ("the right strap").
                ordinal: a counted position (first/second/.../last, "N from X") or an extreme
                superlative (leftmost, far left, extreme left, most right) = index 1.
                relative: located with respect to another object in the image (the anchor),
                including relation phrases outside the lexicon ("right off the bench").
                none: no spatial selection — lexicon words used non-spatially (clothing "top",
                "lap top", "tshirt under white", body side of another object "left hand"), or
                only a viewer-depth cue ("closest to us/camera"; depth is out of scope, see the
                lexicon header).
R4 directions   `|`-joined subset of left/right/top/bottom/center (upper/lower -> top/bottom,
                middle -> center), for absolute and ordinal only. Depth words (front/back) are
                never directions. Relative rows leave it empty (direction is in the phrase).
R5 index        Ordinal only, 1-based, counted from the stated direction; extremes are 1;
                "last" is -1 only when no direction is stated. Evaluation canonicalizes a
                single direction with -1 to the opposite direction with 1 ("last on the
                right" = rightmost), and a missing index to 1 (`rules.select`'s default).
R6 phrase       Relative only: the minimal lexicon form ("right of" for "to the right of");
                for chained relations the first relation.
R7 anchor       Relative only: the nearest anchor noun phrase under the R1 rules; anchor head
                alternatives resolve pronoun anchors ("one with green tire" -> motorcycle|one).
R8 confidence   high / medium (a judgment call, explained in `note`) / low (garbled text, or
                the image contradicts the text).

Scoring
-------
Phrases are compared on content words: lowercase [a-z0-9]+ tokens minus function words
(STOP). target full = equal content-word sequences; target head = one head alternative occurs
as a contiguous token run in the parsed target. An empty gold target is matched when the
parsed target has no content word besides spatial/pronoun residue (RESIDUE). Anchors are
scored the same way on gold-relative rows. relation lenient additionally accepts absolute vs
ordinal-index-1 with the same directions (identical `rules.select` geometry).
parse correct = target head + relation + (absolute: directions; ordinal: directions and
index; relative: anchor head); strict uses full target and full anchor instead.
"""

import json
import re
import sys
from collections import Counter

import pandas as pd

from spatial_sam3.parser import parse
from spatial_sam3.paths import DERIVED_DIR, RESULTS_DIR

SEED = 0
PER_RELATION = 40
GOLD_CSV = DERIVED_DIR / "parser_gold.csv"
OUT_MD = RESULTS_DIR / "parser_eval.md"
LV_ZS_JSON = RESULTS_DIR / "lv_zs_dev.json"
AGENT_DEV_JSON = RESULTS_DIR / "agent_dev_dev225.json"
ID_COLUMNS = ["dataset", "sent_id", "image_id", "file_name", "lexicon_relation", "sentence"]
GOLD_COLUMNS = [
    "gold_target", "gold_target_head", "gold_relation", "gold_directions", "gold_index",
    "gold_relation_phrase", "gold_anchor", "gold_anchor_head", "confidence", "note",
]
RELATIONS = ("absolute", "ordinal", "relative", "none")
OPPOSITE = {"left": "right", "right": "left", "top": "bottom", "bottom": "top"}
STOP = {
    "a", "an", "the", "this", "that", "which", "who", "is", "are", "of", "in", "on", "at", "to",
    "with", "and", "s", "other", "another",
}
RESIDUE = {
    "left", "right", "top", "bottom", "upper", "lower", "center", "centre", "middle", "most",
    "leftmost", "rightmost", "topmost", "bottommost", "far", "side", "one", "ones", "first",
    "second", "third", "fourth", "fifth", "last", "picture", "pic", "photo", "image", "from",
}
EXPECT_PARSER = 0.90
EXPECT_RECALL = 0.90
EXPECT_G = 0.70
MAX_EXAMPLES = 4


def sample() -> None:
    from spatial_sam3.experiments import baseline_dev

    if GOLD_CSV.exists():
        raise SystemExit(f"{GOLD_CSV} exists; refusing to overwrite labels")
    dev = baseline_dev.dev_expressions()
    dev = dev[dev["relation"] != "non-spatial"].rename(columns={"relation": "lexicon_relation"})
    parts = [
        dev[dev["lexicon_relation"] == rel].sample(n=PER_RELATION, random_state=SEED)
        for rel in ("absolute", "ordinal", "relative")
    ]
    out = pd.concat(parts)[ID_COLUMNS].copy()
    for c in GOLD_COLUMNS:
        out[c] = ""
    out.to_csv(GOLD_CSV, index=False)
    print(out[["dataset", "sent_id", "lexicon_relation", "sentence"]].to_string())


def load_gold() -> pd.DataFrame:
    gold = pd.read_csv(GOLD_CSV, dtype=str, keep_default_na=False)
    gold["sent_id"] = gold["sent_id"].astype(int)
    return gold


def _tokens(text: str | None) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _content(text: str | None) -> list[str]:
    return [t for t in _tokens(text) if t not in STOP]


def _has_run(tokens: list[str], run: list[str]) -> bool:
    return any(tokens[i : i + len(run)] == run for i in range(len(tokens) - len(run) + 1))


def _phrase_ok(pred: str | None, gold: str, heads: str) -> tuple[bool, bool]:
    """(head match, full match) of a parsed phrase against its gold phrase and head(s)."""
    if not gold:
        empty = not [t for t in _content(pred) if t not in RESIDUE]
        return empty, empty
    tokens = _tokens(pred)
    head = any(_has_run(tokens, _tokens(h)) for h in heads.split("|"))
    return head, _content(pred) == _content(gold)


def _geometry(directions: list[str], index: int | None) -> tuple[frozenset, int]:
    """Canonical (directions, index): missing index -> 1, (d, -1) -> (opposite d, 1)."""
    index = 1 if index is None else index
    if index == -1 and len(directions) == 1 and directions[0] in OPPOSITE:
        return frozenset({OPPOSITE[directions[0]]}), 1
    return frozenset(directions), index


def judge(gold: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per gold row: parser output and per-field correctness, keyed by (dataset, sent_id).

    Fields that do not apply to the gold relation type are NA (directions: absolute/ordinal;
    index: ordinal; anchor and phrase: relative).
    """
    gold = load_gold() if gold is None else gold
    rows = []
    for g in gold.itertuples(index=False):
        p = parse(g.sentence)
        pred_rel = p.relation or "none"
        target_head, target_full = _phrase_ok(p.target, g.gold_target, g.gold_target_head)
        gold_dirs = [d for d in g.gold_directions.split("|") if d]
        gold_geo = _geometry(gold_dirs, int(g.gold_index) if g.gold_index else None)
        pred_geo = _geometry(p.directions, p.index)
        positional = g.gold_relation in ("absolute", "ordinal")
        directions_ok = gold_geo[0] == pred_geo[0] if positional else pd.NA
        index_ok = gold_geo[1] == pred_geo[1] if g.gold_relation == "ordinal" else pd.NA
        relation_ok = pred_rel == g.gold_relation
        relation_lenient = relation_ok or (
            positional
            and pred_rel in ("absolute", "ordinal")
            and gold_geo == pred_geo
            and gold_geo[1] == 1
            and bool(gold_geo[0])
        )
        if g.gold_relation == "relative":
            anchor_head, anchor_full = _phrase_ok(p.anchor, g.gold_anchor, g.gold_anchor_head)
            phrase_ok = p.relation_phrase == g.gold_relation_phrase
            geometry, geometry_strict = anchor_head, anchor_full
        else:
            anchor_head = anchor_full = phrase_ok = pd.NA
            if g.gold_relation == "absolute":
                geometry = geometry_strict = directions_ok
            elif g.gold_relation == "ordinal":
                geometry = geometry_strict = directions_ok and index_ok
            else:
                geometry = geometry_strict = True
        lenient_geometry = (
            gold_geo == pred_geo if positional and pred_rel in ("absolute", "ordinal") else geometry
        )
        rows.append(
            {
                "dataset": g.dataset,
                "sent_id": int(g.sent_id),
                "sentence": g.sentence,
                "lexicon_relation": g.lexicon_relation,
                "gold_relation": g.gold_relation,
                "confidence": g.confidence,
                "pred_target": p.target,
                "pred_relation": pred_rel,
                "pred_directions": "|".join(p.directions),
                "pred_index": p.index,
                "pred_relation_phrase": p.relation_phrase,
                "pred_anchor": p.anchor,
                "target_head_ok": target_head,
                "target_full_ok": target_full,
                "relation_ok": relation_ok,
                "relation_lenient_ok": relation_lenient,
                "directions_ok": directions_ok,
                "index_ok": index_ok,
                "phrase_ok": phrase_ok,
                "anchor_head_ok": anchor_head,
                "anchor_full_ok": anchor_full,
                # Summary columns for the §5.2 Parser bucket (E4 diagnosis).
                "target_ok": target_head,
                "anchor_ok": True if anchor_head is pd.NA else anchor_head,
                "parse_ok": bool(target_head and relation_ok and geometry),
                "parse_strict_ok": bool(target_full and relation_ok and geometry_strict),
                "parse_lenient_ok": bool(target_head and relation_lenient and lenient_geometry),
            }
        )
    res = pd.DataFrame(rows)
    res["pred_index"] = res["pred_index"].astype("Int64")
    return res


def _failed(v) -> bool:
    return v is not pd.NA and not v


def _error_tags(r: pd.Series, g: pd.Series) -> list[str]:
    tags = []
    if r.gold_relation == "none" and r.pred_relation != "none":
        tags.append("lexicon false positive (non-spatial or viewer-depth use)")
    elif r.gold_relation == "relative" and r.pred_relation != "relative":
        tags.append("relative phrase outside the lexicon")
    elif r.gold_relation == "ordinal" and r.pred_relation == "absolute":
        tags.append("extreme / ordinal wording not recognised")
    elif not r.relation_ok:
        tags.append(f"relation {r.gold_relation} -> {r.pred_relation}")
    if not g.gold_target and not r.target_head_ok:
        tags.append("no-noun expression: target filled with other words")
    elif not r.target_head_ok:
        tags.append("target head lost")
    elif not r.target_full_ok:
        extra = [t for t in _content(r.pred_target) if t not in _content(g.gold_target)]
        missing = [t for t in _content(g.gold_target) if t not in _content(r.pred_target)]
        if extra:
            tags.append("target keeps non-target words")
        if missing:
            tags.append("target drops gold words")
    if _failed(r.directions_ok):
        tags.append("directions wrong")
    if _failed(r.index_ok):
        tags.append("index wrong")
    if _failed(r.anchor_head_ok):
        tags.append("anchor head wrong")
    elif _failed(r.anchor_full_ok):
        tags.append("anchor phrase inexact")
    return tags


def _rate(s: pd.Series) -> str:
    s = s.dropna()
    return f"{s.astype(bool).mean():.3f} ({int(s.astype(bool).sum())}/{len(s)})" if len(s) else "—"


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval of a binomial proportion."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return centre - half, centre + half


def _gate_inputs() -> dict:
    summary = pd.DataFrame(json.loads(LV_ZS_JSON.read_text())["summary"])
    ordrel = summary[(summary["dataset"] == "all") & (summary["relation"] == "ordinal+relative")].iloc[0]
    allrow = summary[(summary["dataset"] == "all") & (summary["relation"] == "all")].iloc[0]
    agent = json.loads(AGENT_DEV_JSON.read_text())["summary"]["by_relation"]
    sam3 = sum(agent[r]["sam3_gIoU"] * agent[r]["n"] for r in ("ordinal", "relative"))
    ag = sum(agent[r]["agent_gIoU"] * agent[r]["n"] for r in ("ordinal", "relative"))
    n = agent["ordinal"]["n"] + agent["relative"]["n"]
    sam3, ag = sam3 / n, ag / n
    return {
        "recall_ordrel": ordrel["candidate recall"], "oracle_ordrel": ordrel["oracle gIoU"],
        "n_ordrel": int(ordrel["n"]), "recall_all": allrow["candidate recall"],
        "oracle_all": allrow["oracle gIoU"], "n_all": int(allrow["n"]),
        "sam3_agent_ordrel": sam3, "agent_ordrel": ag, "n_agent": n,
        "needed": sam3 + EXPECT_G * (ag - sam3),
    }


def report(gold: pd.DataFrame, res: pd.DataFrame) -> str:
    n = len(res)
    conf = gold["confidence"].value_counts()
    lines = [
        "# Parser accuracy on hand-labeled dev expressions (SPEC M1, gate A-G1)",
        "",
        f"Gold: `data/parser_gold.csv`, {n} RefCOCO/+/g dev spatial expressions "
        f"(dev images, seed {SEED}, {PER_RELATION} per lexicon relation type). "
        "**Labels written by the assistant, not user-verified**; rules R1–R8 in "
        "`spatial_sam3/experiments/parser_eval.py`. "
        f"Confidence: high {conf.get('high', 0)}, medium {conf.get('medium', 0)}, low {conf.get('low', 0)}. "
        "Parser: `spatial_sam3.parser.parse` (rule-based, lexicon v1).",
        "",
        "Gold relation vs lexicon stratum:",
        "",
        "| lexicon \\ gold | " + " | ".join(RELATIONS) + " |",
        "|---|" + "---:|" * len(RELATIONS),
    ]
    ct = pd.crosstab(res["lexicon_relation"], res["gold_relation"])
    for lex in ("absolute", "ordinal", "relative"):
        lines.append(f"| {lex} | " + " | ".join(str(int(ct.loc[lex].get(r, 0))) for r in RELATIONS) + " |")

    lines += [
        "",
        "## Field accuracy (all rows where the field applies)",
        "",
        "| field | applies to | exact | lenient |",
        "|---|---|---:|---:|",
        f"| target | all | {_rate(res['target_full_ok'])} (full phrase) | {_rate(res['target_head_ok'])} (head noun) |",
        f"| relation type | all | {_rate(res['relation_ok'])} | {_rate(res['relation_lenient_ok'])} (abs ≡ ord-1 extreme) |",
        f"| directions | gold absolute/ordinal | {_rate(res['directions_ok'])} | |",
        f"| ordinal index | gold ordinal | {_rate(res['index_ok'])} | |",
        f"| relation phrase | gold relative | {_rate(res['phrase_ok'])} | |",
        f"| anchor | gold relative | {_rate(res['anchor_full_ok'])} (full phrase) | {_rate(res['anchor_head_ok'])} (head noun) |",
        f"| **parse correct** | all | {_rate(res['parse_strict_ok'])} (strict) | **{_rate(res['parse_ok'])}** (head nouns) |",
        f"| parse correct, relation lenient | all | | {_rate(res['parse_lenient_ok'])} |",
        "",
        "parse correct (head nouns) = target head + relation type + type-specific fields "
        "(directions; directions + index; anchor head). strict = full target and anchor phrases.",
        "",
        "## By gold relation type",
        "",
        "| gold relation | n | parse correct | strict | relation | target head | target full | directions | index | anchor head |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rel in RELATIONS:
        g = res[res["gold_relation"] == rel]
        lines.append(
            f"| {rel} | {len(g)} | {_rate(g['parse_ok'])} | {_rate(g['parse_strict_ok'])} | "
            f"{_rate(g['relation_ok'])} | {_rate(g['target_head_ok'])} | {_rate(g['target_full_ok'])} | "
            f"{_rate(g['directions_ok'])} | {_rate(g['index_ok'])} | {_rate(g['anchor_head_ok'])} |"
        )
    lines += ["", "By lexicon stratum (what the pipeline routes on):", "",
              "| lexicon relation | n | parse correct | strict | relation |", "|---|---:|---:|---:|---:|"]
    for rel in ("absolute", "ordinal", "relative"):
        g = res[res["lexicon_relation"] == rel]
        lines.append(f"| {rel} | {len(g)} | {_rate(g['parse_ok'])} | {_rate(g['parse_strict_ok'])} | {_rate(g['relation_ok'])} |")
    hc = res[res["confidence"] == "high"]
    lines += ["", f"High-confidence rows only (n = {len(hc)}): parse correct {_rate(hc['parse_ok'])}, strict {_rate(hc['parse_strict_ok'])}."]

    lines += ["", "Relation confusion (rows gold, columns parser):", "",
              "| gold \\ parser | " + " | ".join(RELATIONS) + " |", "|---|" + "---:|" * len(RELATIONS)]
    cm = pd.crosstab(res["gold_relation"], res["pred_relation"])
    for rel in RELATIONS:
        row = cm.loc[rel] if rel in cm.index else pd.Series(dtype=int)
        lines.append(f"| {rel} | " + " | ".join(str(int(row.get(c, 0))) for c in RELATIONS) + " |")

    gi = _gate_inputs()
    parser_rate = res["parse_ok"].mean()
    lo, hi = _wilson(int(res["parse_ok"].sum()), len(res))
    recall = gi["recall_ordrel"]
    lines += [
        "",
        "## Gate A-G1 (Track A candidates)",
        "",
        "Candidate recall and oracle gIoU from `results/lv_zs_dev.md` (plain-SAM3 candidates for the "
        "parsed target phrase, score ≥ 0.3, box-NMS 0.7). gIoU needed for $G = 0.70$ = "
        f"SAM3 + 0.70 · (Agent − SAM3) on the ordinal + relative rows of the Agent dev225 run "
        f"(n = {gi['n_agent']}: SAM3 {gi['sam3_agent_ordrel']:.3f}, Agent {gi['agent_ordrel']:.3f}).",
        "",
        "| check | measured | expectation | verdict |",
        "|---|---:|---:|---|",
        f"| parser (parse correct, head nouns; Wilson 95% CI) | {parser_rate:.3f} [{lo:.3f}, {hi:.3f}] (strict {res['parse_strict_ok'].mean():.3f}, relation-lenient {res['parse_lenient_ok'].mean():.3f}) | ≥ {EXPECT_PARSER:.2f} | {'PASS' if parser_rate >= EXPECT_PARSER else 'FAIL'} |",
        f"| candidate recall, ordinal + relative (n = {gi['n_ordrel']}) | {recall:.3f} | ≥ {EXPECT_RECALL:.2f} | {'PASS' if recall >= EXPECT_RECALL else 'FAIL'} |",
        f"| candidate recall, all spatial (n = {gi['n_all']}) | {gi['recall_all']:.3f} | ≥ {EXPECT_RECALL:.2f} | {'PASS' if gi['recall_all'] >= EXPECT_RECALL else 'FAIL'} |",
        f"| oracle gIoU, ordinal + relative | {gi['oracle_ordrel']:.3f} | > {gi['needed']:.3f} | {'PASS' if gi['oracle_ordrel'] > gi['needed'] else 'FAIL'} |",
        f"| oracle gIoU, all spatial | {gi['oracle_all']:.3f} | > {gi['needed']:.3f} | {'PASS' if gi['oracle_all'] > gi['needed'] else 'FAIL'} |",
    ]

    gold_by_key = gold.set_index(["dataset", "sent_id"])
    failing = res[~res["parse_strict_ok"]].copy()
    failing["tags"] = [
        _error_tags(r, gold_by_key.loc[(r.dataset, r.sent_id)]) for r in failing.itertuples(index=False)
    ] if len(failing) else []
    tag_rows: dict[str, list] = {}
    for r in failing.itertuples(index=False):
        for t in r.tags:
            tag_rows.setdefault(t, []).append(r)
    extra, missing = Counter(), Counter()
    for r in res.itertuples(index=False):
        g = gold_by_key.loc[(r.dataset, r.sent_id)]
        if g.gold_target:
            extra.update(t for t in _content(r.pred_target) if t not in _content(g.gold_target))
            missing.update(t for t in _content(g.gold_target) if t not in _content(r.pred_target))
    lines += [
        "",
        "## Systematic errors",
        "",
        f"Error tags over the {len(failing)} rows that fail the strict parse (a row can carry several tags). "
        "rows = tagged rows (of which failing the head-noun parse).",
        "",
        "| error | rows (head-noun fail) | examples (sentence → parser) |",
        "|---|---:|---|",
    ]
    for tag, rs in sorted(tag_rows.items(), key=lambda kv: -len(kv[1])):
        ex = "; ".join(
            f"`{r.sentence}` → target `{r.pred_target}`, {r.pred_relation}"
            + (f" {r.pred_directions}" if r.pred_directions else "")
            + (f" #{r.pred_index}" if pd.notna(r.pred_index) else "")
            + (f", anchor `{r.pred_anchor}`" if pd.notna(r.pred_anchor) else "")
            for r in rs[:MAX_EXAMPLES]
        )
        breaks = sum(not r.parse_ok for r in rs)
        lines.append(f"| {tag} | {len(rs)} ({breaks}) | {ex} |")
    lines += [
        "",
        "Words the parser leaves in the target (not in the gold target): "
        + ", ".join(f"`{w}` {c}" for w, c in extra.most_common(15)),
        "",
        "Gold target words the parser drops: " + ", ".join(f"`{w}` {c}" for w, c in missing.most_common(15)),
        "",
        "## All rows failing the head-noun parse",
        "",
        "| dataset | sent_id | sentence | gold | parser | conf. |",
        "|---|---:|---|---|---|---|",
    ]
    for r in res[~res["parse_ok"]].itertuples(index=False):
        g = gold_by_key.loc[(r.dataset, r.sent_id)]
        gold_txt = " ".join(
            filter(None, [f"`{g.gold_target}`", g.gold_relation, g.gold_directions, g.gold_index])
        )
        if g.gold_relation == "relative":
            gold_txt += f" `{g.gold_relation_phrase}` `{g.gold_anchor}`"
        pred_index = str(r.pred_index) if pd.notna(r.pred_index) else ""
        pred_txt = " ".join(filter(None, [f"`{r.pred_target}`", r.pred_relation, r.pred_directions, pred_index]))
        if r.pred_relation == "relative":
            pred_txt += f" `{r.pred_relation_phrase}` `{r.pred_anchor}`"
        lines.append(f"| {r.dataset} | {r.sent_id} | {r.sentence} | {gold_txt} | {pred_txt} | {r.confidence} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    gold = load_gold()
    res = judge(gold)
    OUT_MD.write_text(report(gold, res))
    print(OUT_MD.read_text())


if __name__ == "__main__":
    sample() if sys.argv[1:] == ["sample"] else main()
