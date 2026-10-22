# Parser accuracy on hand-labeled dev expressions (SPEC M1, gate A-G1)

Gold: `data/parser_gold.csv`, 120 RefCOCO/+/g dev spatial expressions (dev images, seed 0, 40 per lexicon relation type). **Labels written by the assistant, not user-verified**; rules R1–R8 in `spatial_sam3/experiments/parser_eval.py`. Confidence: high 100, medium 17, low 3. Parser: `spatial_sam3.parser.parse` (rule-based, lexicon v1).

Gold relation vs lexicon stratum:

| lexicon \ gold | absolute | ordinal | relative | none |
|---|---:|---:|---:|---:|
| absolute | 34 | 2 | 1 | 3 |
| ordinal | 0 | 39 | 1 | 0 |
| relative | 0 | 0 | 35 | 5 |

## Field accuracy (all rows where the field applies)

| field | applies to | exact | lenient |
|---|---|---:|---:|
| target | all | 0.817 (98/120) (full phrase) | 0.983 (118/120) (head noun) |
| relation type | all | 0.900 (108/120) | 0.917 (110/120) (abs ≡ ord-1 extreme) |
| directions | gold absolute/ordinal | 1.000 (75/75) | |
| ordinal index | gold ordinal | 1.000 (41/41) | |
| relation phrase | gold relative | 0.946 (35/37) | |
| anchor | gold relative | 0.730 (27/37) (full phrase) | 0.919 (34/37) (head noun) |
| **parse correct** | all | 0.717 (86/120) (strict) | **0.883 (106/120)** (head nouns) |
| parse correct, relation lenient | all | | 0.900 (108/120) |

parse correct (head nouns) = target head + relation type + type-specific fields (directions; directions + index; anchor head). strict = full target and anchor phrases.

## By gold relation type

| gold relation | n | parse correct | strict | relation | target head | target full | directions | index | anchor head |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| absolute | 34 | 1.000 (34/34) | 0.853 (29/34) | 1.000 (34/34) | 1.000 (34/34) | 0.853 (29/34) | 1.000 (34/34) | — | — |
| ordinal | 41 | 0.951 (39/41) | 0.805 (33/41) | 0.951 (39/41) | 1.000 (41/41) | 0.829 (34/41) | 1.000 (41/41) | 1.000 (41/41) | — |
| relative | 37 | 0.892 (33/37) | 0.649 (24/37) | 0.946 (35/37) | 0.973 (36/37) | 0.838 (31/37) | — | — | 0.919 (34/37) |
| none | 8 | 0.000 (0/8) | 0.000 (0/8) | 0.000 (0/8) | 0.875 (7/8) | 0.500 (4/8) | — | — | — |

By lexicon stratum (what the pipeline routes on):

| lexicon relation | n | parse correct | strict | relation |
|---|---:|---:|---:|---:|
| absolute | 40 | 0.850 (34/40) | 0.725 (29/40) | 0.850 (34/40) |
| ordinal | 40 | 0.975 (39/40) | 0.825 (33/40) | 0.975 (39/40) |
| relative | 40 | 0.825 (33/40) | 0.600 (24/40) | 0.875 (35/40) |

High-confidence rows only (n = 100): parse correct 0.940 (94/100), strict 0.800 (80/100).

Relation confusion (rows gold, columns parser):

| gold \ parser | absolute | ordinal | relative | none |
|---|---:|---:|---:|---:|
| absolute | 34 | 0 | 0 | 0 |
| ordinal | 2 | 39 | 0 | 0 |
| relative | 1 | 1 | 35 | 0 |
| none | 3 | 0 | 5 | 0 |

## Gate A-G1 (Track A candidates)

Candidate recall and oracle gIoU from `results/lv_zs_dev.md` (plain-SAM3 candidates for the parsed target phrase, score ≥ 0.3, box-NMS 0.7). gIoU needed for $G = 0.70$ = SAM3 + 0.70 · (Agent − SAM3) on the ordinal + relative rows of the Agent dev225 run (n = 150: SAM3 0.415, Agent 0.511).

| check | measured | expectation | verdict |
|---|---:|---:|---|
| parser (parse correct, head nouns; Wilson 95% CI) | 0.883 [0.814, 0.929] (strict 0.717, relation-lenient 0.900) | ≥ 0.90 | FAIL |
| candidate recall, ordinal + relative (n = 3217) | 0.649 | ≥ 0.90 | FAIL |
| candidate recall, all spatial (n = 4217) | 0.649 | ≥ 0.90 | FAIL |
| oracle gIoU, ordinal + relative | 0.653 | > 0.483 | PASS |
| oracle gIoU, all spatial | 0.668 | > 0.483 | PASS |

## Systematic errors

Error tags over the 34 rows that fail the strict parse (a row can carry several tags). rows = tagged rows (of which failing the head-noun parse).

| error | rows (head-noun fail) | examples (sentence → parser) |
|---|---:|---|
| target keeps non-target words | 16 (3) | `car on exttreme left partial car window showing` → target `car exttreme partial car window showing`, absolute left; `brown horse right side of of screen` → target `brown horse screen`, absolute right; `partial picture of person holding cake plate in front right` → target `partial person holding cake plate front`, absolute right; `the bananas dead center dead bottom` → target `bananas dead dead`, absolute center|bottom |
| lexicon false positive (non-spatial or viewer-depth use) | 8 (8) | `an open black lap top` → target `open black lap`, absolute top; `woamn in the red top` → target `woamn red`, absolute top; `a sandwich held in someone ' s left hand` → target `sandwich held someone s hand`, absolute left; `board closest to us` → target `board`, relative, anchor `us` |
| anchor phrase inexact | 7 (0) | `the woman behind the cake in the red black and white shirt` → target `woman`, relative, anchor `cake red black and white shirt`; `the plate in front of the woman in red who is holding her hand over one eye` → target `plate`, relative, anchor `woman red who holding her hand over eye`; `the apples between the stacks of green ones on each side` → target `apples`, relative, anchor `stacks green ones each`; `sheep behind sheep not black one` → target `sheep`, relative, anchor `sheep not black` |
| target drops gold words | 4 (3) | `woamn in the red top` → target `woamn red`, absolute top; `a sandwich held in someone ' s left hand` → target `sandwich held someone s hand`, absolute left; `the woman behind the cake in the red black and white shirt` → target `woman`, relative, anchor `cake red black and white shirt`; `black patterened pants black tshirt under white` → target `black patterened pants black tshirt`, relative, anchor `white` |
| anchor head wrong | 3 (3) | `plant right off bench in front` → target `plant off bench front`, absolute right; `a zebra eats from the right end of a trough` → target `zebra eats end trough`, ordinal right; `motorcycle next to the one with green tire` → target `motorcycle`, relative, anchor `with green tire` |
| extreme / ordinal wording not recognised | 2 (2) | `car on exttreme left partial car window showing` → target `car exttreme partial car window showing`, absolute left; `woman blond most right` → target `woman blond`, absolute right |
| relative phrase outside the lexicon | 2 (2) | `plant right off bench in front` → target `plant off bench front`, absolute right; `a zebra eats from the right end of a trough` → target `zebra eats end trough`, ordinal right |
| target head lost | 1 (1) | `an open black lap top` → target `open black lap`, absolute top |
| no-noun expression: target filled with other words | 1 (1) | `to the right of person sitting` → target `person sitting`, relative, anchor `person sitting` |

Words the parser leaves in the target (not in the gold target): `front` 5, `partial` 2, `dead` 2, `back` 2, `exttreme` 1, `window` 1, `showing` 1, `screen` 1, `closer` 1, `background` 1, `not` 1, `mirror` 1, `off` 1, `bench` 1, `eats` 1

Gold target words the parser drops: `top` 2, `white` 2, `left` 1, `red` 1, `black` 1, `shirt` 1, `under` 1

## All rows failing the head-noun parse

| dataset | sent_id | sentence | gold | parser | conf. |
|---|---:|---|---|---|---|
| refcocog | 42166 | an open black lap top | `open black lap top` none | `open black lap` absolute top | high |
| refcoco | 115009 | car on exttreme left partial car window showing | `car` ordinal left 1 | `car exttreme partial car window showing` absolute left | medium |
| refcoco | 45323 | woman blond most right | `woman blond` ordinal right 1 | `woman blond` absolute right | high |
| refcocog | 10431 | woamn in the red top | `woamn in the red top` none | `woamn red` absolute top | high |
| refcocog | 32772 | a sandwich held in someone ' s left hand | `sandwich held in someone ' s left hand` none | `sandwich held someone s hand` absolute left | medium |
| refcoco | 43958 | plant right off bench in front | `plant` relative `right off` `bench` | `plant off bench front` absolute right | medium |
| refcocog | 2061 | a zebra eats from the right end of a trough | `zebra` relative `right end of` `trough` | `zebra eats end trough` ordinal right | medium |
| refcoco+ | 58761 | motorcycle next to the one with green tire | `motorcycle` relative `next to` `one with green tire` | `motorcycle` relative `next to` `with green tire` | high |
| refcoco+ | 11972 | board closest to us | `board` none | `board` relative `closest to` `us` | medium |
| refcoco+ | 102890 | black patterened pants black tshirt under white | `black patterened pants black tshirt under white` none | `black patterened pants black tshirt` relative `under` `white` | high |
| refcoco+ | 115705 | duck closest to camera | `duck` none | `duck` relative `closest to` `camera` | medium |
| refcoco | 35826 | to the right of person sitting | `` relative `right of` `person sitting` | `person sitting` relative `right of` `person sitting` | high |
| refcoco | 109829 | pizza closest to us select the topright side | `pizza` none | `pizza` relative `closest to` `us select topright` | low |
| refcoco+ | 69094 | player in blue closest to us | `player in blue` none | `player blue` relative `closest to` `us` | medium |
