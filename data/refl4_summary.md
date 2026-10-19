# Ref-L4 spatial subsets (lexicon v1)

Source: `JierunChen/Ref-L4` (`ref-l4-val.parquet`, `ref-l4-test.parquet`, `images.tar.gz`). Built by `spatial_sam3.data.refl4` -> `$DATA_ROOT/refl4/expressions.parquet`.

## What Ref-L4 provides

- 45341 captions (13420 val, 31921 test) on 9735 images, 18653 distinct objects, 442 source category ids (`ori_category_id`: COCO and Objects365 ids; Ref-L4's evaluator maps COCO ids onto Objects365's 365 classes).
- Ground truth is a **box only** (`bbox` [x, y, w, h], pixels). Images come from COCO train2014 (`coco_*`, the RefCOCO/+/g val/test images) and Objects365 (`o365_*`).
- COCO-sourced rows: `bbox_id` = `coco_<COCO annotation id>`; every box equals the COCO annotation box (tolerance 1.0 px, asserted), so the COCO instance mask is attached as `segmentation`. Objects365 rows have no mask.
- val and test annotate the **same objects** with different captions: 8900 of 10311 val objects and 6963 images also appear in test.
- Evaluation: **box IoU** of the top-1 query box vs the GT box on every row (Ref-L4's own protocol is box Acc@0.5); **mask IoU** additionally on the COCO-sourced subset only.

## Spatial subsets per split and relation type

`spatial in SAM3 context`: the relation type is still detected in the part of the caption SAM3 encodes (first 30 BPE tokens).

| split | source | expressions | spatial | relative | ordinal | absolute | non-spatial | spatial in SAM3 context |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| val | coco | 8483 | 6852 | 3953 | 425 | 2474 | 1631 | 6592 |
| val | o365 | 4937 | 3350 | 2128 | 145 | 1077 | 1587 | 3315 |
| val | all | 13420 | 10202 | 6081 | 570 | 3551 | 3218 | 9907 |
| test | coco | 19889 | 16073 | 9401 | 1054 | 5618 | 3816 | 15528 |
| test | o365 | 12032 | 8291 | 5163 | 345 | 2783 | 3741 | 8205 |
| test | all | 31921 | 24364 | 14564 | 1399 | 8401 | 7557 | 23733 |

Relation type = highest-priority type (relative > ordinal > absolute) with a lexicon match. Ref-L4 captions are long, so most contain some relation word:

| relation | captions | most frequent matched phrases (share of captions) |
|---|---:|---|
| relative | 20645 | `behind` 18%, `right of` 11%, `left of` 11%, `next to` 10%, `near` 10%, `in front of` 8%, `above` 7%, `against` 6% |
| ordinal | 1969 | `second` 30%, `far right` 22%, `from the left` 18%, `far left` 16%, `from the right` 13%, `leftmost` 13%, `third` 7%, `rightmost` 6% |
| absolute | 11952 | `right` 45%, `left` 40%, `top` 12%, `center` 9%, `bottom` 8%, `middle` 6%, `lower` 5%, `upper` 4% |

## Expression length

SAM3 tokens include SOT/EOT; SAM3 truncates prompts longer than 32 tokens.

| split | subset | n | words mean | words median | words p90 | words max | SAM3 tokens mean | truncated at 32 tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| val | all | 13420 | 24.3 | 23 | 34 | 107 | 30.5 | 36.2% |
| val | spatial | 10202 | 25.2 | 24 | 35 | 107 | 31.5 | 40.2% |
| val | relative | 6081 | 25.2 | 24 | 35 | 95 | 31.4 | 39.8% |
| val | ordinal | 570 | 25.3 | 24 | 35 | 65 | 31.8 | 41.4% |
| val | absolute | 3551 | 25.3 | 24 | 35 | 107 | 31.6 | 40.8% |
| val | non-spatial | 3218 | 21.1 | 20 | 30 | 65 | 27.2 | 23.2% |
| test | all | 31921 | 24.2 | 23 | 34 | 117 | 30.4 | 36.1% |
| test | spatial | 24364 | 25.2 | 24 | 35 | 117 | 31.4 | 40.2% |
| test | relative | 14564 | 25.2 | 24 | 35 | 117 | 31.4 | 39.8% |
| test | ordinal | 1399 | 25.1 | 25 | 35 | 63 | 31.6 | 42.6% |
| test | absolute | 8401 | 25.2 | 24 | 35 | 77 | 31.4 | 40.5% |
| test | non-spatial | 7557 | 21.0 | 20 | 30 | 89 | 27.1 | 22.8% |

## Leakage (SPEC D4)

Ref-L4 COCO images: 6502. Overlap with our image splits: eval (RefCOCO/+/g val/test) 6502, dev 0, synth_pool 0. `splits.check_leakage` treats every Ref-L4 COCO image as an evaluation image.
