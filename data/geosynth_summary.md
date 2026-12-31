# Templated geometric set (geosynth)

Built by `python -m spatial_sam3.data.geosynth build` (seed 0, deterministic); generation rules in the module docstring of `src/spatial_sam3/data/geosynth.py`. Source: COCO train2014 images used by no RefCOCO/+/g, Ref-L4 or custom-set split (id % 10 != 0): 46752 images; unambiguous candidate cases dev 10833 / test 10844. GT = the referent's COCO instance mask. Image-disjoint dev/test split by sha1 of the image id; leakage check (`splits.check_leakage`) passed. Relation type = lexicon v1 classification of the sentence (always equal to the template's). No method is trained or tuned on this set. `n_instances` counts every non-crowd instance of the target category (including ones below 1% of the image, which compete in the ambiguity checks but are never referents). Families with few unambiguous cases (rel-tb, abs-mid) are refilled from the other families of the same relation type, so relation types are balanced exactly and families approximately.

Files: `data/geosynth/expressions.csv` (one row per expression; join on `sent_id` within the benchmark `geosynth-dev` / `geosynth-test`), `data/geosynth/{dev,test}_ids.txt`.

## Counts

Images: dev 2134, test 2110; categories: 78.

### Per relation type

| relation | dev | test | total |
|---|---:|---:|---:|
| absolute | 1000 | 1000 | 2000 |
| ordinal | 1000 | 1000 | 2000 |
| relative | 1000 | 1000 | 2000 |

### Per template family and direction

| relation | family | direction | dev | test | total |
|---|---|---|---:|---:|---:|
| absolute | abs-lr | left | 217 | 217 | 434 |
| absolute | abs-lr | right | 216 | 217 | 433 |
| absolute | abs-mid | middle | 135 | 132 | 267 |
| absolute | abs-tb | bottom | 216 | 217 | 433 |
| absolute | abs-tb | top | 216 | 217 | 433 |
| ordinal | ord-extreme | left | 250 | 250 | 500 |
| ordinal | ord-extreme | right | 250 | 250 | 500 |
| ordinal | ord-second | left | 250 | 250 | 500 |
| ordinal | ord-second | right | 250 | 250 | 500 |
| relative | rel-lr | left | 201 | 205 | 406 |
| relative | rel-lr | right | 195 | 188 | 383 |
| relative | rel-near | near | 447 | 455 | 902 |
| relative | rel-tb | above | 50 | 55 | 105 |
| relative | rel-tb | below | 107 | 97 | 204 |

### Per template

| template_id | dev | test | total | template |
|---|---:|---:|---:|---|
| abs-lr:left:0 | 50 | 59 | 109 | the {x} on the left |
| abs-lr:left:1 | 55 | 51 | 106 | {x} on the left |
| abs-lr:left:2 | 54 | 59 | 113 | the left {x} |
| abs-lr:left:3 | 58 | 48 | 106 | left {x} |
| abs-lr:right:0 | 62 | 51 | 113 | the {x} on the right |
| abs-lr:right:1 | 48 | 53 | 101 | {x} on the right |
| abs-lr:right:2 | 58 | 57 | 115 | the right {x} |
| abs-lr:right:3 | 48 | 56 | 104 | right {x} |
| abs-mid:middle:0 | 36 | 26 | 62 | the {x} in the middle |
| abs-mid:middle:1 | 37 | 43 | 80 | the middle {x} |
| abs-mid:middle:2 | 27 | 30 | 57 | middle {x} |
| abs-mid:middle:3 | 35 | 33 | 68 | the center {x} |
| abs-tb:bottom:0 | 62 | 50 | 112 | the bottom {x} |
| abs-tb:bottom:1 | 53 | 54 | 107 | the {x} at the bottom |
| abs-tb:bottom:2 | 55 | 62 | 117 | the lower {x} |
| abs-tb:bottom:3 | 46 | 51 | 97 | bottom {x} |
| abs-tb:top:0 | 36 | 55 | 91 | the top {x} |
| abs-tb:top:1 | 57 | 63 | 120 | the {x} at the top |
| abs-tb:top:2 | 62 | 53 | 115 | the upper {x} |
| abs-tb:top:3 | 61 | 46 | 107 | top {x} |
| ord-extreme:left:0 | 64 | 67 | 131 | the leftmost {x} |
| ord-extreme:left:1 | 60 | 61 | 121 | leftmost {x} |
| ord-extreme:left:2 | 56 | 58 | 114 | the {x} on the far left |
| ord-extreme:left:3 | 70 | 64 | 134 | the first {x} from the left |
| ord-extreme:right:0 | 64 | 64 | 128 | the rightmost {x} |
| ord-extreme:right:1 | 59 | 63 | 122 | rightmost {x} |
| ord-extreme:right:2 | 56 | 63 | 119 | the {x} on the far right |
| ord-extreme:right:3 | 71 | 60 | 131 | the first {x} from the right |
| ord-second:left:0 | 56 | 69 | 125 | the second {x} from the left |
| ord-second:left:1 | 63 | 64 | 127 | second {x} from left |
| ord-second:left:2 | 68 | 61 | 129 | the 2nd {x} from the left |
| ord-second:left:3 | 63 | 56 | 119 | the {x} second from the left |
| ord-second:right:0 | 62 | 83 | 145 | the second {x} from the right |
| ord-second:right:1 | 52 | 44 | 96 | second {x} from right |
| ord-second:right:2 | 77 | 68 | 145 | the 2nd {x} from the right |
| ord-second:right:3 | 59 | 55 | 114 | the {x} second from the right |
| rel-lr:left:0 | 62 | 64 | 126 | the {x} left of the {y} |
| rel-lr:left:1 | 78 | 87 | 165 | the {x} to the left of the {y} |
| rel-lr:left:2 | 61 | 54 | 115 | {x} left of {y} |
| rel-lr:right:0 | 61 | 65 | 126 | the {x} right of the {y} |
| rel-lr:right:1 | 70 | 68 | 138 | the {x} to the right of the {y} |
| rel-lr:right:2 | 64 | 55 | 119 | {x} right of {y} |
| rel-near:near:0 | 91 | 92 | 183 | the {x} next to the {y} |
| rel-near:near:1 | 156 | 146 | 302 | the {x} closest to the {y} |
| rel-near:near:2 | 126 | 125 | 251 | the {x} nearest to the {y} |
| rel-near:near:3 | 74 | 92 | 166 | {x} beside the {y} |
| rel-tb:above:0 | 17 | 21 | 38 | the {x} above the {y} |
| rel-tb:above:1 | 13 | 15 | 28 | {x} above the {y} |
| rel-tb:above:2 | 20 | 19 | 39 | the {x} above {y} |
| rel-tb:below:0 | 34 | 41 | 75 | the {x} below the {y} |
| rel-tb:below:1 | 32 | 33 | 65 | the {x} under the {y} |
| rel-tb:below:2 | 41 | 23 | 64 | {x} below the {y} |

### Instances of the target category

| n_instances | dev | test | total |
|---:|---:|---:|---:|
| 2 | 990 | 1028 | 2018 |
| 3 | 602 | 651 | 1253 |
| 4 | 312 | 281 | 593 |
| 5 | 505 | 457 | 962 |
| 6 | 272 | 237 | 509 |
| 7 | 190 | 185 | 375 |
| 8 | 129 | 161 | 290 |

### Most frequent target categories

| category | dev | test | total |
|---|---:|---:|---:|
| person | 795 | 794 | 1589 |
| car | 250 | 273 | 523 |
| chair | 236 | 215 | 451 |
| cup | 133 | 96 | 229 |
| bowl | 84 | 90 | 174 |
| truck | 77 | 78 | 155 |
| bottle | 56 | 87 | 143 |
| traffic light | 58 | 70 | 128 |
| book | 66 | 55 | 121 |
| potted plant | 68 | 50 | 118 |
| bench | 49 | 56 | 105 |
| boat | 50 | 52 | 102 |
| broccoli | 52 | 46 | 98 |
| cow | 47 | 45 | 92 |
| motorcycle | 37 | 46 | 83 |

## Examples (first two per family in the test split)

| sent_id | image_id | ann_id | family | template_id | sentence | n_instances |
|---:|---:|---:|---|---|---|---:|
| 3000 | 643 | 83580 | rel-lr | rel-lr:left:2 | bottle left of tv | 2 |
| 3001 | 723 | 194125 | ord-extreme | ord-extreme:right:0 | the rightmost person | 4 |
| 3002 | 927 | 446541 | rel-near | rel-near:near:3 | person beside the skateboard | 8 |
| 3003 | 1431 | 1263446 | ord-second | ord-second:left:1 | second person from left | 8 |
| 3004 | 1431 | 1268387 | ord-extreme | ord-extreme:left:3 | the first person from the left | 8 |
| 3005 | 1501 | 589785 | abs-lr | abs-lr:right:2 | the right zebra | 2 |
| 3006 | 1518 | 356423 | rel-lr | rel-lr:left:1 | the car to the left of the broccoli | 2 |
| 3007 | 1518 | 356423 | rel-tb | rel-tb:below:0 | the car below the truck | 2 |
| 3008 | 1781 | 1915557 | ord-second | ord-second:right:2 | the 2nd broccoli from the right | 5 |
| 3009 | 1943 | 483560 | abs-lr | abs-lr:left:1 | person on the left | 5 |
| 3012 | 2369 | 464762 | abs-tb | abs-tb:top:1 | the person at the top | 3 |
| 3014 | 2446 | 433143 | rel-near | rel-near:near:1 | the person closest to the sports ball | 2 |
| 3016 | 2782 | 652914 | abs-mid | abs-mid:middle:2 | middle surfboard | 5 |
| 3020 | 3764 | 1895938 | rel-tb | rel-tb:below:1 | the spoon under the cake | 2 |
| 3025 | 4567 | 2125129 | abs-tb | abs-tb:bottom:0 | the bottom chair | 2 |
| 3041 | 8686 | 338238 | abs-mid | abs-mid:middle:3 | the center clock | 3 |
