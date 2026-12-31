# Does it hold for a second model? Grounding DINO tiny

## What carries over from SAM 3, and what does not

Development images, ordinal and relative expressions unless stated; 1e-3 with three seeds per variant.

**Carries over**

- *The queries say more about the referent than the score does.* Among instances of the right category, a linear probe on the frozen queries picks the referent in 59.4% of cases, the model's own score in 48.9% (+0.105 [+0.080, +0.129]; chance 31.6%).
- *Training on all instances does not fix this.* With category names as prompts, box IoU changes by +0.004 [-0.008, +0.017] and instance choice by +0.000 [-0.017, +0.018]. With expressions as prompts, instance choice falls by 0.033 [0.011, 0.054], and by 0.102 [0.089, 0.115] over all expressions.
- *Training on the referent does.* The softmax variant raises box IoU from 0.366 to 0.521 (+0.155 [+0.138, +0.173]) and instance choice from 0.454 to 0.610 (+0.156 [+0.132, +0.180]). Both referent variants improve instance choice in every seed.
- *After softmax training the own score is slightly better than the probe on the untrained queries*: 0.622 against 0.594, +0.028 [+0.006, +0.048]. At 3e-4 (one seed) the difference is not significant.

**Does not carry over, or only in part**

- *The probe is much weaker than for SAM 3* (59.4% against 76.4%), which suggests that this model encodes the referent less completely. On ordinal expressions it reaches 45.6%.
- *Much of the probe's accuracy can be matched without the decoder queries.* A probe that sees only the box geometry and the text reaches 55.5%. The query probe is ahead by 0.039 [0.011, 0.068] overall; the lead comes from relative expressions (+0.128 [+0.080, +0.175]), and on absolute ones there is none (-0.006 [-0.043, +0.031]).
- *The loss matters more than for SAM 3.* The focal variant is behind the softmax variant by 0.107 [0.097, 0.116] in box IoU and 0.060 [0.048, 0.073] in instance choice. In one of its three seeds at 1e-3 the boxes degrade gradually (box IoU of the best query 0.930 to 0.654), which accounts for part of the box IoU gap. Without that seed focal is still behind: 0.448 against 0.520 (seeds 1 and 2), and 0.426 (two seeds) against 0.523 (one seed) at 3e-4.

**Cautions.** The names/all variant also trains with fewer prompts per step. "Best" learning rates rest on one or two seeds at 3e-4 and mostly differ by less than the spread over seeds. All results are on RefCOCO-style expressions, on images from the split used to choose the learning rate.

## Setup

- **Model.** `IDEA-Research/grounding-dino-tiny` (Swin-T, 900 queries). Its training data are Objects365, GoldG and Cap4M; RefCOCO/+/g are not among them (mmdetection `configs/grounding_dino/README.md`; the Grounding DINO paper, arXiv 2303.05499, lists its RefC-trained variants separately). It is trained to return every object that matches the text.
- **Score of a query.** The model's standard one: the maximum over text tokens of the query-token logits. The prompt is the full expression in lower case, closed by a period; periods and question marks inside it are removed, because the model reads them as separators between phrases.
- **Metrics.** Box IoU of the top query with the referent's box. Instance choice: of the cases where the top query covers (IoU >= 0.5) an instance of the right category, the share where it is the referent.
- **Own score of an instance.** The highest score of any query on it (IoU >= 0.5, each query assigned to the instance it overlaps most). Using only the best-overlapping query instead makes the own score look worse than it is, because the confident query is often a near-duplicate.
- **Probe.** As `linear_probes`: spatial dev expressions with at least two non-crowd instances of the category and a localized referent, softmax over the candidates, 70/30 split by image, 300 full-batch AdamW steps.
- **Training.** LoRA on all linear layers of the BERT text encoder (rank 1, 165,888 parameters) and of the six text-image fusion ("feature enhancer") layers (rank 3, 338,688), 504,576 in total; everything else frozen, dropout off. 3,000 steps, one training image with up to 8 expressions each; names/all sees each category of the image once, so fewer prompts per step. AdamW without weight decay, one-cycle schedule (5% warm-up), bf16 autocast; evaluation in fp32. Losses as in `training.py` without the mask terms: classification + 2 L1 + GIoU, on the final decoder layer only.
- **Learning rate.** One rate for both parameter groups, chosen on the softmax variant only (table 3). As that may favor this variant, every variant was also trained at 3e-4.
- **Intervals.** 95%, 2,000 paired bootstrap resamples of dev images. With several seeds an expression counts with its mean over seeds, so the intervals do not cover the choice of seed. No evaluation images were used.
- One RTX 5090 per run; about 31 minutes of training (names/all: 11).

## Check: untrained model against published zero-shot accuracy

| dataset | expressions (all dev) | Acc@0.5, dev | published P@1 |
| --- | --- | --- | --- |
| refcoco | 8678 | 51.8 | val 50.8, testA 57.5, testB 45.0 |
| refcoco+ | 8666 | 52.4 | val 51.6, testA 57.2, testB 46.4 |
| refcocog | 5970 | 61.6 | val 60.4, test 59.7 |

## 1. Untrained model, dev expressions of `baseline_dev`

| relation | n | mean box IoU | Acc@0.5 | instance choice | wrong instance | best query's box IoU |
| --- | --- | --- | --- | --- | --- | --- |
| all | 9865 | 0.458 | 0.449 | 0.548 | 0.370 | 0.930 |
| non-spatial | 2000 | 0.605 | 0.619 | 0.747 | 0.209 | 0.934 |
| absolute | 4648 | 0.458 | 0.452 | 0.523 | 0.412 | 0.934 |
| ordinal | 893 | 0.299 | 0.280 | 0.323 | 0.587 | 0.925 |
| relative | 2324 | 0.392 | 0.361 | 0.516 | 0.340 | 0.921 |
| ord.+rel. | 3217 | 0.366 | 0.339 | 0.454 | 0.408 | 0.922 |

## 2. Linear probe on frozen final decoder queries

| top-1 among same-category instances | all | absolute | ordinal | relative |
| --- | --- | --- | --- | --- |
| test expressions | 2363 | 1409 | 237 | 717 |
| chance | 0.316 [0.297, 0.335] | 0.328 [0.307, 0.347] | 0.210 [0.186, 0.239] | 0.329 [0.309, 0.350] |
| own score | 0.489 [0.465, 0.517] | 0.502 [0.474, 0.532] | 0.333 [0.265, 0.407] | 0.516 [0.471, 0.565] |
| own score, best-overlapping query only | 0.396 [0.372, 0.421] | 0.408 [0.377, 0.438] | 0.249 [0.194, 0.308] | 0.421 [0.383, 0.462] |
| own score, best-overlapping query, mean over tokens | 0.398 [0.374, 0.423] | 0.406 [0.375, 0.436] | 0.236 [0.182, 0.294] | 0.435 [0.397, 0.476] |
| geometry, linear | 0.379 [0.354, 0.406] | 0.393 [0.363, 0.423] | 0.253 [0.194, 0.313] | 0.392 [0.349, 0.439] |
| geometry x prompt | 0.555 [0.526, 0.584] | 0.606 [0.574, 0.638] | 0.414 [0.352, 0.482] | 0.501 [0.452, 0.549] |
| query, linear | 0.594 [0.567, 0.622] | 0.600 [0.572, 0.630] | 0.456 [0.387, 0.531] | 0.629 [0.582, 0.673] |
| query x prompt | 0.563 [0.537, 0.591] | 0.598 [0.568, 0.628] | 0.430 [0.354, 0.507] | 0.538 [0.496, 0.581] |
| **query, linear − own score** | +0.105 [+0.080, +0.129] | +0.098 [+0.070, +0.127] | +0.122 [+0.044, +0.202] | +0.113 [+0.064, +0.159] |
| **query, linear − own score, best-overlapping query only** | +0.198 [+0.169, +0.226] | +0.192 [+0.156, +0.227] | +0.207 [+0.132, +0.290] | +0.208 [+0.162, +0.254] |
| **query, linear − geometry x prompt** | +0.039 [+0.011, +0.068] | -0.006 [-0.043, +0.031] | +0.042 [-0.038, +0.126] | +0.128 [+0.080, +0.175] |


Actual overall top query on the referent, among test expressions where it lands on the category: all 0.509 (n = 1916), absolute 0.530 (n = 1216), ordinal 0.365 (n = 211), relative 0.517 (n = 489), ord.+rel. 0.471 (n = 700)

## 3. Learning-rate check (softmax variant only, dev subset)

| peak learning rate | steps | n ord.+rel. | box IoU, ord.+rel. | box IoU, all |
| --- | --- | --- | --- | --- |
| 0.0001 | 500 | 598 | 0.426 | 0.496 |
| 0.0003 | 500 | 598 | 0.482 | 0.535 |
| 0.001 | 500 | 598 | 0.496 | 0.546 |
| 0.003 | 500 | 598 | 0.485 | 0.527 |

## 4. What counts as correct during training

Best: the rate with the higher mean box IoU on ord.+rel. dev expressions. ± is the standard deviation over seeds.

| training prompts / correct answer | learning rate | seeds | box IoU, ord.+rel. | box IoU, absolute | box IoU, non-spatial | box IoU, all | Acc@0.5, ord.+rel. | instance choice, ord.+rel. | instance choice, all | best query's box IoU, all |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| untrained | – | – | 0.366 | 0.458 | 0.605 | 0.458 | 0.339 | 0.454 | 0.548 | 0.930 |
| category names / all instances (focal) | 0.001 (best) | 3 | 0.370 ± 0.009 | 0.426 ± 0.015 | 0.550 ± 0.023 | 0.433 ± 0.011 | 0.372 ± 0.015 | 0.454 ± 0.013 | 0.528 ± 0.005 | 0.913 ± 0.004 |
| category names / all instances (focal) | 0.0003 | 1 | 0.342 | 0.429 | 0.581 | 0.432 | 0.334 | 0.435 | 0.541 | 0.909 |
| expressions / all instances (focal) | 0.001 (best) | 3 | 0.359 ± 0.004 | 0.373 ± 0.007 | 0.441 ± 0.002 | 0.382 ± 0.005 | 0.379 ± 0.009 | 0.421 ± 0.009 | 0.447 ± 0.009 | 0.906 ± 0.024 |
| expressions / all instances (focal) | 0.0003 | 1 | 0.351 | 0.376 | 0.464 | 0.386 | 0.372 | 0.414 | 0.456 | 0.903 |
| expressions / the referent (focal) | 0.001 | 3 | 0.415 ± 0.058 | 0.439 ± 0.065 | 0.587 ± 0.088 | 0.461 ± 0.067 | 0.459 ± 0.073 | 0.549 ± 0.024 | 0.603 ± 0.019 | 0.836 ± 0.158 |
| expressions / the referent (focal) | 0.0003 (best) | 2 | 0.426 ± 0.018 | 0.466 ± 0.015 | 0.625 ± 0.014 | 0.485 ± 0.016 | 0.473 ± 0.013 | 0.537 ± 0.003 | 0.600 ± 0.000 | 0.907 ± 0.028 |
| expressions / the referent (softmax) | 0.001 | 3 | 0.521 ± 0.005 | 0.557 ± 0.005 | 0.723 ± 0.006 | 0.579 ± 0.001 | 0.560 ± 0.008 | 0.610 ± 0.006 | 0.669 ± 0.007 | 0.931 ± 0.003 |
| expressions / the referent (softmax) | 0.0003 (best) | 1 | 0.523 | 0.547 | 0.723 | 0.575 | 0.552 | 0.600 | 0.655 | 0.934 |


Difference to the untrained model:

| training prompts / correct answer | learning rate | box IoU, ord.+rel. | box IoU, absolute | box IoU, non-spatial | box IoU, all | Acc@0.5, ord.+rel. | instance choice, ord.+rel. | instance choice, all |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| category names / all instances (focal) | 0.001 (best) | +0.004 [-0.008, +0.017] | -0.032 [-0.042, -0.021] | -0.055 [-0.070, -0.041] | -0.025 [-0.032, -0.018] | +0.033 [+0.018, +0.049] | +0.000 [-0.017, +0.018] | -0.021 [-0.031, -0.011] |
| category names / all instances (focal) | 0.0003 | -0.023 [-0.036, -0.012] | -0.028 [-0.038, -0.018] | -0.024 [-0.037, -0.012] | -0.026 [-0.032, -0.019] | -0.005 [-0.020, +0.010] | -0.018 [-0.036, -0.001] | -0.008 [-0.017, +0.002] |
| expressions / all instances (focal) | 0.001 (best) | -0.007 [-0.022, +0.008] | -0.085 [-0.098, -0.072] | -0.164 [-0.183, -0.146] | -0.075 [-0.085, -0.066] | +0.040 [+0.022, +0.060] | -0.033 [-0.054, -0.011] | -0.102 [-0.115, -0.089] |
| expressions / all instances (focal) | 0.0003 | -0.015 [-0.032, +0.001] | -0.082 [-0.095, -0.068] | -0.141 [-0.162, -0.121] | -0.072 [-0.083, -0.062] | +0.033 [+0.011, +0.054] | -0.039 [-0.065, -0.016] | -0.093 [-0.107, -0.079] |
| expressions / the referent (focal) | 0.001 | +0.049 [+0.033, +0.063] | -0.019 [-0.030, -0.007] | -0.018 [-0.035, -0.003] | +0.003 [-0.005, +0.012] | +0.120 [+0.100, +0.139] | +0.096 [+0.074, +0.118] | +0.055 [+0.043, +0.068] |
| expressions / the referent (focal) | 0.0003 (best) | +0.060 [+0.041, +0.077] | +0.008 [-0.004, +0.021] | +0.020 [+0.002, +0.036] | +0.027 [+0.018, +0.037] | +0.134 [+0.110, +0.157] | +0.083 [+0.057, +0.108] | +0.051 [+0.038, +0.065] |
| expressions / the referent (softmax) | 0.001 | +0.155 [+0.138, +0.173] | +0.100 [+0.088, +0.112] | +0.117 [+0.101, +0.133] | +0.121 [+0.112, +0.131] | +0.222 [+0.199, +0.245] | +0.156 [+0.132, +0.180] | +0.120 [+0.107, +0.133] |
| expressions / the referent (softmax) | 0.0003 (best) | +0.157 [+0.138, +0.175] | +0.089 [+0.076, +0.103] | +0.118 [+0.101, +0.134] | +0.117 [+0.107, +0.127] | +0.214 [+0.190, +0.237] | +0.146 [+0.123, +0.170] | +0.107 [+0.094, +0.120] |


Differences between variants, all at 1e-3:

| contrast | box IoU, ord.+rel. | box IoU, absolute | box IoU, non-spatial | box IoU, all | Acc@0.5, ord.+rel. | instance choice, ord.+rel. | instance choice, all |
| --- | --- | --- | --- | --- | --- | --- | --- |
| expressions / the referent (softmax) − category names / all instances (focal) | +0.151 [+0.136, +0.165] | +0.131 [+0.121, +0.142] | +0.172 [+0.159, +0.186] | +0.146 [+0.139, +0.154] | +0.188 [+0.169, +0.206] | +0.156 [+0.137, +0.175] | +0.141 [+0.131, +0.151] |
| expressions / the referent (focal) − category names / all instances (focal) | +0.044 [+0.033, +0.055] | +0.013 [+0.004, +0.022] | +0.037 [+0.024, +0.049] | +0.028 [+0.022, +0.034] | +0.087 [+0.070, +0.102] | +0.096 [+0.079, +0.112] | +0.076 [+0.068, +0.085] |
| expressions / the referent (softmax) − expressions / the referent (focal) | +0.107 [+0.097, +0.116] | +0.118 [+0.110, +0.127] | +0.135 [+0.125, +0.146] | +0.118 [+0.113, +0.124] | +0.102 [+0.089, +0.114] | +0.060 [+0.048, +0.073] | +0.065 [+0.058, +0.071] |
| expressions / all instances (focal) − category names / all instances (focal) | -0.011 [-0.022, +0.000] | -0.053 [-0.064, -0.044] | -0.109 [-0.125, -0.093] | -0.051 [-0.058, -0.044] | +0.007 [-0.007, +0.022] | -0.033 [-0.048, -0.017] | -0.081 [-0.091, -0.072] |


Does training close the gap to the probe? Test expressions of the probe; linear probe on the untrained queries: 0.594.

| training prompts / correct answer | learning rate | own score picks the referent | change | top query on the referent, if on the category | change | own score − probe |
| --- | --- | --- | --- | --- | --- | --- |
| untrained | – | 0.489 | – | 0.509 | – | -0.105 [-0.129, -0.080] |
| category names / all instances (focal) | 0.001 (best) | 0.491 | +0.002 [-0.016, +0.018] | 0.500 | -0.008 [-0.029, +0.012] | -0.104 [-0.125, -0.083] |
| category names / all instances (focal) | 0.0003 | 0.499 | +0.010 [-0.006, +0.027] | 0.495 | -0.014 [-0.035, +0.008] | -0.098 [-0.122, -0.072] |
| expressions / all instances (focal) | 0.001 (best) | 0.421 | -0.068 [-0.092, -0.045] | 0.425 | -0.084 [-0.110, -0.058] | -0.175 [-0.200, -0.150] |
| expressions / all instances (focal) | 0.0003 | 0.428 | -0.061 [-0.087, -0.037] | 0.437 | -0.071 [-0.100, -0.045] | -0.168 [-0.195, -0.139] |
| expressions / the referent (focal) | 0.001 | 0.572 | +0.083 [+0.062, +0.104] | 0.559 | +0.051 [+0.026, +0.075] | -0.030 [-0.050, -0.011] |
| expressions / the referent (focal) | 0.0003 (best) | 0.554 | +0.065 [+0.042, +0.089] | 0.560 | +0.051 [+0.025, +0.079] | -0.043 [-0.062, -0.023] |
| expressions / the referent (softmax) | 0.001 | 0.622 | +0.133 [+0.108, +0.159] | 0.634 | +0.125 [+0.096, +0.154] | +0.028 [+0.006, +0.048] |
| expressions / the referent (softmax) | 0.0003 (best) | 0.608 | +0.118 [+0.094, +0.144] | 0.621 | +0.112 [+0.085, +0.140] | +0.014 [-0.009, +0.037] |


The own score as a chooser on all dev expressions with at least two instances of the category:

| training prompts / correct answer | learning rate | all | non-spatial | absolute | ordinal | relative | ord.+rel. |
| --- | --- | --- | --- | --- | --- | --- | --- |
| untrained | – | 0.532 | 0.719 | 0.506 | 0.290 | 0.517 | 0.454 |
| category names / all instances (focal) | 0.001 (best) | 0.523 | 0.693 | 0.501 | 0.333 | 0.493 | 0.449 |
| category names / all instances (focal) | 0.0003 | 0.541 | 0.751 | 0.515 | 0.304 | 0.502 | 0.447 |
| expressions / all instances (focal) | 0.001 (best) | 0.439 | 0.504 | 0.431 | 0.310 | 0.449 | 0.411 |
| expressions / all instances (focal) | 0.0003 | 0.445 | 0.545 | 0.432 | 0.291 | 0.444 | 0.401 |
| expressions / the referent (focal) | 0.001 | 0.619 | 0.787 | 0.580 | 0.420 | 0.626 | 0.567 |
| expressions / the referent (focal) | 0.0003 (best) | 0.589 | 0.767 | 0.560 | 0.407 | 0.564 | 0.520 |
| expressions / the referent (softmax) | 0.001 | 0.654 | 0.823 | 0.624 | 0.453 | 0.646 | 0.592 |
| expressions / the referent (softmax) | 0.0003 (best) | 0.638 | 0.814 | 0.602 | 0.441 | 0.635 | 0.581 |


Per seed:

| training prompts / correct answer | learning rate | seed | box IoU, ord.+rel. | box IoU, absolute | box IoU, non-spatial | box IoU, all | Acc@0.5, ord.+rel. | instance choice, ord.+rel. | instance choice, all |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| category names / all instances (focal) | 0.001 (best) | 0 | 0.361 | 0.440 | 0.562 | 0.439 | 0.355 | 0.439 | 0.532 |
| category names / all instances (focal) | 0.001 (best) | 1 | 0.371 | 0.410 | 0.524 | 0.420 | 0.378 | 0.459 | 0.522 |
| category names / all instances (focal) | 0.001 (best) | 2 | 0.379 | 0.428 | 0.565 | 0.439 | 0.384 | 0.463 | 0.530 |
| category names / all instances (focal) | 0.0003 | 0 | 0.342 | 0.429 | 0.581 | 0.432 | 0.334 | 0.435 | 0.541 |
| expressions / all instances (focal) | 0.001 (best) | 0 | 0.361 | 0.375 | 0.444 | 0.385 | 0.373 | 0.420 | 0.449 |
| expressions / all instances (focal) | 0.001 (best) | 1 | 0.354 | 0.365 | 0.439 | 0.376 | 0.375 | 0.412 | 0.436 |
| expressions / all instances (focal) | 0.001 (best) | 2 | 0.362 | 0.378 | 0.442 | 0.386 | 0.390 | 0.431 | 0.454 |
| expressions / all instances (focal) | 0.0003 | 0 | 0.351 | 0.376 | 0.464 | 0.386 | 0.372 | 0.414 | 0.456 |
| expressions / the referent (focal) | 0.001 | 0 | 0.348 | 0.364 | 0.485 | 0.384 | 0.377 | 0.538 | 0.595 |
| expressions / the referent (focal) | 0.001 | 1 | 0.453 | 0.478 | 0.641 | 0.502 | 0.518 | 0.576 | 0.625 |
| expressions / the referent (focal) | 0.001 | 2 | 0.443 | 0.475 | 0.635 | 0.497 | 0.482 | 0.533 | 0.590 |
| expressions / the referent (focal) | 0.0003 (best) | 0 | 0.413 | 0.456 | 0.615 | 0.474 | 0.464 | 0.535 | 0.599 |
| expressions / the referent (focal) | 0.0003 (best) | 1 | 0.438 | 0.477 | 0.635 | 0.496 | 0.482 | 0.538 | 0.600 |
| expressions / the referent (softmax) | 0.001 | 0 | 0.524 | 0.560 | 0.716 | 0.580 | 0.569 | 0.617 | 0.676 |
| expressions / the referent (softmax) | 0.001 | 1 | 0.516 | 0.561 | 0.726 | 0.580 | 0.555 | 0.606 | 0.669 |
| expressions / the referent (softmax) | 0.001 | 2 | 0.524 | 0.551 | 0.725 | 0.578 | 0.557 | 0.607 | 0.661 |
| expressions / the referent (softmax) | 0.0003 (best) | 0 | 0.523 | 0.547 | 0.723 | 0.575 | 0.552 | 0.600 | 0.655 |


Training losses (first 100 → mean of the last 500 steps):

| training prompts / correct answer | learning rate | seed | classification | box L1 | box GIoU | time |
| --- | --- | --- | --- | --- | --- | --- |
| category names / all instances (focal) | 0.001 (best) | 0 | 0.901 → 0.114 | 0.185 → 0.135 | 0.343 → 0.235 | 11 min |
| category names / all instances (focal) | 0.001 (best) | 1 | 0.866 → 0.141 | 0.176 → 0.165 | 0.349 → 0.267 | 11 min |
| category names / all instances (focal) | 0.001 (best) | 2 | 0.911 → 0.099 | 0.182 → 0.126 | 0.346 → 0.233 | 11 min |
| category names / all instances (focal) | 0.0003 | 0 | 1.084 → 0.096 | 0.174 → 0.097 | 0.327 → 0.201 | 11 min |
| expressions / all instances (focal) | 0.001 (best) | 0 | 0.773 → 0.142 | 0.219 → 0.087 | 0.385 → 0.184 | 31 min |
| expressions / all instances (focal) | 0.001 (best) | 1 | 0.765 → 0.129 | 0.209 → 0.124 | 0.387 → 0.244 | 31 min |
| expressions / all instances (focal) | 0.001 (best) | 2 | 0.783 → 0.192 | 0.222 → 0.174 | 0.386 → 0.283 | 31 min |
| expressions / all instances (focal) | 0.0003 | 0 | 0.929 → 0.153 | 0.213 → 0.121 | 0.374 → 0.236 | 31 min |
| expressions / the referent (focal) | 0.001 | 0 | 0.766 → 0.357 | 0.223 → 0.338 | 0.385 → 0.445 | 31 min |
| expressions / the referent (focal) | 0.001 | 1 | 0.765 → 0.221 | 0.219 → 0.129 | 0.392 → 0.237 | 31 min |
| expressions / the referent (focal) | 0.001 | 2 | 0.782 → 0.227 | 0.223 → 0.104 | 0.386 → 0.203 | 31 min |
| expressions / the referent (focal) | 0.0003 (best) | 0 | 0.917 → 0.264 | 0.220 → 0.147 | 0.377 → 0.271 | 31 min |
| expressions / the referent (focal) | 0.0003 (best) | 1 | 0.922 → 0.229 | 0.211 → 0.118 | 0.374 → 0.221 | 31 min |
| expressions / the referent (softmax) | 0.001 | 0 | 1.572 → 0.570 | 0.211 → 0.129 | 0.363 → 0.240 | 31 min |
| expressions / the referent (softmax) | 0.001 | 1 | 1.615 → 0.568 | 0.201 → 0.127 | 0.357 → 0.232 | 31 min |
| expressions / the referent (softmax) | 0.001 | 2 | 1.761 → 0.576 | 0.209 → 0.120 | 0.359 → 0.219 | 31 min |
| expressions / the referent (softmax) | 0.0003 (best) | 0 | 1.872 → 0.597 | 0.218 → 0.137 | 0.372 → 0.252 | 31 min |
