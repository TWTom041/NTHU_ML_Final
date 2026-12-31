# SAM3-Sp: architectural additions and objectives on dev (prediction = top-1 query)

control = LoRA on text (rank 1) + fusion (rank 9) encoders only (this is SAM3-Sp); coord = + coordinate-aware fusion; bidir = + gated bidirectional text encoder; both = coord + gated bidir; bidir_hard = causal mask replaced by full attention (not identity at init). coord and gated bidir are exactly SAM3 at initialization (`results/sam3sp_checks.json`). Same data (all RefCOCO/+/g train expressions in synthetic-pool images), 3000 steps x <= 8 expressions, multi-positive referring loss + box/mask localization loss on matched queries, fp16. `<cond>_ablated` = the trained condition evaluated with coord_proj and bidir gates zeroed (its LoRA alone).

## Overview

| method | trainable params | final loss | ord+rel gIoU | ord+rel instance choice | absolute gIoU | non-spatial gIoU | all spatial gIoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| plain SAM3 | — | — | 0.415 | 0.600 | 0.656 | 0.578 | 0.557 |
| control | 495,872 | 0.901 | 0.564 | 0.692 | 0.789 | 0.714 | 0.697 |
| coord | 890,624 | 0.973 | 0.541 | 0.660 | 0.778 | 0.693 | 0.681 |
| bidir | 495,896 | 0.879 | 0.571 | 0.701 | 0.791 | 0.712 | 0.701 |
| both | 890,648 | 0.935 | 0.537 | 0.657 | 0.773 | 0.676 | 0.677 |
| bidir_hard | 495,872 | 1.504 | 0.361 | 0.511 | 0.681 | 0.586 | 0.550 |
| coord_ablated | 890,624 | 0.973 | 0.542 | 0.662 | 0.775 | 0.694 | 0.680 |
| bidir_ablated | 495,896 | 0.879 | 0.571 | 0.701 | 0.791 | 0.711 | 0.701 |
| both_ablated | 890,648 | 0.935 | 0.544 | 0.670 | 0.770 | 0.680 | 0.678 |

## Paired gIoU differences (mean over the same expressions, 95% bootstrap interval)

| comparison | ordinal + relative | absolute | non-spatial |
|---|---|---|---|
| control − plain SAM3 | +0.148 [+0.135, +0.162] | +0.133 [+0.124, +0.142] | +0.136 [+0.119, +0.152] |
| coord − plain SAM3 | +0.126 [+0.112, +0.140] | +0.122 [+0.113, +0.132] | +0.115 [+0.098, +0.132] |
| bidir − plain SAM3 | +0.155 [+0.141, +0.170] | +0.135 [+0.126, +0.144] | +0.134 [+0.118, +0.149] |
| both − plain SAM3 | +0.122 [+0.108, +0.136] | +0.117 [+0.108, +0.127] | +0.098 [+0.080, +0.115] |
| bidir_hard − plain SAM3 | -0.055 [-0.072, -0.037] | +0.025 [+0.014, +0.038] | +0.008 [-0.013, +0.028] |
| coord − control | -0.023 [-0.033, -0.012] | -0.011 [-0.017, -0.005] | -0.021 [-0.033, -0.008] |
| bidir − control | +0.007 [-0.002, +0.017] | +0.002 [-0.003, +0.006] | -0.002 [-0.012, +0.008] |
| both − control | -0.026 [-0.037, -0.015] | -0.016 [-0.022, -0.010] | -0.038 [-0.051, -0.025] |
| bidir_hard − control | -0.203 [-0.219, -0.187] | -0.108 [-0.117, -0.098] | -0.128 [-0.145, -0.111] |
| bidir − bidir_hard | +0.210 [+0.193, +0.226] | +0.109 [+0.100, +0.119] | +0.126 [+0.109, +0.143] |
| coord − coord_ablated | -0.001 [-0.011, +0.008] | +0.004 [-0.002, +0.009] | -0.000 [-0.012, +0.011] |
| bidir − bidir_ablated | +0.000 [-0.001, +0.002] | -0.000 [-0.001, +0.001] | +0.001 [-0.001, +0.003] |
| both − both_ablated | -0.007 [-0.017, +0.002] | +0.003 [-0.003, +0.008] | -0.004 [-0.015, +0.008] |

## gIoU per dataset x relation

| method | refcoco abs | refcoco ord | refcoco rel | refcoco non | refcoco+ abs | refcoco+ ord | refcoco+ rel | refcoco+ non | refcocog abs | refcocog ord | refcocog rel | refcocog non |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| n | 3961 | 771 | 497 | 449 | 62 | 33 | 755 | 1004 | 625 | 89 | 1072 | 547 |
| plain SAM3 | 0.660 | 0.497 | 0.361 | 0.596 | 0.399 | 0.173 | 0.267 | 0.525 | 0.656 | 0.556 | 0.482 | 0.662 |
| control | 0.801 | 0.659 | 0.518 | 0.760 | 0.537 | 0.232 | 0.418 | 0.679 | 0.736 | 0.642 | 0.623 | 0.740 |
| coord | 0.790 | 0.637 | 0.472 | 0.727 | 0.511 | 0.183 | 0.397 | 0.660 | 0.726 | 0.621 | 0.610 | 0.727 |
| bidir | 0.803 | 0.647 | 0.543 | 0.759 | 0.568 | 0.212 | 0.440 | 0.673 | 0.734 | 0.643 | 0.626 | 0.746 |
| both | 0.786 | 0.620 | 0.471 | 0.724 | 0.496 | 0.287 | 0.418 | 0.640 | 0.720 | 0.651 | 0.591 | 0.702 |
| bidir_hard | 0.723 | 0.514 | 0.259 | 0.672 | 0.498 | 0.313 | 0.271 | 0.606 | 0.431 | 0.468 | 0.353 | 0.478 |

## Use of the new components

coord usage = per fusion layer, mean token norm of coord_proj(query_pos) / mean token norm of the content query norm2(tgt) it is added to (50 dev images). Gates = tanh(g_l) per text layer (0 = causal, 1 = full attention).

| condition | coord usage, layers 1–6 | gate tanh(g), layers 1–24 |
|---|---|---|
| coord | 1.20, 1.11, 1.32, 1.42, 1.64, 1.36 | — |
| bidir | — | 0.04, 0.01, 0.01, 0.02, 0.02, 0.00, 0.04, -0.01, 0.04, -0.06, -0.05, 0.02, -0.02, -0.01, 0.02, -0.05, 0.01, -0.01, 0.02, 0.03, -0.01, -0.03, 0.05, 0.05 |
| both | 1.12, 1.31, 1.49, 1.62, 1.53, 1.50 | 0.03, -0.01, 0.02, 0.01, -0.00, -0.06, 0.02, 0.03, 0.02, -0.07, -0.01, 0.02, 0.01, 0.02, 0.01, -0.03, -0.04, -0.00, -0.00, -0.03, -0.04, -0.05, 0.00, -0.01 |
| coord_cf | 1.26, 1.30, 1.31, 1.93, 1.56, 0.77 | — |
| bidir_cf | — | 0.02, -0.01, 0.00, 0.01, -0.03, -0.03, 0.02, 0.02, -0.00, -0.02, 0.01, 0.04, 0.01, 0.00, 0.00, -0.03, -0.03, 0.00, -0.00, 0.04, -0.01, -0.04, 0.02, 0.01 |
| coord_staged | 1.81, 1.72, 1.96, 2.33, 2.40, 2.88 | — |
| bidir_staged | — | 0.02, 0.00, -0.02, 0.02, -0.04, -0.07, 0.02, -0.03, 0.00, -0.13, -0.03, -0.02, 0.07, -0.01, 0.07, -0.02, 0.03, 0.04, 0.08, 0.03, -0.01, 0.07, 0.02, 0.18 |

## Referring vs exhaustive objective, first runs (same LoRA, data, steps, localization loss)

**These are not the runs of the paper.** The paper's table uses three seeds per variant, in `results/gpu4/`. There, `exhaustive` has an ord+rel gIoU of 0.331 (seeds 0 to 2: 0.322, 0.329, 0.342) and an instance choice of 0.402. The `exhaustive` row below (0.294) is our first run, from October 2026: one seed on a Tesla V100. The recorded settings (seed, steps, learning rates, loss, LoRA ranks) are the same as for seed 0 in `results/gpu4/`, which ran on an RTX 5090. Training is not bit-identical between runs, and this variant varies more than `control`; a second V100 run (`results/sam3sp_exhaustive_s2.json`, seed 2) lies within the range of the newer seeds. All runs are far below plain SAM3.

Interpretation rule (fixed before the run): if the exhaustive objective gains little on ordinal + relative while the referring objective gains a lot, the objective is the binding constraint. We later withdrew this reading: with every instance marked as correct, insensitivity to relation words is close to built in. 'top-1 on category' = top-1 is an instance of the referent's category (correct + wrong instance).

| method | trainable params | final loss | ord+rel gIoU | ord+rel instance choice | absolute gIoU | non-spatial gIoU | all spatial gIoU | ord+rel top-1 on category |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| plain SAM3 | — | — | 0.415 | 0.600 | 0.656 | 0.578 | 0.557 | 0.769 |
| control (referring) | 495,872 | 0.901 | 0.564 | 0.692 | 0.789 | 0.714 | 0.697 | 0.923 |
| exhaustive (detect all) | 495,872 | 0.609 | 0.294 | 0.363 | 0.378 | 0.348 | 0.343 | 0.901 |

| comparison | ordinal + relative | absolute | non-spatial |
|---|---|---|---|
| exhaustive (detect all) − plain SAM3 | -0.121 [-0.139, -0.104] | -0.278 [-0.292, -0.263] | -0.230 [-0.253, -0.207] |
| control (referring) − plain SAM3 | +0.148 [+0.135, +0.162] | +0.133 [+0.124, +0.142] | +0.136 [+0.119, +0.152] |
| control (referring) − exhaustive (detect all) | +0.270 [+0.253, +0.285] | +0.412 [+0.398, +0.425] | +0.366 [+0.344, +0.387] |

| method | refcoco abs | refcoco ord | refcoco rel | refcoco non | refcoco+ abs | refcoco+ ord | refcoco+ rel | refcoco+ non | refcocog abs | refcocog ord | refcocog rel | refcocog non |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| n | 3961 | 771 | 497 | 449 | 62 | 33 | 755 | 1004 | 625 | 89 | 1072 | 547 |
| plain SAM3 | 0.660 | 0.497 | 0.361 | 0.596 | 0.399 | 0.173 | 0.267 | 0.525 | 0.656 | 0.556 | 0.482 | 0.662 |
| control (referring) | 0.801 | 0.659 | 0.518 | 0.760 | 0.537 | 0.232 | 0.418 | 0.679 | 0.736 | 0.642 | 0.623 | 0.740 |
| exhaustive (detect all) | 0.371 | 0.306 | 0.185 | 0.318 | 0.328 | 0.323 | 0.221 | 0.313 | 0.424 | 0.308 | 0.386 | 0.438 |

## Second attempt: counterfactual hard negatives (`*_cf`) and staged training (`*_staged`)

`*_cf`: for expressions with left/right/top/bottom/upper/lower(-most) words whose referent's category has >= 2 instances, the swapped prompt gets an unlikelihood term -log(1 - p(original referent's queries)). `*_staged`: first 1,000 steps only the new parameters (LoRA frozen), then 2,000 joint steps with LoRA lr / 3. `*_ablated`: trained model evaluated with coord_proj and bidir gates zeroed.

| method | trainable params | final loss | ord+rel gIoU | ord+rel instance choice | absolute gIoU | non-spatial gIoU | all spatial gIoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| plain SAM3 | — | — | 0.415 | 0.600 | 0.656 | 0.578 | 0.557 |
| control | 495,872 | 0.901 | 0.564 | 0.692 | 0.789 | 0.714 | 0.697 |
| control_cf | 495,872 | 1.126 | 0.558 | 0.687 | 0.778 | 0.710 | 0.688 |
| coord_cf | 890,624 | 1.076 | 0.551 | 0.680 | 0.776 | 0.694 | 0.684 |
| bidir_cf | 495,896 | 1.180 | 0.547 | 0.678 | 0.778 | 0.704 | 0.684 |
| coord_staged | 890,624 | 1.051 | 0.511 | 0.637 | 0.759 | 0.653 | 0.657 |
| bidir_staged | 495,896 | 1.049 | 0.525 | 0.653 | 0.772 | 0.677 | 0.671 |
| coord_cf_ablated | 890,624 | 1.076 | 0.556 | 0.685 | 0.781 | 0.694 | 0.689 |
| bidir_cf_ablated | 495,896 | 1.180 | 0.548 | 0.679 | 0.778 | 0.704 | 0.684 |
| coord_staged_ablated | 890,624 | 1.051 | 0.505 | 0.639 | 0.737 | 0.638 | 0.642 |
| bidir_staged_ablated | 495,896 | 1.049 | 0.523 | 0.651 | 0.772 | 0.677 | 0.670 |

| comparison | ordinal + relative | absolute | non-spatial |
|---|---|---|---|
| control_cf − control | -0.006 [-0.016, +0.004] | -0.011 [-0.017, -0.005] | -0.004 [-0.014, +0.006] |
| coord_cf − control | -0.013 [-0.024, -0.001] | -0.013 [-0.019, -0.006] | -0.020 [-0.032, -0.008] |
| bidir_cf − control | -0.016 [-0.027, -0.006] | -0.011 [-0.017, -0.005] | -0.010 [-0.020, +0.001] |
| coord_staged − control | -0.053 [-0.066, -0.040] | -0.030 [-0.037, -0.024] | -0.061 [-0.075, -0.047] |
| bidir_staged − control | -0.039 [-0.049, -0.028] | -0.017 [-0.023, -0.012] | -0.037 [-0.048, -0.026] |
| coord_cf − control_cf | -0.007 [-0.018, +0.005] | -0.002 [-0.007, +0.004] | -0.016 [-0.028, -0.004] |
| bidir_cf − control_cf | -0.010 [-0.021, -0.000] | -0.000 [-0.005, +0.005] | -0.006 [-0.018, +0.005] |
| coord_cf − coord_cf_ablated | -0.005 [-0.015, +0.005] | -0.005 [-0.011, +0.001] | -0.001 [-0.011, +0.010] |
| bidir_cf − bidir_cf_ablated | -0.001 [-0.003, +0.001] | -0.000 [-0.001, +0.000] | -0.000 [-0.002, +0.002] |
| coord_staged − coord_staged_ablated | +0.006 [-0.005, +0.018] | +0.022 [+0.015, +0.029] | +0.014 [+0.001, +0.027] |
| bidir_staged − bidir_staged_ablated | +0.002 [-0.000, +0.004] | -0.000 [-0.002, +0.001] | -0.000 [-0.002, +0.002] |

| method | refcoco abs | refcoco ord | refcoco rel | refcoco non | refcoco+ abs | refcoco+ ord | refcoco+ rel | refcoco+ non | refcocog abs | refcocog ord | refcocog rel | refcocog non |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| n | 3961 | 771 | 497 | 449 | 62 | 33 | 755 | 1004 | 625 | 89 | 1072 | 547 |
| plain SAM3 | 0.660 | 0.497 | 0.361 | 0.596 | 0.399 | 0.173 | 0.267 | 0.525 | 0.656 | 0.556 | 0.482 | 0.662 |
| control | 0.801 | 0.659 | 0.518 | 0.760 | 0.537 | 0.232 | 0.418 | 0.679 | 0.736 | 0.642 | 0.623 | 0.740 |
| control_cf | 0.794 | 0.653 | 0.505 | 0.758 | 0.579 | 0.268 | 0.426 | 0.680 | 0.699 | 0.626 | 0.609 | 0.726 |
| coord_cf | 0.790 | 0.622 | 0.518 | 0.752 | 0.538 | 0.192 | 0.416 | 0.660 | 0.713 | 0.655 | 0.612 | 0.708 |
| bidir_cf | 0.793 | 0.635 | 0.499 | 0.749 | 0.557 | 0.227 | 0.409 | 0.677 | 0.704 | 0.638 | 0.606 | 0.716 |
| coord_staged | 0.770 | 0.591 | 0.454 | 0.700 | 0.465 | 0.261 | 0.381 | 0.608 | 0.720 | 0.582 | 0.572 | 0.695 |
| bidir_staged | 0.784 | 0.608 | 0.473 | 0.720 | 0.506 | 0.189 | 0.392 | 0.638 | 0.723 | 0.602 | 0.588 | 0.714 |

## Mask/box quality probe (150 dev images, spatial expressions; `sam3sp_mask_probe`)

| model | top1 mask IoU | oracle mask IoU | best-box query mask IoU | positives mean mask IoU | positives per expression | top1 is positive | top1 mask IoU when positive |
|---|---:|---:|---:|---:|---:|---:|---:|
| plain | 0.594 | 0.850 | 0.821 | 0.626 | 5.839 | 0.671 | 0.849 |
| component_ft_text | 0.690 | 0.858 | 0.837 | 0.627 | 6.803 | 0.794 | 0.852 |
| component_ft_fusion | 0.668 | 0.854 | 0.824 | 0.674 | 24.540 | 0.775 | 0.846 |
| sam3sp_v1:control | 0.561 | 0.724 | 0.580 | 0.395 | 11.656 | 0.771 | 0.704 |
| sam3sp:control | 0.712 | 0.877 | 0.867 | 0.856 | 139.978 | 0.791 | 0.876 |
| sam3sp:bidir | 0.726 | 0.877 | 0.867 | 0.860 | 142.582 | 0.813 | 0.876 |
| sam3sp:both | 0.689 | 0.873 | 0.863 | 0.850 | 132.081 | 0.763 | 0.877 |
| sam3sp:bidir_hard | 0.593 | 0.869 | 0.859 | 0.844 | 108.208 | 0.666 | 0.875 |
| sam3sp:coord | 0.707 | 0.869 | 0.856 | 0.847 | 137.820 | 0.787 | 0.877 |
| sam3sp:exhaustive | 0.350 | 0.864 | 0.857 | 0.853 | 71.366 | 0.392 | 0.879 |
| sam3sp:coord_staged | 0.669 | 0.867 | 0.855 | 0.836 | 109.212 | 0.763 | 0.860 |
| sam3sp:bidir_staged | 0.707 | 0.869 | 0.854 | 0.845 | 131.575 | 0.798 | 0.872 |

## Counterfactual prompt sensitivity (`sam3sp_cf_probe`; 5345 dev expressions with a swappable direction word and >= 2 instances of the referent's category; box IoU >= 0.5)

| model | original top-1 = referent | swapped top-1 = referent | swapped top-1 = other instance | flip | original correct |
|---|---:|---:|---:|---:|
| plain | 0.712 | 0.144 | 0.667 | 0.826 |
| sam3sp:control | 0.857 | 0.120 | 0.774 | 0.877 |
| sam3sp:control_cf | 0.842 | 0.042 | 0.806 | 0.970 |
| sam3sp:coord_cf | 0.841 | 0.041 | 0.809 | 0.970 |
| sam3sp:bidir_cf | 0.840 | 0.049 | 0.814 | 0.963 |
| sam3sp:coord | 0.845 | 0.143 | 0.762 | 0.847 |
| sam3sp:bidir | 0.860 | 0.123 | 0.777 | 0.874 |
| sam3sp:exhaustive | 0.432 | 0.376 | 0.550 | 0.165 |

## First sweep (v1 protocol: referring loss only, bidir = hard swap) — superseded

coord collapsed at step ~1,400 (fused memory drift → no query with box IoU ≥ 0.5 → no gradient for the rest of training); control's top-1 choice improved but its masks degraded (see the probe).

| method | trainable params | final loss | ord+rel gIoU | ord+rel instance choice | absolute gIoU | non-spatial gIoU | all spatial gIoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| plain SAM3 | — | — | 0.415 | 0.600 | 0.656 | 0.578 | 0.557 |
| v1 control | 495,872 | 0.586 | 0.421 | 0.681 | 0.633 | 0.553 | 0.547 |
| v1 coord | 890,624 | 1.686 | 0.000 | nan | 0.000 | 0.000 | 0.000 |
| v1 bidir | 495,872 | 1.085 | 0.294 | 0.491 | 0.568 | 0.485 | 0.456 |
| v1 both | 890,624 | 1.169 | 0.278 | 0.441 | 0.544 | 0.476 | 0.435 |
