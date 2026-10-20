# SAM3-Sp B4 ablation on dev (prediction = top-1 query)

control = LoRA on text (rank 1) + fusion (rank 9) encoders only (SPEC B4 'SAM3 + fine-tuning only'); coord = + coordinate-aware fusion (L2); bidir = + gated bidirectional text encoder (L1); both = coord + gated bidir; bidir_hard = causal mask replaced by full attention (not identity at init). coord and gated bidir are exactly SAM3 at initialization (`results/sam3sp_checks.json`). Same data (all RefCOCO/+/g train expressions in synthetic-pool images), 3000 steps x <= 8 expressions, multi-positive referring loss + box/mask localization loss on matched queries, fp16. `<cond>_ablated` = the trained condition evaluated with coord_proj and bidir gates zeroed (its LoRA alone).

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

## Mask/box quality probe (150 dev images, spatial expressions; `sam3sp_mask_probe`)

| model | top1 mask IoU | oracle mask IoU | best-box query mask IoU | positives mean mask IoU | positives per expression | top1 is positive | top1 mask IoU when positive |
|---|---:|---:|---:|---:|---:|---:|---:|
| plain | 0.594 | 0.850 | 0.821 | 0.626 | 5.839 | 0.671 | 0.849 |
| b1d_text | 0.690 | 0.858 | 0.837 | 0.627 | 6.803 | 0.794 | 0.852 |
| b1d_fusion | 0.668 | 0.854 | 0.824 | 0.674 | 24.540 | 0.775 | 0.846 |
| sam3sp_v1:control | 0.561 | 0.724 | 0.580 | 0.395 | 11.656 | 0.771 | 0.704 |
| sam3sp:control | 0.712 | 0.877 | 0.867 | 0.856 | 139.978 | 0.791 | 0.876 |
| sam3sp:bidir | 0.726 | 0.877 | 0.867 | 0.860 | 142.582 | 0.813 | 0.876 |
| sam3sp:both | 0.689 | 0.873 | 0.863 | 0.850 | 132.081 | 0.763 | 0.877 |
| sam3sp:bidir_hard | 0.593 | 0.869 | 0.859 | 0.844 | 108.208 | 0.666 | 0.875 |
| sam3sp:coord | 0.707 | 0.869 | 0.856 | 0.847 | 137.820 | 0.787 | 0.877 |

## First sweep (v1 protocol: referring loss only, bidir = hard swap) — superseded

coord collapsed at step ~1,400 (fused memory drift → no query with box IoU ≥ 0.5 → no gradient for the rest of training); control's top-1 choice improved but its masks degraded (see the probe).

| method | trainable params | final loss | ord+rel gIoU | ord+rel instance choice | absolute gIoU | non-spatial gIoU | all spatial gIoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| plain SAM3 | — | — | 0.415 | 0.600 | 0.656 | 0.578 | 0.557 |
| v1 control | 495,872 | 0.586 | 0.421 | 0.681 | 0.633 | 0.553 | 0.547 |
| v1 coord | 890,624 | 1.686 | 0.000 | nan | 0.000 | 0.000 | 0.000 |
| v1 bidir | 495,872 | 1.085 | 0.294 | 0.491 | 0.568 | 0.485 | 0.456 |
| v1 both | 890,624 | 1.169 | 0.278 | 0.441 | 0.544 | 0.476 | 0.435 |
