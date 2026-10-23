# Gap closure G (SPEC A1), A1b, A2, S1

G = (gIoU_method - gIoU_SAM3) / (gIoU_Agent - gIoU_SAM3)

on the identical sample (`data/agent_sample.csv`, 200 spatial expressions per RefCOCO/+/g
split, seed 0; only expressions with a finished Agent session), per split and pooled. 95% CIs:
paired bootstrap over expressions (2,000 resamples, seed 0; pooled rows resample within each
split); G resamples whose denominator is <= 0.01 are dropped and their share is reported.

A1   (amended SPEC §2, 2026-10-22) per split: G >= 0.70 where the Agent's gain over SAM3 on the
       split sample is > 0.02, otherwise method gIoU >= Agent gIoU on that sample; and pooled G >= 0.70
  A1b  gIoU on ordinal + relative expressions, union of the 8 full RefCOCO/+/g splits: Δ vs SAM3 >= +0.05
  A2   Ref-L4 spatial subset (val + test): box gIoU strictly above SAM3 (mask gIoU on COCO rows secondary)
  S1   median single-stream latency on data/latency_sample.csv: Agent / method >= 5
  B-G3 SAM3-Sp latency within 1.5x of SAM3

## A1 — gap closure on the Agent sample (1600 / 1600 sessions)

gIoU on the sample (identical expressions for every method), G per split and pooled; the amended A1 rule is applied in the verdict table below.

| split | n | SAM3 | Agent | Agent − SAM3 | rules | rules-rel | lv-zs | lvft-ordrel | laya-text-ft | hybrid | sam3sp | final | G rules [95% CI] | G rules-rel [95% CI] | G lv-zs [95% CI] | G lvft-ordrel [95% CI] | G laya-text-ft [95% CI] | G hybrid [95% CI] | G sam3sp [95% CI] | G final [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|---|---|---|---|
| refcoco-val | 200 | 0.622 | 0.631 | 0.009 | 0.570 | 0.619 | 0.566 | 0.636 | 0.574 | 0.579 | 0.758 | 0.755 | n/a (Agent − SAM3 = +0.009) | n/a (Agent − SAM3 = +0.009) | n/a (Agent − SAM3 = +0.009) | n/a (Agent − SAM3 = +0.009) | n/a (Agent − SAM3 = +0.009) | n/a (Agent − SAM3 = +0.009) | n/a (Agent − SAM3 = +0.009) | n/a (Agent − SAM3 = +0.009) |
| refcoco-testA | 200 | 0.594 | 0.636 | 0.042 | 0.523 | 0.594 | 0.556 | 0.625 | 0.580 | 0.549 | 0.777 | 0.776 | -1.69 [-6.66, -0.20] (83% resamples kept) | 0.00 [-0.40, 0.36] (84% resamples kept) | -0.91 [-3.65, -0.04] (83% resamples kept) | 0.76 [0.07, 2.62] (83% resamples kept) | -0.34 [-2.13, 0.47] (83% resamples kept) | -1.07 [-4.71, 0.23] (84% resamples kept) | 4.39 [1.86, 14.51] (84% resamples kept) | 4.38 [1.93, 13.58] (84% resamples kept) |
| refcoco-testB | 200 | 0.671 | 0.638 | -0.034 | 0.593 | 0.668 | 0.642 | 0.664 | 0.661 | 0.597 | 0.766 | 0.766 | n/a (Agent − SAM3 = -0.034) | n/a (Agent − SAM3 = -0.034) | n/a (Agent − SAM3 = -0.034) | n/a (Agent − SAM3 = -0.034) | n/a (Agent − SAM3 = -0.034) | n/a (Agent − SAM3 = -0.034) | n/a (Agent − SAM3 = -0.034) | n/a (Agent − SAM3 = -0.034) |
| refcoco+-val | 200 | 0.274 | 0.429 | 0.155 | 0.352 | 0.356 | 0.250 | 0.391 | 0.330 | 0.391 | 0.443 | 0.483 | 0.51 [0.21, 0.95] | 0.53 [0.27, 0.96] | -0.15 [-0.74, 0.19] | 0.75 [0.40, 1.39] | 0.36 [-0.01, 0.80] | 0.76 [0.40, 1.39] | 1.09 [0.68, 1.88] | 1.35 [0.90, 2.24] |
| refcoco+-testA | 200 | 0.298 | 0.409 | 0.110 | 0.307 | 0.316 | 0.231 | 0.322 | 0.355 | 0.318 | 0.464 | 0.493 | 0.08 [-0.49, 0.47] | 0.16 [-0.25, 0.59] | -0.60 [-2.36, -0.07] | 0.22 [-0.46, 0.77] | 0.52 [0.08, 1.30] | 0.18 [-0.49, 0.75] | 1.50 [0.88, 3.58] | 1.76 [1.09, 4.67] |
| refcoco+-testB | 200 | 0.317 | 0.465 | 0.148 | 0.376 | 0.387 | 0.273 | 0.393 | 0.358 | 0.377 | 0.423 | 0.448 | 0.40 [0.13, 0.81] | 0.47 [0.24, 0.95] | -0.30 [-1.14, 0.10] | 0.51 [0.16, 0.95] | 0.27 [-0.12, 0.62] | 0.40 [0.02, 0.80] | 0.72 [0.35, 1.27] | 0.88 [0.49, 1.59] |
| refcocog-val | 200 | 0.528 | 0.627 | 0.100 | 0.504 | 0.528 | 0.469 | 0.555 | 0.538 | 0.527 | 0.679 | 0.666 | -0.24 [-1.48, 0.23] | 0.01 [-0.65, 0.45] | -0.60 [-2.25, -0.02] | 0.27 [-0.25, 0.82] | 0.11 [-0.63, 0.59] | -0.01 [-1.14, 0.49] | 1.51 [0.97, 3.62] | 1.38 [0.85, 3.35] |
| refcocog-test | 200 | 0.492 | 0.569 | 0.077 | 0.510 | 0.495 | 0.397 | 0.513 | 0.487 | 0.537 | 0.638 | 0.636 | 0.23 [-0.78, 1.10] | 0.03 [-0.94, 0.63] | -1.24 [-6.23, -0.37] | 0.26 [-0.49, 1.14] | -0.07 [-1.21, 0.50] | 0.58 [-0.13, 2.09] | 1.88 [1.02, 5.95] | 1.87 [1.04, 6.16] |
| pooled | 1600 | 0.475 | 0.550 | 0.076 | 0.467 | 0.495 | 0.423 | 0.512 | 0.485 | 0.485 | 0.618 | 0.628 | -0.10 [-0.37, 0.11] | 0.28 [0.13, 0.46] | -0.68 [-1.16, -0.39] | 0.50 [0.31, 0.76] | 0.14 [-0.07, 0.35] | 0.13 [-0.15, 0.35] | 1.90 [1.50, 2.65] | 2.02 [1.58, 2.82] |
| pooled absolute | 618 | 0.666 | 0.647 | -0.019 | 0.593 | 0.666 | 0.666 | 0.666 | 0.666 | 0.593 | 0.780 | 0.780 | n/a (Agent − SAM3 = -0.019) | n/a (Agent − SAM3 = -0.019) | n/a (Agent − SAM3 = -0.019) | n/a (Agent − SAM3 = -0.019) | n/a (Agent − SAM3 = -0.019) | n/a (Agent − SAM3 = -0.019) | n/a (Agent − SAM3 = -0.019) | n/a (Agent − SAM3 = -0.019) |
| pooled ordinal | 132 | 0.472 | 0.590 | 0.118 | 0.466 | 0.472 | 0.270 | 0.470 | 0.344 | 0.466 | 0.645 | 0.645 | -0.05 [-0.99, 0.44] | 0.00 [0.00, 0.00] | -1.70 [-5.80, -0.73] | -0.02 [-1.11, 0.48] | -1.09 [-3.94, -0.31] | -0.05 [-0.97, 0.51] | 1.47 [0.93, 3.58] | 1.47 [0.91, 3.22] |
| pooled relative | 850 | 0.336 | 0.474 | 0.138 | 0.375 | 0.375 | 0.270 | 0.407 | 0.376 | 0.408 | 0.497 | 0.514 | 0.29 [0.14, 0.44] | 0.28 [0.14, 0.43] | -0.48 [-0.84, -0.23] | 0.52 [0.33, 0.72] | 0.29 [0.11, 0.47] | 0.52 [0.34, 0.72] | 1.16 [0.93, 1.51] | 1.29 [1.05, 1.66] |
| pooled ordinal+relative | 982 | 0.354 | 0.490 | 0.135 | 0.388 | 0.388 | 0.270 | 0.416 | 0.372 | 0.416 | 0.517 | 0.532 | 0.25 [0.10, 0.39] | 0.25 [0.12, 0.39] | -0.62 [-1.01, -0.37] | 0.45 [0.28, 0.64] | 0.13 [-0.07, 0.30] | 0.46 [0.28, 0.64] | 1.20 [0.98, 1.52] | 1.31 [1.08, 1.66] |

### A1 verdict (amended SPEC §2: per split G ≥ 0.70 where the Agent's gain over SAM3 is > 0.02, otherwise method gIoU ≥ Agent gIoU; and pooled G ≥ 0.70)

| check | rule | rules | rules-rel | lv-zs | lvft-ordrel | laya-text-ft | hybrid | sam3sp | final |
|---|---|---|---|---|---|---|---|---|---|
| refcoco-val | method ≥ Agent (Agent gain ≤ 0.02) | Δ vs Agent -0.060 FAIL | Δ vs Agent -0.011 FAIL | Δ vs Agent -0.065 FAIL | Δ vs Agent +0.006 PASS | Δ vs Agent -0.057 FAIL | Δ vs Agent -0.052 FAIL | Δ vs Agent +0.128 PASS | Δ vs Agent +0.125 PASS |
| refcoco-testA | G ≥ 0.7 | G -1.69 FAIL | G 0.00 FAIL | G -0.91 FAIL | G 0.76 PASS | G -0.34 FAIL | G -1.07 FAIL | G 4.39 PASS | G 4.38 PASS |
| refcoco-testB | method ≥ Agent (Agent gain ≤ 0.02) | Δ vs Agent -0.045 FAIL | Δ vs Agent +0.030 PASS | Δ vs Agent +0.004 PASS | Δ vs Agent +0.026 PASS | Δ vs Agent +0.023 PASS | Δ vs Agent -0.041 FAIL | Δ vs Agent +0.128 PASS | Δ vs Agent +0.128 PASS |
| refcoco+-val | G ≥ 0.7 | G 0.51 FAIL | G 0.53 FAIL | G -0.15 FAIL | G 0.75 PASS | G 0.36 FAIL | G 0.76 PASS | G 1.09 PASS | G 1.35 PASS |
| refcoco+-testA | G ≥ 0.7 | G 0.08 FAIL | G 0.16 FAIL | G -0.60 FAIL | G 0.22 FAIL | G 0.52 FAIL | G 0.18 FAIL | G 1.50 PASS | G 1.76 PASS |
| refcoco+-testB | G ≥ 0.7 | G 0.40 FAIL | G 0.47 FAIL | G -0.30 FAIL | G 0.51 FAIL | G 0.27 FAIL | G 0.40 FAIL | G 0.72 PASS | G 0.88 PASS |
| refcocog-val | G ≥ 0.7 | G -0.24 FAIL | G 0.01 FAIL | G -0.60 FAIL | G 0.27 FAIL | G 0.11 FAIL | G -0.01 FAIL | G 1.51 PASS | G 1.38 PASS |
| refcocog-test | G ≥ 0.7 | G 0.23 FAIL | G 0.03 FAIL | G -1.24 FAIL | G 0.26 FAIL | G -0.07 FAIL | G 0.58 FAIL | G 1.88 PASS | G 1.87 PASS |
| pooled | pooled G ≥ 0.7 | G -0.10 FAIL | G 0.28 FAIL | G -0.68 FAIL | G 0.50 FAIL | G 0.14 FAIL | G 0.13 FAIL | G 1.90 PASS | G 2.02 PASS |
| A1 overall | all checks | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | PASS | PASS |


### Method − Agent gIoU on the same sample (paired bootstrap)

| split | n | rules − Agent [95% CI] | rules-rel − Agent [95% CI] | lv-zs − Agent [95% CI] | lvft-ordrel − Agent [95% CI] | laya-text-ft − Agent [95% CI] | hybrid − Agent [95% CI] | sam3sp − Agent [95% CI] | final − Agent [95% CI] |
|---|---:|---|---|---|---|---|---|---|---|
| refcoco-val | 200 | -0.060 [-0.127, +0.008] | -0.011 [-0.066, +0.043] | -0.065 [-0.123, -0.005] | +0.006 [-0.049, +0.059] | -0.057 [-0.117, +0.003] | -0.052 [-0.116, +0.014] | +0.128 [+0.076, +0.180] | +0.125 [+0.072, +0.176] |
| refcoco-testA | 200 | -0.112 [-0.179, -0.050] | -0.041 [-0.104, +0.023] | -0.080 [-0.146, -0.011] | -0.010 [-0.074, +0.049] | -0.056 [-0.120, +0.010] | -0.086 [-0.153, -0.021] | +0.141 [+0.088, +0.197] | +0.141 [+0.086, +0.198] |
| refcoco-testB | 200 | -0.045 [-0.110, +0.023] | +0.030 [-0.030, +0.087] | +0.004 [-0.057, +0.063] | +0.026 [-0.032, +0.081] | +0.023 [-0.033, +0.079] | -0.041 [-0.102, +0.028] | +0.128 [+0.068, +0.188] | +0.128 [+0.071, +0.182] |
| refcoco+-val | 200 | -0.076 [-0.147, -0.008] | -0.073 [-0.142, -0.004] | -0.179 [-0.256, -0.104] | -0.038 [-0.116, +0.039] | -0.099 [-0.171, -0.024] | -0.037 [-0.114, +0.038] | +0.014 [-0.062, +0.091] | +0.054 [-0.015, +0.127] |
| refcoco+-testA | 200 | -0.101 [-0.169, -0.033] | -0.093 [-0.161, -0.021] | -0.177 [-0.244, -0.107] | -0.087 [-0.155, -0.017] | -0.053 [-0.123, +0.021] | -0.091 [-0.161, -0.025] | +0.056 [-0.019, +0.128] | +0.084 [+0.013, +0.153] |
| refcoco+-testB | 200 | -0.089 [-0.163, -0.019] | -0.078 [-0.146, -0.008] | -0.192 [-0.265, -0.116] | -0.072 [-0.138, -0.009] | -0.107 [-0.171, -0.043] | -0.088 [-0.155, -0.023] | -0.042 [-0.115, +0.031] | -0.017 [-0.087, +0.057] |
| refcocog-val | 200 | -0.123 [-0.188, -0.057] | -0.099 [-0.169, -0.033] | -0.159 [-0.229, -0.082] | -0.072 [-0.134, -0.008] | -0.089 [-0.158, -0.023] | -0.100 [-0.167, -0.036] | +0.051 [-0.007, +0.109] | +0.038 [-0.019, +0.098] |
| refcocog-test | 200 | -0.059 [-0.128, +0.007] | -0.075 [-0.142, -0.010] | -0.173 [-0.245, -0.100] | -0.057 [-0.124, +0.009] | -0.083 [-0.156, -0.005] | -0.032 [-0.103, +0.035] | +0.068 [+0.006, +0.131] | +0.067 [+0.002, +0.127] |
| pooled | 1600 | -0.083 [-0.107, -0.059] | -0.055 [-0.078, -0.032] | -0.128 [-0.150, -0.103] | -0.038 [-0.061, -0.016] | -0.065 [-0.088, -0.040] | -0.066 [-0.090, -0.042] | +0.068 [+0.045, +0.090] | +0.078 [+0.056, +0.101] |


### A3 — gIoU per relation type on the Agent sample (all methods, identical expressions)

| method | pooled spatial | pooled absolute | pooled ordinal | pooled relative | refcoco-val | refcoco-testA | refcoco-testB | refcoco+-val | refcoco+-testA | refcoco+-testB | refcocog-val | refcocog-test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| n | 1600 | 618 | 132 | 850 | 200 | 200 | 200 | 200 | 200 | 200 | 200 | 200 |
| sam3 | 0.475 | 0.666 | 0.472 | 0.336 | 0.622 | 0.594 | 0.671 | 0.274 | 0.298 | 0.317 | 0.528 | 0.492 |
| rules | 0.467 | 0.593 | 0.466 | 0.375 | 0.570 | 0.523 | 0.593 | 0.352 | 0.307 | 0.376 | 0.504 | 0.510 |
| rules-rel | 0.495 | 0.666 | 0.472 | 0.375 | 0.619 | 0.594 | 0.668 | 0.356 | 0.316 | 0.387 | 0.528 | 0.495 |
| lv-zs | 0.423 | 0.666 | 0.270 | 0.270 | 0.566 | 0.556 | 0.642 | 0.250 | 0.231 | 0.273 | 0.469 | 0.397 |
| lvft-ordrel | 0.512 | 0.666 | 0.470 | 0.407 | 0.636 | 0.625 | 0.664 | 0.391 | 0.322 | 0.393 | 0.555 | 0.513 |
| laya-text-ft | 0.485 | 0.666 | 0.344 | 0.376 | 0.574 | 0.580 | 0.661 | 0.330 | 0.355 | 0.358 | 0.538 | 0.487 |
| hybrid | 0.485 | 0.593 | 0.466 | 0.408 | 0.579 | 0.549 | 0.597 | 0.391 | 0.318 | 0.377 | 0.527 | 0.537 |
| sam3sp | 0.618 | 0.780 | 0.645 | 0.497 | 0.758 | 0.777 | 0.766 | 0.443 | 0.464 | 0.423 | 0.679 | 0.638 |
| final | 0.628 | 0.780 | 0.645 | 0.514 | 0.755 | 0.776 | 0.766 | 0.483 | 0.493 | 0.448 | 0.666 | 0.636 |
| sam3-agent | 0.550 | 0.647 | 0.590 | 0.474 | 0.631 | 0.636 | 0.638 | 0.429 | 0.409 | 0.465 | 0.627 | 0.569 |


## A1b — ordinal + relative, union of the 8 full RefCOCO/+/g splits (target Δ ≥ +0.05)

| method | n | gIoU | SAM3 | Δ | Δ 95% CI | verdict |
|---|---:|---:|---:|---:|---|---|
| rules | 8201 | 0.431 | 0.409 | +0.022 | [+0.015, +0.029] | FAIL |
| rules-rel | 8201 | 0.435 | 0.409 | +0.025 | [+0.019, +0.031] | FAIL |
| lv-zs | 8201 | 0.296 | 0.409 | -0.113 | [-0.123, -0.103] | FAIL |
| lvft-ordrel | 8201 | 0.463 | 0.409 | +0.054 | [+0.045, +0.063] | PASS |
| laya-text-ft | 8201 | 0.401 | 0.409 | -0.008 | [-0.017, +0.001] | FAIL |
| hybrid | 8201 | 0.456 | 0.409 | +0.046 | [+0.037, +0.055] | FAIL |
| sam3sp | 8201 | 0.567 | 0.409 | +0.158 | [+0.149, +0.167] | PASS |
| final | 8201 | 0.574 | 0.409 | +0.165 | [+0.155, +0.174] | PASS |


## A2 (Ref-L4 part) — spatial subset, box gIoU (strictly above SAM3 required)

| method | Ref-L4 | n | box gIoU | SAM3 | Δ box | Δ box 95% CI | Δ mask (COCO rows) | above SAM3 |
|---|---|---:|---:|---:|---:|---|---:|---|
| rules | refl4-val | 10202 | 0.593 | 0.607 | -0.014 | [-0.019, -0.008] | -0.014 | no |
| rules | refl4-test | 24364 | 0.595 | 0.607 | -0.012 | [-0.015, -0.008] | -0.009 | no |
| rules | val+test | 34566 | 0.595 | 0.607 | -0.013 | [-0.015, -0.010] | -0.011 | no |
| rules-rel | refl4-val | 10202 | 0.601 | 0.607 | -0.006 | [-0.010, -0.002] | -0.007 | no |
| rules-rel | refl4-test | 24364 | 0.602 | 0.607 | -0.005 | [-0.008, -0.002] | -0.005 | no |
| rules-rel | val+test | 34566 | 0.602 | 0.607 | -0.005 | [-0.008, -0.003] | -0.006 | no |
| lv-zs | refl4-val | 10202 | 0.548 | 0.607 | -0.059 | [-0.066, -0.053] | -0.064 | no |
| lv-zs | refl4-test | 24364 | 0.548 | 0.607 | -0.060 | [-0.064, -0.056] | -0.068 | no |
| lv-zs | val+test | 34566 | 0.548 | 0.607 | -0.060 | [-0.063, -0.056] | -0.067 | no |
| lvft-ordrel | refl4-val | 10202 | 0.623 | 0.607 | +0.016 | [+0.010, +0.022] | +0.029 | yes |
| lvft-ordrel | refl4-test | 24364 | 0.622 | 0.607 | +0.014 | [+0.011, +0.018] | +0.024 | yes |
| lvft-ordrel | val+test | 34566 | 0.622 | 0.607 | +0.015 | [+0.012, +0.018] | +0.025 | yes |
| laya-text-ft | refl4-val | 10202 | 0.601 | 0.607 | -0.006 | [-0.012, +0.000] | -0.006 | no |
| laya-text-ft | refl4-test | 24364 | 0.600 | 0.607 | -0.008 | [-0.012, -0.004] | -0.012 | no |
| laya-text-ft | val+test | 34566 | 0.600 | 0.607 | -0.007 | [-0.010, -0.004] | -0.010 | no |
| hybrid | refl4-val | 10202 | 0.615 | 0.607 | +0.008 | [+0.001, +0.014] | +0.019 | yes |
| hybrid | refl4-test | 24364 | 0.616 | 0.607 | +0.008 | [+0.004, +0.013] | +0.020 | yes |
| hybrid | val+test | 34566 | 0.616 | 0.607 | +0.008 | [+0.004, +0.012] | +0.020 | yes |
| sam3sp | refl4-val | 10202 | 0.679 | 0.607 | +0.072 | [+0.065, +0.080] | +0.140 | yes |
| sam3sp | refl4-test | 24364 | 0.674 | 0.607 | +0.066 | [+0.061, +0.072] | +0.136 | yes |
| sam3sp | val+test | 34566 | 0.675 | 0.607 | +0.068 | [+0.064, +0.072] | +0.137 | yes |
| final | refl4-val | 10202 | 0.661 | 0.607 | +0.054 | [+0.045, +0.062] | +0.125 | yes |
| final | refl4-test | 24364 | 0.657 | 0.607 | +0.050 | [+0.045, +0.055] | +0.124 | yes |
| final | val+test | 34566 | 0.658 | 0.607 | +0.051 | [+0.047, +0.056] | +0.124 | yes |


## A2 (other sets) — gIoU strictly above SAM3 required

| method | benchmark | n | gIoU | SAM3 | Δ | Δ 95% CI | above SAM3 |
|---|---|---:|---:|---:|---:|---|---|
| rules | geosynth-dev | 3000 | 0.617 | 0.548 | +0.070 | [+0.053, +0.086] | yes |
| rules-rel | geosynth-dev | 3000 | 0.613 | 0.548 | +0.066 | [+0.055, +0.076] | yes |
| lv-zs | geosynth-dev | 3000 | 0.390 | 0.548 | -0.158 | [-0.175, -0.141] | no |
| lvft-ordrel | geosynth-dev | 3000 | 0.589 | 0.548 | +0.041 | [+0.027, +0.055] | yes |
| laya-text-ft | geosynth-dev | 3000 | 0.537 | 0.548 | -0.011 | [-0.026, +0.005] | no |
| hybrid | geosynth-dev | 3000 | 0.595 | 0.548 | +0.047 | [+0.031, +0.064] | yes |
| sam3sp | geosynth-dev | 3000 | 0.621 | 0.548 | +0.073 | [+0.059, +0.087] | yes |
| final | geosynth-dev | 3000 | 0.632 | 0.548 | +0.084 | [+0.070, +0.099] | yes |
| rules | geosynth-test | 3000 | 0.620 | 0.554 | +0.066 | [+0.050, +0.082] | yes |
| rules-rel | geosynth-test | 3000 | 0.615 | 0.554 | +0.061 | [+0.050, +0.071] | yes |
| lv-zs | geosynth-test | 3000 | 0.398 | 0.554 | -0.156 | [-0.172, -0.140] | no |
| lvft-ordrel | geosynth-test | 3000 | 0.608 | 0.554 | +0.054 | [+0.040, +0.069] | yes |
| laya-text-ft | geosynth-test | 3000 | 0.547 | 0.554 | -0.007 | [-0.022, +0.007] | no |
| hybrid | geosynth-test | 3000 | 0.605 | 0.554 | +0.051 | [+0.034, +0.068] | yes |
| sam3sp | geosynth-test | 3000 | 0.628 | 0.554 | +0.074 | [+0.059, +0.089] | yes |
| final | geosynth-test | 3000 | 0.647 | 0.554 | +0.093 | [+0.077, +0.107] | yes |
| rules | custom | 211 | 0.455 | 0.467 | -0.012 | [-0.055, +0.034] | no |
| rules-rel | custom | 211 | 0.483 | 0.467 | +0.016 | [-0.005, +0.038] | yes |
| lv-zs | custom | 211 | 0.368 | 0.467 | -0.099 | [-0.145, -0.055] | no |
| lvft-ordrel | custom | 211 | 0.422 | 0.467 | -0.045 | [-0.085, -0.006] | no |
| laya-text-ft | custom | 211 | 0.409 | 0.467 | -0.058 | [-0.097, -0.018] | no |
| hybrid | custom | 211 | 0.440 | 0.467 | -0.027 | [-0.074, +0.018] | no |
| sam3sp | custom | 211 | 0.487 | 0.467 | +0.020 | [-0.024, +0.063] | yes |
| final | custom | 211 | 0.485 | 0.467 | +0.018 | [-0.027, +0.063] | yes |


## S1 / B-G3 — median single-stream latency on `data/latency_sample.csv` (1 V100)

| method | median (ms) | vs SAM3 | n (both timed) | Agent median (s) | method / Agent | speed-up (Agent / method) | S1 (≤ 1/5) | B-G3 (≤ 1.5× SAM3) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| rules | 266.6 | 1.308 | 300 | 74.047 | 0.004 | 277.774 | PASS | — |
| rules-rel | 263.3 | 1.291 | 300 | 74.047 | 0.004 | 281.264 | PASS | — |
| lv-zs | 322.1 | 1.580 | 300 | 74.047 | 0.004 | 229.862 | PASS | — |
| lvft-ordrel | 325.9 | 1.599 | 300 | 74.047 | 0.004 | 227.210 | PASS | — |
| laya-text-ft | 238.4 | 1.169 | 300 | 74.047 | 0.003 | 310.608 | PASS | — |
| hybrid | 284.0 | 1.393 | 300 | 74.047 | 0.004 | 260.735 | PASS | — |
| sam3sp | 210.9 | 1.035 | 300 | 74.047 | 0.003 | 351.033 | PASS | PASS |
| final | 212.3 | 1.041 | 300 | 74.047 | 0.003 | 348.843 | PASS | — |

