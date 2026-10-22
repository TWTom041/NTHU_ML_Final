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

| split | n | SAM3 | Agent | Agent − SAM3 | rules-rel | sam3sp | lvft-ordrel | final | G rules-rel [95% CI] | G sam3sp [95% CI] | G lvft-ordrel [95% CI] | G final [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|
| refcoco-val | 200 | 0.622 | 0.631 | 0.009 | 0.619 | 0.758 | 0.636 | 0.755 | n/a (Agent − SAM3 = +0.009) | n/a (Agent − SAM3 = +0.009) | n/a (Agent − SAM3 = +0.009) | n/a (Agent − SAM3 = +0.009) |
| refcoco-testA | 200 | 0.594 | 0.636 | 0.042 | 0.594 | 0.777 | 0.625 | 0.776 | 0.00 [-0.36, 0.38] (83% resamples kept) | 4.39 [1.85, 13.47] (84% resamples kept) | 0.76 [0.02, 2.74] (83% resamples kept) | 4.38 [1.84, 13.78] (83% resamples kept) |
| refcoco-testB | 200 | 0.671 | 0.638 | -0.034 | 0.668 | 0.766 | 0.664 | 0.766 | n/a (Agent − SAM3 = -0.034) | n/a (Agent − SAM3 = -0.034) | n/a (Agent − SAM3 = -0.034) | n/a (Agent − SAM3 = -0.034) |
| refcoco+-val | 200 | 0.274 | 0.429 | 0.155 | 0.356 | 0.443 | 0.391 | 0.483 | 0.53 [0.25, 0.97] | 1.09 [0.67, 1.91] | 0.75 [0.37, 1.36] | 1.35 [0.91, 2.33] |
| refcoco+-testA | 200 | 0.298 | 0.409 | 0.110 | 0.316 | 0.464 | 0.322 | 0.493 | 0.16 [-0.30, 0.58] | 1.50 [0.91, 3.58] | 0.22 [-0.48, 0.79] | 1.76 [1.07, 4.23] |
| refcoco+-testB | 200 | 0.317 | 0.465 | 0.148 | 0.387 | 0.423 | 0.393 | 0.448 | 0.47 [0.23, 0.92] | 0.72 [0.31, 1.31] | 0.51 [0.17, 0.95] | 0.88 [0.50, 1.56] |
| refcocog-val | 200 | 0.528 | 0.627 | 0.100 | 0.528 | 0.679 | 0.555 | 0.666 | 0.01 [-0.65, 0.44] | 1.51 [0.97, 3.53] | 0.27 [-0.23, 0.82] | 1.38 [0.87, 3.35] |
| refcocog-test | 200 | 0.492 | 0.569 | 0.077 | 0.495 | 0.638 | 0.513 | 0.636 | 0.03 [-0.92, 0.57] | 1.88 [1.03, 5.98] | 0.26 [-0.53, 1.08] | 1.87 [1.02, 6.63] |
| pooled | 1600 | 0.475 | 0.550 | 0.076 | 0.495 | 0.618 | 0.512 | 0.628 | 0.28 [0.12, 0.46] | 1.90 [1.49, 2.65] | 0.50 [0.30, 0.72] | 2.02 [1.58, 2.83] |
| pooled absolute | 618 | 0.666 | 0.647 | -0.019 | 0.666 | 0.780 | 0.666 | 0.780 | n/a (Agent − SAM3 = -0.019) | n/a (Agent − SAM3 = -0.019) | n/a (Agent − SAM3 = -0.019) | n/a (Agent − SAM3 = -0.019) |
| pooled ordinal | 132 | 0.472 | 0.590 | 0.118 | 0.472 | 0.645 | 0.470 | 0.645 | 0.00 [0.00, 0.00] | 1.47 [0.92, 3.38] | -0.02 [-1.06, 0.50] | 1.47 [0.91, 3.22] |
| pooled relative | 850 | 0.336 | 0.474 | 0.138 | 0.375 | 0.497 | 0.407 | 0.514 | 0.28 [0.14, 0.44] | 1.16 [0.92, 1.49] | 0.52 [0.32, 0.72] | 1.29 [1.04, 1.68] |
| pooled ordinal+relative | 982 | 0.354 | 0.490 | 0.135 | 0.388 | 0.517 | 0.416 | 0.532 | 0.25 [0.12, 0.39] | 1.20 [0.98, 1.52] | 0.45 [0.28, 0.65] | 1.31 [1.07, 1.66] |

### A1 verdict (amended SPEC §2: per split G ≥ 0.70 where the Agent's gain over SAM3 is > 0.02, otherwise method gIoU ≥ Agent gIoU; and pooled G ≥ 0.70)

| check | rule | rules-rel | sam3sp | lvft-ordrel | final |
|---|---|---|---|---|---|
| refcoco-val | method ≥ Agent (Agent gain ≤ 0.02) | Δ vs Agent -0.011 FAIL | Δ vs Agent +0.128 PASS | Δ vs Agent +0.006 PASS | Δ vs Agent +0.125 PASS |
| refcoco-testA | G ≥ 0.7 | G 0.00 FAIL | G 4.39 PASS | G 0.76 PASS | G 4.38 PASS |
| refcoco-testB | method ≥ Agent (Agent gain ≤ 0.02) | Δ vs Agent +0.030 PASS | Δ vs Agent +0.128 PASS | Δ vs Agent +0.026 PASS | Δ vs Agent +0.128 PASS |
| refcoco+-val | G ≥ 0.7 | G 0.53 FAIL | G 1.09 PASS | G 0.75 PASS | G 1.35 PASS |
| refcoco+-testA | G ≥ 0.7 | G 0.16 FAIL | G 1.50 PASS | G 0.22 FAIL | G 1.76 PASS |
| refcoco+-testB | G ≥ 0.7 | G 0.47 FAIL | G 0.72 PASS | G 0.51 FAIL | G 0.88 PASS |
| refcocog-val | G ≥ 0.7 | G 0.01 FAIL | G 1.51 PASS | G 0.27 FAIL | G 1.38 PASS |
| refcocog-test | G ≥ 0.7 | G 0.03 FAIL | G 1.88 PASS | G 0.26 FAIL | G 1.87 PASS |
| pooled | pooled G ≥ 0.7 | G 0.28 FAIL | G 1.90 PASS | G 0.50 FAIL | G 2.02 PASS |
| A1 overall | all checks | FAIL | PASS | FAIL | PASS |


### Method − Agent gIoU on the same sample (paired bootstrap)

| split | n | rules-rel − Agent [95% CI] | sam3sp − Agent [95% CI] | lvft-ordrel − Agent [95% CI] | final − Agent [95% CI] |
|---|---:|---|---|---|---|
| refcoco-val | 200 | -0.011 [-0.067, +0.048] | +0.128 [+0.076, +0.180] | +0.006 [-0.050, +0.060] | +0.125 [+0.074, +0.176] |
| refcoco-testA | 200 | -0.041 [-0.103, +0.020] | +0.141 [+0.085, +0.197] | -0.010 [-0.069, +0.049] | +0.141 [+0.085, +0.195] |
| refcoco-testB | 200 | +0.030 [-0.027, +0.087] | +0.128 [+0.068, +0.183] | +0.026 [-0.029, +0.083] | +0.128 [+0.071, +0.189] |
| refcoco+-val | 200 | -0.073 [-0.138, -0.005] | +0.014 [-0.061, +0.086] | -0.038 [-0.111, +0.036] | +0.054 [-0.018, +0.125] |
| refcoco+-testA | 200 | -0.093 [-0.164, -0.018] | +0.056 [-0.014, +0.131] | -0.087 [-0.155, -0.010] | +0.084 [+0.008, +0.159] |
| refcoco+-testB | 200 | -0.078 [-0.149, -0.008] | -0.042 [-0.113, +0.029] | -0.072 [-0.138, -0.005] | -0.017 [-0.090, +0.053] |
| refcocog-val | 200 | -0.099 [-0.166, -0.034] | +0.051 [-0.004, +0.106] | -0.072 [-0.135, -0.008] | +0.038 [-0.021, +0.094] |
| refcocog-test | 200 | -0.075 [-0.144, -0.008] | +0.068 [+0.003, +0.134] | -0.057 [-0.124, +0.011] | +0.067 [+0.002, +0.130] |
| pooled | 1600 | -0.055 [-0.079, -0.031] | +0.068 [+0.044, +0.091] | -0.038 [-0.059, -0.015] | +0.078 [+0.056, +0.101] |


## A1b — ordinal + relative, union of the 8 full RefCOCO/+/g splits (target Δ ≥ +0.05)

| method | n | gIoU | SAM3 | Δ | Δ 95% CI | verdict |
|---|---:|---:|---:|---:|---|---|
| rules-rel | 8201 | 0.435 | 0.409 | +0.025 | [+0.019, +0.032] | FAIL |
| sam3sp | 8201 | 0.567 | 0.409 | +0.158 | [+0.149, +0.167] | PASS |
| lvft-ordrel | 8201 | 0.463 | 0.409 | +0.054 | [+0.045, +0.063] | PASS |
| final | 8201 | 0.574 | 0.409 | +0.165 | [+0.156, +0.174] | PASS |


## A2 (Ref-L4 part) — spatial subset, box gIoU (strictly above SAM3 required)

| method | Ref-L4 | n | box gIoU | SAM3 | Δ box | Δ box 95% CI | Δ mask (COCO rows) | above SAM3 |
|---|---|---:|---:|---:|---:|---|---:|---|
| rules-rel | refl4-val | 10202 | 0.601 | 0.607 | -0.006 | [-0.011, -0.002] | -0.007 | no |
| rules-rel | refl4-test | 24364 | 0.602 | 0.607 | -0.005 | [-0.008, -0.002] | -0.005 | no |
| rules-rel | val+test | 34566 | 0.602 | 0.607 | -0.005 | [-0.008, -0.003] | -0.006 | no |
| sam3sp | refl4-val | 10202 | 0.679 | 0.607 | +0.072 | [+0.065, +0.080] | +0.140 | yes |
| sam3sp | refl4-test | 24364 | 0.674 | 0.607 | +0.066 | [+0.061, +0.072] | +0.136 | yes |
| sam3sp | val+test | 34566 | 0.675 | 0.607 | +0.068 | [+0.064, +0.072] | +0.137 | yes |
| lvft-ordrel | refl4-val | 10202 | 0.623 | 0.607 | +0.016 | [+0.010, +0.022] | +0.029 | yes |
| lvft-ordrel | refl4-test | 24364 | 0.622 | 0.607 | +0.014 | [+0.010, +0.018] | +0.024 | yes |
| lvft-ordrel | val+test | 34566 | 0.622 | 0.607 | +0.015 | [+0.012, +0.018] | +0.025 | yes |
| final | refl4-val | 10202 | 0.661 | 0.607 | +0.054 | [+0.046, +0.062] | +0.125 | yes |
| final | refl4-test | 24364 | 0.657 | 0.607 | +0.050 | [+0.045, +0.055] | +0.124 | yes |
| final | val+test | 34566 | 0.658 | 0.607 | +0.051 | [+0.047, +0.055] | +0.124 | yes |


## A2 (other sets) — gIoU strictly above SAM3 required

| method | benchmark | n | gIoU | SAM3 | Δ | Δ 95% CI | above SAM3 |
|---|---|---:|---:|---:|---:|---|---|
| rules-rel | geosynth-dev | 3000 | 0.613 | 0.548 | +0.066 | [+0.055, +0.075] | yes |
| sam3sp | geosynth-dev | 3000 | 0.621 | 0.548 | +0.073 | [+0.059, +0.087] | yes |
| lvft-ordrel | geosynth-dev | 3000 | 0.589 | 0.548 | +0.041 | [+0.027, +0.056] | yes |
| final | geosynth-dev | 3000 | 0.632 | 0.548 | +0.084 | [+0.070, +0.099] | yes |
| rules-rel | geosynth-test | 3000 | 0.615 | 0.554 | +0.061 | [+0.051, +0.071] | yes |
| sam3sp | geosynth-test | 3000 | 0.628 | 0.554 | +0.074 | [+0.059, +0.089] | yes |
| lvft-ordrel | geosynth-test | 3000 | 0.608 | 0.554 | +0.054 | [+0.040, +0.069] | yes |
| final | geosynth-test | 3000 | 0.647 | 0.554 | +0.093 | [+0.078, +0.108] | yes |
| rules-rel | custom | 211 | 0.483 | 0.467 | +0.016 | [-0.005, +0.038] | yes |
| sam3sp | custom | 211 | 0.487 | 0.467 | +0.020 | [-0.023, +0.066] | yes |
| lvft-ordrel | custom | 211 | 0.422 | 0.467 | -0.045 | [-0.082, -0.006] | no |
| final | custom | 211 | 0.485 | 0.467 | +0.018 | [-0.027, +0.064] | yes |


## S1 / B-G3 — median single-stream latency on `data/latency_sample.csv` (1 V100)

| method | median (ms) | vs SAM3 | n (both timed) | Agent median (s) | method / Agent | speed-up (Agent / method) | S1 (≤ 1/5) | B-G3 (≤ 1.5× SAM3) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| rules-rel | 263.3 | 1.291 | 300 | 74.047 | 0.004 | 281.264 | PASS | — |
| sam3sp | 210.9 | 1.035 | 300 | 74.047 | 0.003 | 351.033 | PASS | PASS |
| lvft-ordrel | 325.9 | 1.599 | 300 | 74.047 | 0.004 | 227.210 | PASS | — |
| final | 212.3 | 1.041 | 300 | 74.047 | 0.003 | 348.843 | PASS | — |

