# Gap closure G (SPEC A1), A1b, A2, S1

G = (gIoU_method - gIoU_SAM3) / (gIoU_Agent - gIoU_SAM3)

on the identical sample (`data/agent_sample.csv`, 200 spatial expressions per RefCOCO/+/g
split, seed 0; only expressions with a finished Agent session), per split and pooled. 95% CIs:
paired bootstrap over expressions (2,000 resamples, seed 0; pooled rows resample within each
split); G resamples whose denominator is <= 0.01 are dropped and their share is reported.

A1b  gIoU on ordinal + relative expressions, union of the 8 full RefCOCO/+/g splits: Δ vs SAM3 >= +0.05
  A2   Ref-L4 spatial subset (val + test): box gIoU strictly above SAM3 (mask gIoU on COCO rows secondary)
  S1   median single-stream latency on data/latency_sample.csv: Agent / method >= 5
  B-G3 SAM3-Sp latency within 1.5x of SAM3

## A1 — gap closure on the Agent sample (161 / 1600 sessions)

gIoU on the sample; G target ≥ 0.7 on every split.

| split | n | SAM3 | Agent | Agent − SAM3 | rules-rel | sam3sp | lvft-ordrel | G rules-rel [95% CI] | G sam3sp [95% CI] | G lvft-ordrel [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| refcoco-val | 19 | 0.632 | 0.593 | -0.039 | 0.632 | 0.681 | 0.545 | n/a (Agent − SAM3 = -0.039) | n/a (Agent − SAM3 = -0.039) | n/a (Agent − SAM3 = -0.039) |
| refcoco-testA | 20 | 0.555 | 0.734 | 0.179 | 0.555 | 0.803 | 0.555 | 0.00 [0.00, 0.00] | 1.38 [0.71, 5.14] | -0.00 [-0.00, 0.00] |
| refcoco-testB | 20 | 0.562 | 0.535 | -0.027 | 0.562 | 0.689 | 0.590 | n/a (Agent − SAM3 = -0.027) | n/a (Agent − SAM3 = -0.027) | n/a (Agent − SAM3 = -0.027) |
| refcoco+-val | 21 | 0.234 | 0.343 | 0.108 | 0.349 | 0.269 | 0.301 | 1.06 [0.10, 6.46] | 0.32 [-2.17, 2.32] | 0.62 [-2.85, 4.83] |
| refcoco+-testA | 21 | 0.162 | 0.337 | 0.175 | 0.233 | 0.436 | 0.201 | 0.41 [0.00, 1.63] | 1.56 [0.45, 7.63] | 0.22 [-1.55, 1.25] |
| refcoco+-testB | 20 | 0.261 | 0.419 | 0.158 | 0.355 | 0.527 | 0.412 | 0.60 [-0.00, 4.13] | 1.68 [0.44, 10.28] | 0.95 [-0.07, 4.73] |
| refcocog-val | 20 | 0.519 | 0.641 | 0.122 | 0.518 | 0.700 | 0.571 | -0.01 [-2.55, 0.84] | 1.48 [1.03, 3.80] | 0.43 [-1.21, 1.15] |
| refcocog-test | 20 | 0.474 | 0.446 | -0.029 | 0.469 | 0.681 | 0.472 | n/a (Agent − SAM3 = -0.029) | n/a (Agent − SAM3 = -0.029) | n/a (Agent − SAM3 = -0.029) |
| pooled | 161 | 0.421 | 0.503 | 0.083 | 0.456 | 0.595 | 0.453 | 0.43 [0.05, 1.66] | 2.10 [1.20, 6.72] | 0.39 [-0.36, 1.44] |
| pooled absolute | 62 | 0.665 | 0.605 | -0.060 | 0.665 | 0.750 | 0.665 | n/a (Agent − SAM3 = -0.060) | n/a (Agent − SAM3 = -0.060) | n/a (Agent − SAM3 = -0.060) |
| pooled ordinal | 19 | 0.329 | 0.601 | 0.272 | 0.329 | 0.586 | 0.313 | 0.00 [0.00, 0.00] | 0.95 [0.13, 1.96] | -0.06 [-1.43, 0.77] |
| pooled relative | 80 | 0.254 | 0.402 | 0.148 | 0.324 | 0.476 | 0.321 | 0.48 [0.07, 1.50] | 1.50 [0.84, 4.12] | 0.46 [-0.25, 1.21] |
| pooled ordinal+relative | 99 | 0.268 | 0.440 | 0.172 | 0.325 | 0.497 | 0.320 | 0.33 [0.05, 0.78] | 1.33 [0.82, 2.47] | 0.30 [-0.28, 0.78] |

A1 verdict: rules-rel FAIL, sam3sp FAIL, lvft-ordrel FAIL

## A1b — ordinal + relative, union of the 8 full RefCOCO/+/g splits (target Δ ≥ +0.05)

| method | n | gIoU | SAM3 | Δ | Δ 95% CI | verdict |
|---|---:|---:|---:|---:|---|---|
| rules-rel | 8201 | 0.435 | 0.409 | +0.025 | [+0.019, +0.031] | FAIL |
| sam3sp | 8201 | 0.567 | 0.409 | +0.158 | [+0.149, +0.167] | PASS |
| lvft-ordrel | 8201 | 0.463 | 0.409 | +0.054 | [+0.044, +0.063] | PASS |


## A2 (Ref-L4 part) — spatial subset, box gIoU (strictly above SAM3 required)

| method | Ref-L4 | n | box gIoU | SAM3 | Δ box | Δ box 95% CI | Δ mask (COCO rows) | above SAM3 |
|---|---|---:|---:|---:|---:|---|---:|---|
| rules-rel | refl4-val | 10202 | 0.601 | 0.607 | -0.006 | [-0.010, -0.002] | -0.007 | no |
| rules-rel | refl4-test | 24364 | 0.602 | 0.607 | -0.005 | [-0.008, -0.003] | -0.005 | no |
| rules-rel | val+test | 34566 | 0.602 | 0.607 | -0.005 | [-0.008, -0.003] | -0.006 | no |
| sam3sp | refl4-val | 10202 | 0.679 | 0.607 | +0.072 | [+0.064, +0.080] | +0.140 | yes |
| sam3sp | refl4-test | 24364 | 0.674 | 0.607 | +0.066 | [+0.061, +0.071] | +0.136 | yes |
| sam3sp | val+test | 34566 | 0.675 | 0.607 | +0.068 | [+0.064, +0.072] | +0.137 | yes |
| lvft-ordrel | refl4-val | 10202 | 0.623 | 0.607 | +0.016 | [+0.010, +0.021] | +0.029 | yes |
| lvft-ordrel | refl4-test | 24364 | 0.622 | 0.607 | +0.014 | [+0.011, +0.018] | +0.024 | yes |
| lvft-ordrel | val+test | 34566 | 0.622 | 0.607 | +0.015 | [+0.012, +0.018] | +0.025 | yes |


## S1 / B-G3 — median single-stream latency on `data/latency_sample.csv` (1 V100)

| method | median (ms) | vs SAM3 | B-G3 (≤ 1.5× SAM3) |
|---|---:|---:|---|
| rules-rel | 263.3 | 1.291 | — |
| sam3sp | 210.9 | 1.035 | PASS |
| lvft-ordrel | 325.9 | 1.599 | — |

