# Laya-text-ft (geometry JSON, no pixels) vs Laya Vision rerankers, SAM3, rules — dev

Run `text-v2-100m`: text-only Laya (convaiinnovations/laya, English ModernBERT-large), all parameters trained, 9534 steps × 16 (2.14 passes over 71341 training candidates, 100 min), fp16 autocast + GradScaler (skipped steps: 9), laya RLCD objective; noul temperature 1.800 fitted on 3524 held-out synth-pool candidates. Same training candidates, labels and held-out split as LV-ft `dim-full-fp32head`; state format v2 (see reranker/laya_text_common.py). Expressions without candidates fall back to plain SAM3 top-1.

## Laya-text-ft attempts

| run | state | min | held-out AUC / sel. acc | dev ord+rel gIoU | dev ord+rel sel. acc / AUC | ρ(margin, SAM3 score) | argmax = directional extreme |
|---|---|---:|---:|---:|---:|---:|---:|
| text-100m | v1 | 100 | 0.732 / 0.502 | 0.359 | 0.473 / 0.735 | 0.87 | 0.277 (n=726) |
| text-v2-100m | v2 | 100 | 0.820 / 0.544 | 0.392 | 0.528 / 0.810 | 0.60 | 0.303 (n=726) |

Same probes for LV-ft `dim-full-fp32head`: ρ(margin, SAM3 score) 0.30, argmax = directional extreme 0.529 (n=726).

## Held-out synth-pool candidates (pairwise AUC / selection accuracy)

| relation | Laya-text zero-shot | Laya-text-ft | LV zero-shot | LV-ft |
|---|---:|---:|---:|---:|
| all | 0.499 / 0.396 | 0.820 / 0.544 | 0.526 / 0.401 | 0.898 / 0.763 |
| absolute | 0.548 / 0.456 | 0.822 / 0.584 | 0.564 / 0.503 | 0.959 / 0.893 |
| ordinal | 0.483 / 0.304 | 0.822 / 0.475 | 0.526 / 0.278 | 0.941 / 0.791 |
| relative | 0.491 / 0.416 | 0.817 / 0.561 | 0.511 / 0.416 | 0.837 / 0.682 |

## Full dev comparison (gIoU / Acc@0.5)

| dataset | relation | n | SAM3 | rules | LV-zs | LV-ft | Laya-text-zs | Laya-text-ft | Laya-text-ft ord+rel | oracle gIoU |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| refcoco | absolute | 856 | 0.658 / 0.735 | 0.604 / 0.671 | 0.396 / 0.431 | 0.651 / 0.731 | 0.380 / 0.417 | 0.444 / 0.493 | 0.658 / 0.735 | 0.720 |
| refcoco | ordinal | 771 | 0.497 / 0.547 | 0.471 / 0.514 | 0.278 / 0.298 | 0.544 / 0.602 | 0.249 / 0.263 | 0.340 / 0.370 | 0.340 / 0.370 | 0.666 |
| refcoco | relative | 497 | 0.361 / 0.402 | 0.373 / 0.414 | 0.268 / 0.300 | 0.429 / 0.485 | 0.256 / 0.284 | 0.342 / 0.382 | 0.342 / 0.382 | 0.609 |
| refcoco+ | absolute | 13 | 0.392 / 0.462 | 0.311 / 0.385 | 0.127 / 0.154 | 0.378 / 0.462 | 0.177 / 0.231 | 0.071 / 0.077 | 0.392 / 0.462 | 0.453 |
| refcoco+ | ordinal | 33 | 0.173 / 0.152 | 0.340 / 0.303 | 0.113 / 0.091 | 0.212 / 0.182 | 0.149 / 0.091 | 0.188 / 0.182 | 0.188 / 0.182 | 0.472 |
| refcoco+ | relative | 755 | 0.267 / 0.298 | 0.325 / 0.362 | 0.242 / 0.269 | 0.373 / 0.420 | 0.238 / 0.264 | 0.328 / 0.367 | 0.328 / 0.367 | 0.612 |
| refcocog | absolute | 131 | 0.664 / 0.756 | 0.581 / 0.641 | 0.420 / 0.466 | 0.641 / 0.718 | 0.475 / 0.519 | 0.537 / 0.595 | 0.664 / 0.756 | 0.725 |
| refcocog | ordinal | 89 | 0.556 / 0.640 | 0.567 / 0.640 | 0.295 / 0.337 | 0.525 / 0.584 | 0.320 / 0.337 | 0.469 / 0.517 | 0.469 / 0.517 | 0.686 |
| refcocog | relative | 1072 | 0.482 / 0.537 | 0.506 / 0.573 | 0.401 / 0.446 | 0.537 / 0.604 | 0.410 / 0.455 | 0.498 / 0.559 | 0.498 / 0.559 | 0.695 |
| all | ordinal | 893 | 0.491 / 0.542 | 0.476 / 0.518 | 0.274 / 0.295 | 0.530 / 0.585 | 0.253 / 0.264 | 0.347 / 0.377 | 0.347 / 0.377 | 0.661 |
| all | relative | 2324 | 0.386 / 0.431 | 0.419 / 0.470 | 0.321 / 0.357 | 0.460 / 0.519 | 0.321 / 0.356 | 0.409 / 0.459 | 0.409 / 0.459 | 0.650 |
| all | ordinal+relative | 3217 | 0.415 / 0.462 | 0.435 / 0.484 | 0.308 / 0.340 | 0.480 / 0.537 | 0.302 / 0.331 | 0.392 / 0.436 | 0.392 / 0.436 | 0.653 |
| all | absolute (1k sample) | 1000 | 0.655 / 0.734 | 0.597 / 0.663 | 0.396 / 0.432 | 0.646 / 0.726 | 0.390 / 0.428 | 0.452 / 0.501 | 0.655 / 0.734 | 0.718 |
| all | all | 4217 | 0.472 / 0.526 | 0.473 / 0.526 | 0.329 / 0.362 | 0.519 / 0.582 | 0.323 / 0.354 | 0.406 / 0.452 | 0.454 / 0.507 | 0.668 |

## Selection accuracy and ranking AUC

Selection accuracy: among expressions with candidate recall, selected IoU ≥ 0.5. AUC: within-expression pairwise ranking of (correct, wrong) candidates, 0.5 = chance.

| dataset | relation | sel. acc LV-zs / LV-ft / text-zs / text-ft / top-score / random | AUC LV-zs / LV-ft / text-zs / text-ft |
|---|---|---:|---:|
| refcoco | absolute | 0.423 / 0.882 / 0.402 / 0.518 / 0.484 / 0.386 | 0.561 / 0.949 / 0.423 / 0.795 |
| refcoco | ordinal | 0.291 / 0.775 / 0.236 / 0.405 / 0.335 / 0.233 | 0.547 / 0.936 / 0.396 / 0.816 |
| refcoco | relative | 0.339 / 0.645 / 0.312 / 0.475 / 0.425 / 0.296 | 0.552 / 0.867 / 0.426 / 0.823 |
| refcoco+ | absolute | 0.167 / 0.833 / 0.333 / 0.000 / 0.500 / 0.291 | 0.457 / 0.914 / 0.800 / 0.486 |
| refcoco+ | ordinal | 0.062 / 0.250 / 0.062 / 0.250 / 0.250 / 0.158 | 0.576 / 0.758 / 0.297 / 0.842 |
| refcoco+ | relative | 0.342 / 0.575 / 0.333 / 0.493 / 0.417 / 0.306 | 0.515 / 0.832 / 0.419 / 0.833 |
| refcocog | absolute | 0.439 / 0.841 / 0.524 / 0.646 / 0.598 / 0.460 | 0.544 / 0.830 / 0.485 / 0.725 |
| refcocog | ordinal | 0.259 / 0.667 / 0.259 / 0.556 / 0.352 / 0.321 | 0.511 / 0.858 / 0.416 / 0.737 |
| refcocog | relative | 0.494 / 0.721 / 0.507 / 0.657 / 0.618 / 0.495 | 0.499 / 0.782 / 0.472 / 0.746 |
| all | ordinal | 0.282 / 0.749 / 0.233 / 0.415 / 0.334 / 0.240 | 0.546 / 0.923 / 0.392 / 0.812 |
| all | relative | 0.415 / 0.659 / 0.414 / 0.569 / 0.516 / 0.396 | 0.523 / 0.831 / 0.434 / 0.809 |
| all | ordinal+relative | 0.379 / 0.683 / 0.366 / 0.528 / 0.468 / 0.354 | 0.531 / 0.864 / 0.419 / 0.810 |
| all | absolute (1k sample) | 0.423 / 0.877 / 0.417 / 0.529 / 0.498 / 0.394 | 0.558 / 0.939 / 0.434 / 0.785 |
| all | all | 0.390 / 0.729 / 0.378 / 0.528 / 0.475 / 0.364 | 0.536 / 0.877 / 0.422 / 0.805 |

## What pixels add: LV-ft − Laya-text-ft (paired dev gIoU, 95% bootstrap CI)

| relation | n | Δ gIoU | 95% CI |
|---|---:|---:|---|
| ordinal | 893 | +0.183 | [+0.155, +0.211] |
| relative | 2324 | +0.051 | [+0.035, +0.066] |
| ordinal+relative | 3217 | +0.088 | [+0.074, +0.103] |
| absolute | 1000 | +0.195 | [+0.168, +0.220] |

## Routers (reranker on ordinal + relative, SAM3 elsewhere): dev G on the Agent dev225 overlap

| router | all-dev gIoU | ord+rel gIoU | dev G [95% CI] (n, ours / SAM3 / Agent) |
|---|---:|---:|---:|
| LV-ft ord+rel | 0.521 | 0.480 | 0.64 [-0.05, 2.05] (150, 0.477 / 0.415 / 0.511) |
| Laya-text-ft ord+rel | 0.454 | 0.392 | -0.07 [-1.49, 0.57] (150, 0.408 / 0.415 / 0.511) |

## Reranker latency on dev (V100, fp16, warm)

| reranker | GPU | calls | mean ms / candidate | median ms / expression |
|---|---|---:|---:|---:|
| LV-ft (one predict per candidate) | Tesla V100-PCIE-32GB | 15467 | 49.5 | 150.2 |
| Laya-text-ft (one batched pass per expression) | Tesla V100-PCIE-32GB | 3103 expressions | 9.8 | 24.9 |
