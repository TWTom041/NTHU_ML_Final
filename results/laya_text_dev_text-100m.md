# Laya-text-ft (geometry JSON, no pixels) vs Laya Vision rerankers, SAM3, rules — dev

Run `text-100m`: text-only Laya (convaiinnovations/laya, English ModernBERT-large), all parameters trained, 10360 steps × 16 (2.32 passes over 71341 training candidates, 100 min), fp16 autocast + GradScaler (skipped steps: 10), laya RLCD objective; noul temperature 1.352 fitted on 3524 held-out synth-pool candidates. Same training candidates, labels and held-out split as LV-ft `dim-full-fp32head`; state format v1 (see reranker/laya_text_common.py). Expressions without candidates fall back to plain SAM3 top-1.

## Laya-text-ft attempts

| run | state | min | held-out AUC / sel. acc | dev ord+rel gIoU | dev ord+rel sel. acc / AUC | ρ(margin, SAM3 score) | argmax = directional extreme |
|---|---|---:|---:|---:|---:|---:|---:|
| text-100m | v1 | 100 | 0.732 / 0.502 | 0.359 | 0.473 / 0.735 | 0.87 | 0.277 (n=726) |

Same probes for LV-ft `dim-full-fp32head`: ρ(margin, SAM3 score) 0.30, argmax = directional extreme 0.529 (n=726).

## Held-out synth-pool candidates (pairwise AUC / selection accuracy)

| relation | Laya-text zero-shot | Laya-text-ft | LV zero-shot | LV-ft |
|---|---:|---:|---:|---:|
| all | 0.432 / 0.363 | 0.732 / 0.502 | 0.526 / 0.401 | 0.898 / 0.763 |
| absolute | 0.425 / 0.443 | 0.772 / 0.523 | 0.564 / 0.503 | 0.959 / 0.893 |
| ordinal | 0.469 / 0.278 | 0.703 / 0.405 | 0.526 / 0.278 | 0.941 / 0.791 |
| relative | 0.405 / 0.368 | 0.738 / 0.544 | 0.511 / 0.416 | 0.837 / 0.682 |

## Full dev comparison (gIoU / Acc@0.5)

| dataset | relation | n | SAM3 | rules | LV-zs | LV-ft | Laya-text-zs | Laya-text-ft | Laya-text-ft ord+rel | oracle gIoU |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| refcoco | absolute | 856 | 0.658 / 0.735 | 0.604 / 0.671 | 0.396 / 0.431 | 0.651 / 0.731 | 0.380 / 0.417 | 0.436 / 0.481 | 0.658 / 0.735 | 0.720 |
| refcoco | ordinal | 771 | 0.497 / 0.547 | 0.471 / 0.514 | 0.278 / 0.298 | 0.544 / 0.602 | 0.249 / 0.263 | 0.307 / 0.333 | 0.307 / 0.333 | 0.666 |
| refcoco | relative | 497 | 0.361 / 0.402 | 0.373 / 0.414 | 0.268 / 0.300 | 0.429 / 0.485 | 0.256 / 0.284 | 0.305 / 0.344 | 0.305 / 0.344 | 0.609 |
| refcoco+ | absolute | 13 | 0.392 / 0.462 | 0.311 / 0.385 | 0.127 / 0.154 | 0.378 / 0.462 | 0.177 / 0.231 | 0.190 / 0.231 | 0.392 / 0.462 | 0.453 |
| refcoco+ | ordinal | 33 | 0.173 / 0.152 | 0.340 / 0.303 | 0.113 / 0.091 | 0.212 / 0.182 | 0.149 / 0.091 | 0.186 / 0.182 | 0.186 / 0.182 | 0.472 |
| refcoco+ | relative | 755 | 0.267 / 0.298 | 0.325 / 0.362 | 0.242 / 0.269 | 0.373 / 0.420 | 0.238 / 0.264 | 0.288 / 0.325 | 0.288 / 0.325 | 0.612 |
| refcocog | absolute | 131 | 0.664 / 0.756 | 0.581 / 0.641 | 0.420 / 0.466 | 0.641 / 0.718 | 0.475 / 0.519 | 0.508 / 0.565 | 0.664 / 0.756 | 0.725 |
| refcocog | ordinal | 89 | 0.556 / 0.640 | 0.567 / 0.640 | 0.295 / 0.337 | 0.525 / 0.584 | 0.320 / 0.337 | 0.348 / 0.382 | 0.348 / 0.382 | 0.686 |
| refcocog | relative | 1072 | 0.482 / 0.537 | 0.506 / 0.573 | 0.401 / 0.446 | 0.537 / 0.604 | 0.410 / 0.455 | 0.477 / 0.536 | 0.477 / 0.536 | 0.695 |
| all | ordinal | 893 | 0.491 / 0.542 | 0.476 / 0.518 | 0.274 / 0.295 | 0.530 / 0.585 | 0.253 / 0.264 | 0.306 / 0.333 | 0.306 / 0.333 | 0.661 |
| all | relative | 2324 | 0.386 / 0.431 | 0.419 / 0.470 | 0.321 / 0.357 | 0.460 / 0.519 | 0.321 / 0.356 | 0.379 / 0.426 | 0.379 / 0.426 | 0.650 |
| all | ordinal+relative | 3217 | 0.415 / 0.462 | 0.435 / 0.484 | 0.308 / 0.340 | 0.480 / 0.537 | 0.302 / 0.331 | 0.359 / 0.400 | 0.359 / 0.400 | 0.653 |
| all | absolute (1k sample) | 1000 | 0.655 / 0.734 | 0.597 / 0.663 | 0.396 / 0.432 | 0.646 / 0.726 | 0.390 / 0.428 | 0.443 / 0.489 | 0.655 / 0.734 | 0.718 |
| all | all | 4217 | 0.472 / 0.526 | 0.473 / 0.526 | 0.329 / 0.362 | 0.519 / 0.582 | 0.323 / 0.354 | 0.378 / 0.421 | 0.429 / 0.479 | 0.668 |

## Selection accuracy and ranking AUC

Selection accuracy: among expressions with candidate recall, selected IoU ≥ 0.5. AUC: within-expression pairwise ranking of (correct, wrong) candidates, 0.5 = chance.

| dataset | relation | sel. acc LV-zs / LV-ft / text-zs / text-ft / top-score / random | AUC LV-zs / LV-ft / text-zs / text-ft |
|---|---|---:|---:|
| refcoco | absolute | 0.423 / 0.882 / 0.402 / 0.500 / 0.484 / 0.386 | 0.561 / 0.949 / 0.423 / 0.735 |
| refcoco | ordinal | 0.291 / 0.775 / 0.236 / 0.347 / 0.335 / 0.233 | 0.547 / 0.936 / 0.396 / 0.756 |
| refcoco | relative | 0.339 / 0.645 / 0.312 / 0.412 / 0.425 / 0.296 | 0.552 / 0.867 / 0.426 / 0.742 |
| refcoco+ | absolute | 0.167 / 0.833 / 0.333 / 0.333 / 0.500 / 0.291 | 0.457 / 0.914 / 0.800 / 0.486 |
| refcoco+ | ordinal | 0.062 / 0.250 / 0.062 / 0.250 / 0.250 / 0.158 | 0.576 / 0.758 / 0.297 / 0.648 |
| refcoco+ | relative | 0.342 / 0.575 / 0.333 / 0.427 / 0.417 / 0.306 | 0.515 / 0.832 / 0.419 / 0.751 |
| refcocog | absolute | 0.439 / 0.841 / 0.524 / 0.598 / 0.598 / 0.460 | 0.544 / 0.830 / 0.485 / 0.702 |
| refcocog | ordinal | 0.259 / 0.667 / 0.259 / 0.333 / 0.352 / 0.321 | 0.511 / 0.858 / 0.416 / 0.616 |
| refcocog | relative | 0.494 / 0.721 / 0.507 / 0.624 / 0.618 / 0.495 | 0.499 / 0.782 / 0.472 / 0.678 |
| all | ordinal | 0.282 / 0.749 / 0.233 / 0.343 / 0.334 / 0.240 | 0.546 / 0.923 / 0.392 / 0.743 |
| all | relative | 0.415 / 0.659 / 0.414 / 0.520 / 0.516 / 0.396 | 0.523 / 0.831 / 0.434 / 0.730 |
| all | ordinal+relative | 0.379 / 0.683 / 0.366 / 0.473 / 0.468 / 0.354 | 0.531 / 0.864 / 0.419 / 0.735 |
| all | absolute (1k sample) | 0.423 / 0.877 / 0.417 / 0.511 / 0.498 / 0.394 | 0.558 / 0.939 / 0.434 / 0.728 |
| all | all | 0.390 / 0.729 / 0.378 / 0.482 / 0.475 / 0.364 | 0.536 / 0.877 / 0.422 / 0.734 |

## What pixels add: LV-ft − Laya-text-ft (paired dev gIoU, 95% bootstrap CI)

| relation | n | Δ gIoU | 95% CI |
|---|---:|---:|---|
| ordinal | 893 | +0.224 | [+0.194, +0.254] |
| relative | 2324 | +0.082 | [+0.065, +0.099] |
| ordinal+relative | 3217 | +0.121 | [+0.106, +0.135] |
| absolute | 1000 | +0.204 | [+0.178, +0.229] |

## Routers (reranker on ordinal + relative, SAM3 elsewhere): dev G on the Agent dev225 overlap

| router | all-dev gIoU | ord+rel gIoU | dev G [95% CI] (n, ours / SAM3 / Agent) |
|---|---:|---:|---:|
| LV-ft ord+rel | 0.521 | 0.480 | 0.64 [-0.05, 2.05] (150, 0.477 / 0.415 / 0.511) |
| Laya-text-ft ord+rel | 0.429 | 0.359 | -0.71 [-3.65, 0.03] (150, 0.347 / 0.415 / 0.511) |

## Reranker latency on dev (V100, fp16, warm)

| reranker | GPU | calls | mean ms / candidate | median ms / expression |
|---|---|---:|---:|---:|
| LV-ft (one predict per candidate) | Tesla V100-PCIE-32GB | 15467 | 49.5 | 150.2 |
| Laya-text-ft (one batched pass per expression) | Tesla V100-PCIE-32GB | 3103 expressions | 9.7 | 29.9 |
