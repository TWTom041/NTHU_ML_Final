# LV-zs (Laya Vision zero-shot reranker) vs plain SAM3 vs rules — dev

Chosen variant: **dim** (higher LV-zs gIoU on the 300-expression subset). fp16 autocast, GPU Tesla V100-PCIE-32GB. Expressions without candidates fall back to plain SAM3 top-1.

## Variant selection (300-expression dev subset, seed 0)

| variant | n | LV-zs gIoU | LV-zs Acc@0.5 | LV-zs sel. acc | LV-zs pairwise AUC | SAM3 gIoU | rules gIoU | top-score gIoU | random gIoU | oracle gIoU | ms / candidate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dim | 300 | 0.323 | 0.350 | 0.370 | 0.488 | 0.489 | 0.482 | 0.362 | 0.313 | 0.661 | 50 |
| outline | 300 | 0.305 | 0.330 | 0.339 | 0.567 | 0.489 | 0.482 | 0.362 | 0.313 | 0.661 | 50 |

Per relation on the subset (LV-zs gIoU):

| variant | absolute | ordinal | relative |
|---|---:|---:|---:|
| dim | 0.430 (n=74) | 0.218 (n=62) | 0.315 (n=164) |
| outline | 0.382 (n=74) | 0.198 (n=62) | 0.310 (n=164) |

## Full dev comparison (dim)

gIoU / Acc@0.5 per method. Diagnostics: candidate recall (any candidate IoU ≥ 0.5), oracle gIoU, selection accuracy (among expressions with recall, selected IoU ≥ 0.5) for LV-zs, SAM3 top-score candidate, and a uniformly random candidate, and LV-zs pairwise AUC (fraction of (correct, wrong) candidate pairs of one expression ranked correctly by P(true); 0.5 = chance).

| dataset | relation | n | SAM3 | rules | LV-zs | Δ LV-zs − SAM3 | cand. recall | oracle gIoU | sel. acc LV-zs / top-score / random | LV-zs AUC | ≥ 2 cand. |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| refcoco | absolute | 856 | 0.658 / 0.735 | 0.604 / 0.671 | 0.396 / 0.431 | -0.262 | 0.654 | 0.720 | 0.423 / 0.484 / 0.386 | 0.561 | 0.660 |
| refcoco | ordinal | 771 | 0.497 / 0.547 | 0.471 / 0.514 | 0.278 / 0.298 | -0.219 | 0.628 | 0.666 | 0.291 / 0.335 / 0.233 | 0.547 | 0.664 |
| refcoco | relative | 497 | 0.361 / 0.402 | 0.373 / 0.414 | 0.268 / 0.300 | -0.093 | 0.606 | 0.609 | 0.339 / 0.425 / 0.296 | 0.552 | 0.654 |
| refcoco+ | absolute | 13 | 0.392 / 0.462 | 0.311 / 0.385 | 0.127 / 0.154 | -0.265 | 0.462 | 0.453 | 0.167 / 0.500 / 0.291 | 0.457 | 0.538 |
| refcoco+ | ordinal | 33 | 0.173 / 0.152 | 0.340 / 0.303 | 0.113 / 0.091 | -0.059 | 0.485 | 0.472 | 0.062 / 0.250 / 0.158 | 0.576 | 0.515 |
| refcoco+ | relative | 755 | 0.267 / 0.298 | 0.325 / 0.362 | 0.242 / 0.269 | -0.025 | 0.648 | 0.612 | 0.342 / 0.417 / 0.306 | 0.515 | 0.701 |
| refcocog | absolute | 131 | 0.664 / 0.756 | 0.581 / 0.641 | 0.420 / 0.466 | -0.243 | 0.626 | 0.725 | 0.439 / 0.598 / 0.460 | 0.544 | 0.573 |
| refcocog | ordinal | 89 | 0.556 / 0.640 | 0.567 / 0.640 | 0.295 / 0.337 | -0.261 | 0.607 | 0.686 | 0.259 / 0.352 / 0.321 | 0.511 | 0.685 |
| refcocog | relative | 1072 | 0.482 / 0.537 | 0.506 / 0.573 | 0.401 / 0.446 | -0.081 | 0.693 | 0.695 | 0.494 / 0.618 / 0.495 | 0.499 | 0.619 |
| all | ordinal | 893 | 0.491 / 0.542 | 0.476 / 0.518 | 0.274 / 0.295 | -0.217 | 0.620 | 0.661 | 0.282 / 0.334 / 0.240 | 0.546 | 0.661 |
| all | relative | 2324 | 0.386 / 0.431 | 0.419 / 0.470 | 0.321 / 0.357 | -0.065 | 0.660 | 0.650 | 0.415 / 0.516 / 0.396 | 0.523 | 0.653 |
| all | ordinal+relative | 3217 | 0.415 / 0.462 | 0.435 / 0.484 | 0.308 / 0.340 | -0.107 | 0.649 | 0.653 | 0.379 / 0.468 / 0.354 | 0.531 | 0.655 |
| all | absolute (1k sample) | 1000 | 0.655 / 0.734 | 0.597 / 0.663 | 0.396 / 0.432 | -0.259 | 0.648 | 0.718 | 0.423 / 0.498 / 0.394 | 0.558 | 0.647 |
| all | all | 4217 | 0.472 / 0.526 | 0.473 / 0.526 | 0.329 / 0.362 | -0.144 | 0.649 | 0.668 | 0.390 / 0.475 / 0.364 | 0.536 | 0.653 |

Target (LV-zs selection accuracy above SAM3 top-score and random-candidate selection, all 4217 expressions): 0.390 vs 0.475 / 0.364 → **FAIL**.

## Laya Vision latency (stage 2, per `predict` call incl. preprocessing, warm)

| GPU | precision | candidate calls | mean ms / candidate | median | p90 | mean s / expression (with candidates) |
|---|---|---:|---:|---:|---:|---:|
| Tesla V100-PCIE-32GB | fp16 autocast | 15464 | 49.7 | 49.5 | 51.4 | 0.249 |
