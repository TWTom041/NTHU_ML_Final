# LV-ft (fine-tuned Laya Vision reranker) vs plain SAM3, rules, LV-zs — dev

Run `dim-25m-fp32head`: variant **dim**, freeze `full`, 8015 steps × 16 (1.80 passes over 71341 training candidates, 25 min), fp16 autocast + GradScaler, laya RLCD objective; noul temperature 2.770 fitted on 3524 held-out synth-pool candidates; decision head in fp32; GradScaler-skipped steps: 8. Expressions without candidates fall back to plain SAM3 top-1.

## Variant comparison (short runs; held-out synth-pool candidates and the 300-expression dev subset)

| run | variant | min | steps | held-out AUC | held-out sel. acc | dev300 LV-ft gIoU | dev300 sel. acc | dev300 AUC | dev300 SAM3 / LV-zs gIoU |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dim-short | dim | 10 | 3186 | 0.860 | 0.700 | 0.491 | 0.677 | 0.842 | 0.489 / 0.323 |
| outline-short | outline | 10 | 3187 | 0.839 | 0.668 | 0.461 | 0.609 | 0.821 | 0.489 / 0.323 |

## Held-out synth-pool candidates (training data distribution), zero-shot → fine-tuned

| relation | pairwise AUC | selection acc |
|---|---:|---:|
| all | 0.526 → 0.885 | 0.401 → 0.750 |
| absolute | 0.564 → 0.954 | 0.503 → 0.899 |
| ordinal | 0.526 → 0.920 | 0.278 → 0.753 |
| relative | 0.511 → 0.828 | 0.416 → 0.672 |

## Full dev comparison

gIoU / Acc@0.5. Selection accuracy: among expressions with candidate recall, selected IoU ≥ 0.5. AUC: within-expression pairwise ranking of (correct, wrong) candidates, 0.5 = chance. Routers: LV-ft on the named relation types, plain SAM3 elsewhere.

| dataset | relation | n | SAM3 | rules | LV-zs | LV-ft | LV-ft rel | LV-ft ord+rel | Δ LV-ft − SAM3 | oracle gIoU | sel. acc LV-ft / LV-zs / top-score / random | AUC LV-ft / LV-zs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| refcoco | absolute | 856 | 0.658 / 0.735 | 0.604 / 0.671 | 0.396 / 0.431 | 0.647 / 0.724 | 0.658 / 0.735 | 0.658 / 0.735 | -0.011 | 0.720 | 0.871 / 0.423 / 0.484 / 0.386 | 0.936 / 0.561 |
| refcoco | ordinal | 771 | 0.497 / 0.547 | 0.471 / 0.514 | 0.278 / 0.298 | 0.542 / 0.597 | 0.497 / 0.547 | 0.542 / 0.597 | +0.045 | 0.666 | 0.767 / 0.291 / 0.335 / 0.233 | 0.936 / 0.547 |
| refcoco | relative | 497 | 0.361 / 0.402 | 0.373 / 0.414 | 0.268 / 0.300 | 0.411 / 0.465 | 0.411 / 0.465 | 0.411 / 0.465 | +0.050 | 0.609 | 0.611 / 0.339 / 0.425 / 0.296 | 0.858 / 0.552 |
| refcoco+ | absolute | 13 | 0.392 / 0.462 | 0.311 / 0.385 | 0.127 / 0.154 | 0.324 / 0.385 | 0.392 / 0.462 | 0.392 / 0.462 | -0.068 | 0.453 | 0.667 / 0.167 / 0.500 / 0.291 | 0.829 / 0.457 |
| refcoco+ | ordinal | 33 | 0.173 / 0.152 | 0.340 / 0.303 | 0.113 / 0.091 | 0.308 / 0.333 | 0.173 / 0.152 | 0.308 / 0.333 | +0.135 | 0.472 | 0.562 / 0.062 / 0.250 / 0.158 | 0.818 / 0.576 |
| refcoco+ | relative | 755 | 0.267 / 0.298 | 0.325 / 0.362 | 0.242 / 0.269 | 0.363 / 0.404 | 0.363 / 0.404 | 0.363 / 0.404 | +0.096 | 0.612 | 0.550 / 0.342 / 0.417 / 0.306 | 0.824 / 0.515 |
| refcocog | absolute | 131 | 0.664 / 0.756 | 0.581 / 0.641 | 0.420 / 0.466 | 0.627 / 0.695 | 0.664 / 0.756 | 0.664 / 0.756 | -0.037 | 0.725 | 0.805 / 0.439 / 0.598 / 0.460 | 0.819 / 0.544 |
| refcocog | ordinal | 89 | 0.556 / 0.640 | 0.567 / 0.640 | 0.295 / 0.337 | 0.518 / 0.596 | 0.556 / 0.640 | 0.518 / 0.596 | -0.038 | 0.686 | 0.685 / 0.259 / 0.352 / 0.321 | 0.826 / 0.511 |
| refcocog | relative | 1072 | 0.482 / 0.537 | 0.506 / 0.573 | 0.401 / 0.446 | 0.525 / 0.591 | 0.525 / 0.591 | 0.525 / 0.591 | +0.043 | 0.695 | 0.704 / 0.494 / 0.618 / 0.495 | 0.777 / 0.499 |
| all | ordinal | 893 | 0.491 / 0.542 | 0.476 / 0.518 | 0.274 / 0.295 | 0.531 / 0.587 | 0.491 / 0.542 | 0.531 / 0.587 | +0.040 | 0.661 | 0.753 / 0.282 / 0.334 / 0.240 | 0.924 / 0.546 |
| all | relative | 2324 | 0.386 / 0.431 | 0.419 / 0.470 | 0.321 / 0.357 | 0.448 / 0.503 | 0.448 / 0.503 | 0.448 / 0.503 | +0.062 | 0.650 | 0.637 / 0.415 / 0.516 / 0.396 | 0.823 / 0.523 |
| all | ordinal+relative | 3217 | 0.415 / 0.462 | 0.435 / 0.484 | 0.308 / 0.340 | 0.471 / 0.527 | 0.460 / 0.514 | 0.471 / 0.527 | +0.056 | 0.653 | 0.667 / 0.379 / 0.468 / 0.354 | 0.859 / 0.531 |
| all | absolute (1k sample) | 1000 | 0.655 / 0.734 | 0.597 / 0.663 | 0.396 / 0.432 | 0.640 / 0.716 | 0.655 / 0.734 | 0.655 / 0.734 | -0.015 | 0.718 | 0.861 / 0.423 / 0.498 / 0.394 | 0.925 / 0.558 |
| all | all | 4217 | 0.472 / 0.526 | 0.473 / 0.526 | 0.329 / 0.362 | 0.511 / 0.571 | 0.506 / 0.566 | 0.515 / 0.576 | +0.039 | 0.668 | 0.713 / 0.390 / 0.475 / 0.364 | 0.871 / 0.536 |

Best simple router (overall dev gIoU): **LV-ft ord+rel**.

## A-G4 (SPEC 5.1: dev G ≥ 0.70 for the hybrid; no relation type below SAM3)

| method | relation types below SAM3 | ord+rel gIoU gain | dev G [95% bootstrap CI] (n, ours / SAM3 / Agent) | verdict |
|---|---|---:|---:|---|
| LV-ft | absolute (1k sample) | +0.056 | 0.73 [0.04, 2.22] (150, 0.485 / 0.415 / 0.511) | FAIL |
| LV-ft rel | none | +0.045 | 0.38 [-0.33, 1.37] (150, 0.451 / 0.415 / 0.511) | FAIL |
| LV-ft ord+rel | none | +0.056 | 0.73 [0.04, 2.22] (150, 0.485 / 0.415 / 0.511) | PASS |

## LV-ft latency (stage 2, per `predict` call incl. preprocessing, warm)

| GPU | precision | candidate calls | mean ms / candidate | median | p90 | mean s / expression (with candidates) |
|---|---|---:|---:|---:|---:|---:|
| Tesla V100-PCIE-32GB | fp16 autocast | 15467 | 50.1 | 49.8 | 51.9 | 0.250 |
