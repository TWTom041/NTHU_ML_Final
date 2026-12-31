# Registered methods on dev (baseline_dev set, pooled RefCOCO/+/g)

Registered methods on the dev set (`baseline_dev`: 7,865 spatial + 2,000 non-spatial
RefCOCO/+/g dev expressions; tuning and selection data), compared with the dev records of the
existing methods (same expressions, joined on (dataset, sent_id)):

## gIoU by relation type

| relation | n | sam3 | rules | lv-zs | lvft-ordrel | laya-text-ft | hybrid | sam3sp | final |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| absolute | 4648 | 0.656 | 0.600 | 0.655 (n=1000) | 0.655 (n=1000) | 0.655 (n=1000) | 0.599 | 0.789 | 0.789 |
| ordinal | 893 | 0.491 | 0.476 | 0.274 | 0.530 | 0.347 | 0.476 | 0.641 | 0.641 |
| relative | 2324 | 0.386 | 0.419 | 0.321 | 0.460 | 0.409 | 0.460 | 0.534 | 0.547 |
| non-spatial | 2000 | 0.578 | 0.578 | — | — | — | 0.579 | 0.714 | 0.714 |
| ordinal+relative | 3217 | 0.415 | 0.435 | 0.308 | 0.480 | 0.392 | 0.464 | 0.564 | 0.573 |

## Paired Δ on ordinal + relative (95% bootstrap)

| method | Δ vs sam3 (ord+rel) | Δ vs lvft-ordrel (ord+rel) | Δ vs sam3sp (ord+rel) | Δ vs final (ord+rel) | routed (ord+rel) |
|---|---|---|---|---|---:|
| hybrid | +0.049 [+0.035, +0.063] | -0.015 [-0.022, -0.008] | -0.099 [-0.115, -0.083] | -0.109 [-0.126, -0.093] | 0.738 |

## Dev gap closure G on the SAM3 Agent dev225 ordinal + relative rows (as experiments/lv_ft_dev.gap_closure)

Target: dev G ≥ 0.70 and no relation type (pooled full dev: absolute / ordinal / relative) below SAM3. lv-zs / lvft-ordrel / laya-text-ft absolute = the 1,000-expression dev sample of their runs.

| method | n | gIoU (ours / SAM3 / Agent) | dev G [95% CI] | relation types below SAM3 (full dev) | target met |
|---|---:|---|---|---|---|
| rules | 150 | 0.457 / 0.415 / 0.511 | 0.44 [-0.15, 1.57] | absolute, ordinal | FAIL |
| lv-zs | 150 | 0.302 / 0.415 / 0.511 | -1.16 [-4.75, -0.29] | ordinal, relative | FAIL |
| lvft-ordrel | 150 | 0.477 / 0.415 / 0.511 | 0.64 [-0.05, 2.05] | none | FAIL |
| laya-text-ft | 150 | 0.408 / 0.415 / 0.511 | -0.07 [-1.49, 0.57] | ordinal | FAIL |
| hybrid | 150 | 0.490 / 0.415 / 0.511 | 0.78 [0.05, 2.48] | absolute, ordinal | FAIL |
| sam3sp | 150 | 0.572 / 0.415 / 0.511 | 1.63 [0.88, 5.20] | none | PASS |
| final | 150 | 0.558 / 0.415 / 0.511 | 1.48 [0.76, 4.73] | none | PASS |

### gIoU per relation type on the 225 Agent dev rows

| relation | n | sam3-agent | sam3 | rules | lv-zs | lvft-ordrel | laya-text-ft | hybrid | sam3sp | final |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| absolute | 75 | 0.559 | 0.559 | 0.563 | — | — | — | 0.563 | 0.654 | 0.654 |
| ordinal | 75 | 0.477 | 0.428 | 0.469 | 0.301 | 0.442 | 0.394 | 0.469 | 0.527 | 0.527 |
| relative | 75 | 0.546 | 0.402 | 0.445 | 0.304 | 0.511 | 0.422 | 0.511 | 0.617 | 0.589 |
| ordinal+relative | 150 | 0.511 | 0.415 | 0.457 | 0.302 | 0.477 | 0.408 | 0.490 | 0.572 | 0.558 |

## gIoU by dataset × relation

| dataset | relation | n | sam3 | rules | lv-zs | lvft-ordrel | laya-text-ft | hybrid | sam3sp | final |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| refcoco | absolute | 3961 | 0.660 | 0.603 | — | — | — | 0.603 | 0.801 | 0.801 |
| refcoco | non-spatial | 449 | 0.596 | 0.596 | — | — | — | 0.596 | 0.760 | 0.760 |
| refcoco | ordinal | 771 | 0.497 | 0.471 | 0.278 | 0.544 | 0.340 | 0.471 | 0.659 | 0.659 |
| refcoco | relative | 497 | 0.361 | 0.373 | 0.268 | 0.429 | 0.342 | 0.427 | 0.518 | 0.532 |
| refcoco+ | absolute | 62 | 0.399 | 0.415 | — | — | — | 0.415 | 0.537 | 0.537 |
| refcoco+ | non-spatial | 1004 | 0.525 | 0.525 | — | — | — | 0.526 | 0.679 | 0.679 |
| refcoco+ | ordinal | 33 | 0.173 | 0.340 | 0.113 | 0.212 | 0.188 | 0.340 | 0.232 | 0.232 |
| refcoco+ | relative | 755 | 0.267 | 0.325 | 0.242 | 0.373 | 0.328 | 0.373 | 0.418 | 0.447 |
| refcocog | absolute | 625 | 0.656 | 0.594 | — | — | — | 0.594 | 0.736 | 0.736 |
| refcocog | non-spatial | 547 | 0.662 | 0.662 | — | — | — | 0.663 | 0.740 | 0.740 |
| refcocog | ordinal | 89 | 0.556 | 0.567 | 0.295 | 0.525 | 0.469 | 0.567 | 0.642 | 0.642 |
| refcocog | relative | 1072 | 0.482 | 0.506 | 0.401 | 0.537 | 0.498 | 0.537 | 0.623 | 0.626 |
