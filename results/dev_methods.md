# Registered methods on dev (baseline_dev set, pooled RefCOCO/+/g)

Registered methods on the dev set (`baseline_dev`: 7,865 spatial + 2,000 non-spatial
RefCOCO/+/g dev expressions; D5, tuning/selection data), compared with the dev records of the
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
