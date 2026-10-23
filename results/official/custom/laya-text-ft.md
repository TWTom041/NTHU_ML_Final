# laya-text-ft on custom (spatial subset)

Laya-text-ft (M5 ablation): text-only Laya (run text-v2-100m) on candidate geometry (box, area, SAM3 score) over SAM3 target-phrase candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 211 | 0.409 | 0.247 | 0.450 | 0.441 |
| absolute | 70 | 0.536 | 0.332 | 0.571 | 0.000 |
| ordinal | 61 | 0.315 | 0.136 | 0.344 | 0.574 |
| relative | 80 | 0.370 | 0.251 | 0.425 | 0.725 |
