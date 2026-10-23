# laya-text-ft on refcoco+-testB (spatial subset)

Laya-text-ft (M5 ablation): text-only Laya (run text-v2-100m) on candidate geometry (box, area, SAM3 score) over SAM3 target-phrase candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 755 | 0.352 | 0.262 | 0.388 | 0.723 |
| absolute | 61 | 0.559 | 0.494 | 0.623 | 0.000 |
| ordinal | 28 | 0.201 | 0.137 | 0.179 | 0.607 |
| relative | 666 | 0.340 | 0.248 | 0.375 | 0.794 |
