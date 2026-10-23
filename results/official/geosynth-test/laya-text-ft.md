# laya-text-ft on geosynth-test (spatial subset)

Laya-text-ft (M5 ablation): text-only Laya (run text-v2-100m) on candidate geometry (box, area, SAM3 score) over SAM3 target-phrase candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 3000 | 0.547 | 0.475 | 0.624 | 0.658 |
| absolute | 1000 | 0.684 | 0.622 | 0.781 | 0.000 |
| ordinal | 1000 | 0.426 | 0.341 | 0.487 | 0.995 |
| relative | 1000 | 0.530 | 0.488 | 0.603 | 0.978 |
