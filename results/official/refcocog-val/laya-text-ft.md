# laya-text-ft on refcocog-val (spatial subset)

Laya-text-ft (M5 ablation): text-only Laya (run text-v2-100m) on candidate geometry (box, area, SAM3 score) over SAM3 target-phrase candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 1512 | 0.553 | 0.456 | 0.616 | 0.534 |
| absolute | 503 | 0.656 | 0.603 | 0.724 | 0.000 |
| ordinal | 89 | 0.338 | 0.219 | 0.371 | 0.809 |
| relative | 920 | 0.518 | 0.408 | 0.580 | 0.800 |
