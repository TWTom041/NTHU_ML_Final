# laya-text-ft on refcoco+-val (spatial subset)

Laya-text-ft (M5 ablation): text-only Laya (run text-v2-100m) on candidate geometry (box, area, SAM3 score) over SAM3 target-phrase candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 1060 | 0.336 | 0.239 | 0.371 | 0.679 |
| absolute | 70 | 0.501 | 0.401 | 0.557 | 0.000 |
| ordinal | 43 | 0.395 | 0.251 | 0.395 | 0.674 |
| relative | 947 | 0.321 | 0.227 | 0.356 | 0.730 |
