# laya-text-ft on refcoco-testB (spatial subset)

Laya-text-ft (M5 ablation): text-only Laya (run text-v2-100m) on candidate geometry (box, area, SAM3 score) over SAM3 target-phrase candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 3667 | 0.590 | 0.503 | 0.655 | 0.191 |
| absolute | 2710 | 0.678 | 0.603 | 0.755 | 0.000 |
| ordinal | 559 | 0.324 | 0.206 | 0.343 | 0.710 |
| relative | 398 | 0.370 | 0.264 | 0.412 | 0.761 |
