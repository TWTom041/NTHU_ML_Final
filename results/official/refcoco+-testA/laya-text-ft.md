# laya-text-ft on refcoco+-testA (spatial subset)

Laya-text-ft (M5 ablation): text-only Laya (run text-v2-100m) on candidate geometry (box, area, SAM3 score) over SAM3 target-phrase candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 322 | 0.361 | 0.251 | 0.413 | 0.661 |
| absolute | 16 | 0.309 | 0.282 | 0.375 | 0.000 |
| ordinal | 9 | 0.379 | 0.195 | 0.444 | 0.333 |
| relative | 297 | 0.364 | 0.254 | 0.414 | 0.707 |
