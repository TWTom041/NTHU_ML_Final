# laya-text-ft on refcocog-test (spatial subset)

Laya-text-ft (M5 ablation): text-only Laya (run text-v2-100m) on candidate geometry (box, area, SAM3 score) over SAM3 target-phrase candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 2980 | 0.554 | 0.454 | 0.623 | 0.531 |
| absolute | 980 | 0.645 | 0.595 | 0.721 | 0.000 |
| ordinal | 171 | 0.357 | 0.220 | 0.392 | 0.760 |
| relative | 1829 | 0.523 | 0.407 | 0.592 | 0.793 |
