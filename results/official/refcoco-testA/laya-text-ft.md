# laya-text-ft on refcoco-testA (spatial subset)

Laya-text-ft (M5 ablation): text-only Laya (run text-v2-100m) on candidate geometry (box, area, SAM3 score) over SAM3 target-phrase candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 2801 | 0.599 | 0.543 | 0.673 | 0.163 |
| absolute | 2133 | 0.670 | 0.632 | 0.753 | 0.000 |
| ordinal | 401 | 0.372 | 0.264 | 0.416 | 0.726 |
| relative | 267 | 0.371 | 0.236 | 0.416 | 0.622 |
