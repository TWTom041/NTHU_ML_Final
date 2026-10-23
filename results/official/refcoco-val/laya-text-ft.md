# laya-text-ft on refcoco-val (spatial subset)

Laya-text-ft (M5 ablation): text-only Laya (run text-v2-100m) on candidate geometry (box, area, SAM3 score) over SAM3 target-phrase candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 6518 | 0.594 | 0.518 | 0.660 | 0.175 |
| absolute | 4941 | 0.678 | 0.617 | 0.755 | 0.000 |
| ordinal | 911 | 0.321 | 0.203 | 0.349 | 0.726 |
| relative | 666 | 0.346 | 0.227 | 0.386 | 0.722 |
