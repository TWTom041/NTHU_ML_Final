# laya-text-ft on refl4-val (spatial subset)

Laya-text-ft (M5 ablation): text-only Laya (run text-v2-100m) on candidate geometry (box, area, SAM3 score) over SAM3 target-phrase candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | box gIoU | box cIoU | box Acc@0.5 | n mask | mask gIoU | mask cIoU | mask Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| spatial | 10202 | 0.601 | 0.395 | 0.625 | 6852 | 0.567 | 0.458 | 0.634 | 0.428 |
| absolute | 3551 | 0.671 | 0.496 | 0.702 | 2474 | 0.658 | 0.557 | 0.735 | 0.000 |
| ordinal | 570 | 0.447 | 0.273 | 0.454 | 425 | 0.425 | 0.283 | 0.473 | 0.488 |
| relative | 6081 | 0.575 | 0.345 | 0.596 | 3953 | 0.525 | 0.407 | 0.588 | 0.672 |
