# lv-zs on refl4-val (spatial subset)

LV-zs: zero-shot Laya Vision (thaitea/laya-vision, `dim` rendering) argmax over SAM3 target-phrase candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | box gIoU | box cIoU | box Acc@0.5 | n mask | mask gIoU | mask cIoU | mask Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| spatial | 10202 | 0.548 | 0.380 | 0.564 | 6852 | 0.510 | 0.418 | 0.568 | 0.428 |
| absolute | 3551 | 0.671 | 0.496 | 0.702 | 2474 | 0.658 | 0.557 | 0.735 | 0.000 |
| ordinal | 570 | 0.431 | 0.280 | 0.432 | 425 | 0.408 | 0.280 | 0.449 | 0.488 |
| relative | 6081 | 0.487 | 0.314 | 0.495 | 3953 | 0.428 | 0.337 | 0.476 | 0.672 |
