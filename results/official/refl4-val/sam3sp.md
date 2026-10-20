# sam3sp on refl4-val (spatial subset)

SAM3-Sp v2 control (B4: LoRA text r1 + fusion r9, referring + localization loss): full sentence, top-1 query.

| subset | n | box gIoU | box cIoU | box Acc@0.5 | n mask | mask gIoU | mask cIoU | mask Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| spatial | 10202 | 0.679 | 0.474 | 0.719 | 6852 | 0.713 | 0.649 | 0.800 | 0.000 |
| absolute | 3551 | 0.718 | 0.550 | 0.762 | 2474 | 0.765 | 0.725 | 0.856 | 0.000 |
| ordinal | 570 | 0.639 | 0.545 | 0.668 | 425 | 0.651 | 0.554 | 0.727 | 0.000 |
| relative | 6081 | 0.660 | 0.415 | 0.700 | 3953 | 0.687 | 0.604 | 0.774 | 0.000 |
