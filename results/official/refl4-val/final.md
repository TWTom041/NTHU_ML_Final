# final on refl4-val (spatial subset)

final pipeline (M4, results/final_select_dev.md): SAM3-Sp full sentence top-1; geometry rules over SAM3-Sp candidates for relative expressions with a near/next-to relation phrase (rules.NEAR), SAM3-Sp fallback.

| subset | n | box gIoU | box cIoU | box Acc@0.5 | n mask | mask gIoU | mask cIoU | mask Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| spatial | 10202 | 0.661 | 0.459 | 0.700 | 6852 | 0.698 | 0.627 | 0.783 | 0.138 |
| absolute | 3551 | 0.718 | 0.550 | 0.762 | 2474 | 0.765 | 0.725 | 0.856 | 0.000 |
| ordinal | 570 | 0.639 | 0.545 | 0.668 | 425 | 0.651 | 0.554 | 0.727 | 0.000 |
| relative | 6081 | 0.629 | 0.392 | 0.667 | 3953 | 0.661 | 0.567 | 0.743 | 0.232 |
