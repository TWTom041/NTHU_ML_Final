# final on custom (spatial subset)

final pipeline (M4, results/final_select_dev.md): SAM3-Sp full sentence top-1; geometry rules over SAM3-Sp candidates for relative expressions with a near/next-to relation phrase (rules.NEAR), SAM3-Sp fallback.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 211 | 0.485 | 0.351 | 0.550 | 0.057 |
| absolute | 70 | 0.534 | 0.402 | 0.600 | 0.000 |
| ordinal | 61 | 0.463 | 0.301 | 0.508 | 0.000 |
| relative | 80 | 0.458 | 0.336 | 0.537 | 0.150 |
