# final on refcocog-val (spatial subset)

final pipeline (M4, results/final_select_dev.md): SAM3-Sp full sentence top-1; geometry rules over SAM3-Sp candidates for relative expressions with a near/next-to relation phrase (rules.NEAR), SAM3-Sp fallback.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 1512 | 0.663 | 0.589 | 0.744 | 0.147 |
| absolute | 503 | 0.743 | 0.711 | 0.835 | 0.000 |
| ordinal | 89 | 0.562 | 0.498 | 0.618 | 0.000 |
| relative | 920 | 0.628 | 0.533 | 0.707 | 0.241 |
