# final on refcocog-test (spatial subset)

final pipeline (M4, results/final_select_dev.md): SAM3-Sp full sentence top-1; geometry rules over SAM3-Sp candidates for relative expressions with a near/next-to relation phrase (rules.NEAR), SAM3-Sp fallback.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 2980 | 0.673 | 0.592 | 0.762 | 0.159 |
| absolute | 980 | 0.726 | 0.667 | 0.817 | 0.000 |
| ordinal | 171 | 0.602 | 0.514 | 0.684 | 0.000 |
| relative | 1829 | 0.652 | 0.560 | 0.740 | 0.259 |
