# final on refcoco-testA (spatial subset)

final pipeline (M4, results/final_select_dev.md): SAM3-Sp full sentence top-1; geometry rules over SAM3-Sp candidates for relative expressions with a near/next-to relation phrase (rules.NEAR), SAM3-Sp fallback.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 2801 | 0.782 | 0.754 | 0.883 | 0.013 |
| absolute | 2133 | 0.819 | 0.804 | 0.923 | 0.000 |
| ordinal | 401 | 0.742 | 0.685 | 0.840 | 0.000 |
| relative | 267 | 0.547 | 0.398 | 0.625 | 0.139 |
