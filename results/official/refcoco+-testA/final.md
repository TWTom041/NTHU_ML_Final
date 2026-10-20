# final on refcoco+-testA (spatial subset)

final pipeline (M4, results/final_select_dev.md): SAM3-Sp full sentence top-1; geometry rules over SAM3-Sp candidates for relative expressions with a near/next-to relation phrase (rules.NEAR), SAM3-Sp fallback.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 322 | 0.500 | 0.378 | 0.565 | 0.373 |
| absolute | 16 | 0.567 | 0.507 | 0.625 | 0.000 |
| ordinal | 9 | 0.296 | 0.267 | 0.333 | 0.000 |
| relative | 297 | 0.502 | 0.377 | 0.569 | 0.404 |
