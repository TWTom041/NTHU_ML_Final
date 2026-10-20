# final on refcoco+-testB (spatial subset)

final pipeline (M4, results/final_select_dev.md): SAM3-Sp full sentence top-1; geometry rules over SAM3-Sp candidates for relative expressions with a near/next-to relation phrase (rules.NEAR), SAM3-Sp fallback.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 755 | 0.453 | 0.353 | 0.490 | 0.327 |
| absolute | 61 | 0.699 | 0.620 | 0.787 | 0.000 |
| ordinal | 28 | 0.365 | 0.288 | 0.393 | 0.000 |
| relative | 666 | 0.434 | 0.336 | 0.467 | 0.371 |
