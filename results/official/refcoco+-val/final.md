# final on refcoco+-val (spatial subset)

final pipeline (M4, results/final_select_dev.md): SAM3-Sp full sentence top-1; geometry rules over SAM3-Sp candidates for relative expressions with a near/next-to relation phrase (rules.NEAR), SAM3-Sp fallback.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 1060 | 0.464 | 0.330 | 0.517 | 0.362 |
| absolute | 70 | 0.590 | 0.486 | 0.671 | 0.000 |
| ordinal | 43 | 0.471 | 0.346 | 0.535 | 0.000 |
| relative | 947 | 0.455 | 0.319 | 0.505 | 0.405 |
