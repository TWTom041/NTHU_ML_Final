# final on refcoco-val (spatial subset)

final pipeline (M4, results/final_select_dev.md): SAM3-Sp full sentence top-1; geometry rules over SAM3-Sp candidates for relative expressions with a near/next-to relation phrase (rules.NEAR), SAM3-Sp fallback.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 6518 | 0.750 | 0.706 | 0.837 | 0.020 |
| absolute | 4941 | 0.802 | 0.774 | 0.892 | 0.000 |
| ordinal | 911 | 0.653 | 0.559 | 0.738 | 0.000 |
| relative | 666 | 0.498 | 0.368 | 0.566 | 0.195 |
