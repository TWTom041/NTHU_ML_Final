# final on geosynth-dev (spatial subset)

final pipeline (M4, results/final_select_dev.md): SAM3-Sp full sentence top-1; geometry rules over SAM3-Sp candidates for relative expressions with a near/next-to relation phrase (rules.NEAR), SAM3-Sp fallback.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 3000 | 0.632 | 0.542 | 0.719 | 0.136 |
| absolute | 1000 | 0.686 | 0.572 | 0.777 | 0.000 |
| ordinal | 1000 | 0.577 | 0.496 | 0.658 | 0.000 |
| relative | 1000 | 0.632 | 0.551 | 0.722 | 0.408 |
