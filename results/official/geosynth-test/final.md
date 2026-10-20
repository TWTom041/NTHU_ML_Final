# final on geosynth-test (spatial subset)

final pipeline (M4, results/final_select_dev.md): SAM3-Sp full sentence top-1; geometry rules over SAM3-Sp candidates for relative expressions with a near/next-to relation phrase (rules.NEAR), SAM3-Sp fallback.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 3000 | 0.647 | 0.552 | 0.734 | 0.140 |
| absolute | 1000 | 0.688 | 0.577 | 0.780 | 0.000 |
| ordinal | 1000 | 0.614 | 0.506 | 0.701 | 0.000 |
| relative | 1000 | 0.638 | 0.562 | 0.721 | 0.420 |
