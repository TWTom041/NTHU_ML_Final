# final on refcoco-testB (spatial subset)

final pipeline (M4, results/final_select_dev.md): SAM3-Sp full sentence top-1; geometry rules over SAM3-Sp candidates for relative expressions with a near/next-to relation phrase (rules.NEAR), SAM3-Sp fallback.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 3667 | 0.720 | 0.665 | 0.798 | 0.019 |
| absolute | 2710 | 0.785 | 0.747 | 0.871 | 0.000 |
| ordinal | 559 | 0.570 | 0.451 | 0.624 | 0.000 |
| relative | 398 | 0.487 | 0.371 | 0.543 | 0.178 |
