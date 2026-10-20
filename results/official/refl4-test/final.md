# final on refl4-test (spatial subset)

final pipeline (M4, results/final_select_dev.md): SAM3-Sp full sentence top-1; geometry rules over SAM3-Sp candidates for relative expressions with a near/next-to relation phrase (rules.NEAR), SAM3-Sp fallback.

| subset | n | box gIoU | box cIoU | box Acc@0.5 | n mask | mask gIoU | mask cIoU | mask Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| spatial | 24364 | 0.657 | 0.454 | 0.695 | 16073 | 0.698 | 0.626 | 0.781 | 0.135 |
| absolute | 8401 | 0.705 | 0.529 | 0.745 | 5618 | 0.761 | 0.714 | 0.850 | 0.000 |
| ordinal | 1399 | 0.610 | 0.431 | 0.632 | 1054 | 0.633 | 0.548 | 0.713 | 0.000 |
| relative | 14564 | 0.634 | 0.407 | 0.672 | 9401 | 0.668 | 0.576 | 0.748 | 0.226 |
