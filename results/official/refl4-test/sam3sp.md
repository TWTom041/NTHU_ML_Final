# sam3sp on refl4-test (spatial subset)

SAM3-Sp v2 control (B4: LoRA text r1 + fusion r9, referring + localization loss): full sentence, top-1 query.

| subset | n | box gIoU | box cIoU | box Acc@0.5 | n mask | mask gIoU | mask cIoU | mask Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| spatial | 24364 | 0.674 | 0.468 | 0.712 | 16073 | 0.711 | 0.645 | 0.796 | 0.000 |
| absolute | 8401 | 0.705 | 0.529 | 0.745 | 5618 | 0.761 | 0.714 | 0.850 | 0.000 |
| ordinal | 1399 | 0.610 | 0.431 | 0.632 | 1054 | 0.633 | 0.548 | 0.713 | 0.000 |
| relative | 14564 | 0.662 | 0.430 | 0.700 | 9401 | 0.689 | 0.607 | 0.773 | 0.000 |
