# sam3 on refl4-test (spatial subset)

plain SAM3: full sentence as prompt, top-1 query.

| subset | n | box gIoU | box cIoU | box Acc@0.5 | n mask | mask gIoU | mask cIoU | mask Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| spatial | 24364 | 0.607 | 0.411 | 0.629 | 16073 | 0.574 | 0.466 | 0.638 | 0.000 |
| absolute | 8401 | 0.662 | 0.501 | 0.693 | 5618 | 0.642 | 0.553 | 0.717 | 0.000 |
| ordinal | 1399 | 0.522 | 0.353 | 0.530 | 1054 | 0.491 | 0.344 | 0.539 | 0.000 |
| relative | 14564 | 0.584 | 0.361 | 0.601 | 9401 | 0.543 | 0.424 | 0.601 | 0.000 |
