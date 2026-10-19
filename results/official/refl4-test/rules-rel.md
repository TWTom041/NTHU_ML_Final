# rules-rel on refl4-test (spatial subset)

geometry rules for relative expressions only, plain SAM3 otherwise.

| subset | n | box gIoU | box cIoU | box Acc@0.5 | n mask | mask gIoU | mask cIoU | mask Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| spatial | 24364 | 0.602 | 0.427 | 0.623 | 16073 | 0.569 | 0.466 | 0.633 | 0.192 |
| absolute | 8401 | 0.663 | 0.501 | 0.693 | 5618 | 0.642 | 0.553 | 0.717 | 0.000 |
| ordinal | 1399 | 0.522 | 0.353 | 0.530 | 1054 | 0.491 | 0.344 | 0.539 | 0.000 |
| relative | 14564 | 0.575 | 0.386 | 0.592 | 9401 | 0.534 | 0.422 | 0.593 | 0.322 |
