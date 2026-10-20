# lvft-ordrel on refl4-val (spatial subset)

Track A hybrid: LV-ft reranker (dim-full-fp32head) over SAM3 candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | box gIoU | box cIoU | box Acc@0.5 | n mask | mask gIoU | mask cIoU | mask Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| spatial | 10202 | 0.623 | 0.415 | 0.648 | 6852 | 0.603 | 0.498 | 0.674 | 0.428 |
| absolute | 3551 | 0.671 | 0.496 | 0.702 | 2474 | 0.658 | 0.557 | 0.735 | 0.000 |
| ordinal | 570 | 0.532 | 0.368 | 0.546 | 425 | 0.529 | 0.374 | 0.591 | 0.488 |
| relative | 6081 | 0.603 | 0.366 | 0.626 | 3953 | 0.576 | 0.468 | 0.645 | 0.672 |
