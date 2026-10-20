# lvft-ordrel on refl4-test (spatial subset)

Track A hybrid: LV-ft reranker (dim-full-fp32head) over SAM3 candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | box gIoU | box cIoU | box Acc@0.5 | n mask | mask gIoU | mask cIoU | mask Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| spatial | 24364 | 0.622 | 0.438 | 0.647 | 16073 | 0.598 | 0.497 | 0.669 | 0.423 |
| absolute | 8401 | 0.662 | 0.501 | 0.693 | 5618 | 0.642 | 0.553 | 0.716 | 0.000 |
| ordinal | 1399 | 0.503 | 0.346 | 0.511 | 1054 | 0.487 | 0.339 | 0.534 | 0.479 |
| relative | 14564 | 0.610 | 0.406 | 0.634 | 9401 | 0.584 | 0.476 | 0.656 | 0.662 |
