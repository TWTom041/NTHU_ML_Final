# lvft-ordrel on refcocog-val (spatial subset)

Track A hybrid: LV-ft reranker (dim-full-fp32head) over SAM3 candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 1512 | 0.575 | 0.503 | 0.640 | 0.534 |
| absolute | 503 | 0.656 | 0.603 | 0.724 | 0.000 |
| ordinal | 89 | 0.503 | 0.386 | 0.551 | 0.809 |
| relative | 920 | 0.538 | 0.462 | 0.603 | 0.800 |
