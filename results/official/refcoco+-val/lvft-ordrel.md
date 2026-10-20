# lvft-ordrel on refcoco+-val (spatial subset)

Track A hybrid: LV-ft reranker (dim-full-fp32head) over SAM3 candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 1060 | 0.382 | 0.273 | 0.425 | 0.679 |
| absolute | 70 | 0.501 | 0.401 | 0.557 | 0.000 |
| ordinal | 43 | 0.490 | 0.314 | 0.488 | 0.674 |
| relative | 947 | 0.369 | 0.263 | 0.413 | 0.730 |
