# lvft-ordrel on refcoco+-testB (spatial subset)

Track A hybrid: LV-ft reranker (dim-full-fp32head) over SAM3 candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 755 | 0.370 | 0.309 | 0.408 | 0.723 |
| absolute | 61 | 0.559 | 0.494 | 0.623 | 0.000 |
| ordinal | 28 | 0.287 | 0.186 | 0.286 | 0.607 |
| relative | 666 | 0.357 | 0.300 | 0.393 | 0.794 |
