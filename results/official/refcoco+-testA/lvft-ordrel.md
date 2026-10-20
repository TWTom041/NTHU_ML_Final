# lvft-ordrel on refcoco+-testA (spatial subset)

Track A hybrid: LV-ft reranker (dim-full-fp32head) over SAM3 candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 322 | 0.346 | 0.259 | 0.398 | 0.661 |
| absolute | 16 | 0.309 | 0.282 | 0.375 | 0.000 |
| ordinal | 9 | 0.393 | 0.186 | 0.444 | 0.333 |
| relative | 297 | 0.347 | 0.263 | 0.397 | 0.707 |
