# lvft-ordrel on refcoco-testB (spatial subset)

Track A hybrid: LV-ft reranker (dim-full-fp32head) over SAM3 candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 3667 | 0.612 | 0.527 | 0.677 | 0.191 |
| absolute | 2710 | 0.678 | 0.603 | 0.755 | 0.000 |
| ordinal | 559 | 0.432 | 0.310 | 0.460 | 0.710 |
| relative | 398 | 0.420 | 0.318 | 0.455 | 0.761 |
