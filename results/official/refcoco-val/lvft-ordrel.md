# lvft-ordrel on refcoco-val (spatial subset)

Track A hybrid: LV-ft reranker (dim-full-fp32head) over SAM3 candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 6518 | 0.623 | 0.550 | 0.695 | 0.175 |
| absolute | 4941 | 0.678 | 0.617 | 0.755 | 0.000 |
| ordinal | 911 | 0.484 | 0.357 | 0.536 | 0.726 |
| relative | 666 | 0.412 | 0.292 | 0.465 | 0.722 |
