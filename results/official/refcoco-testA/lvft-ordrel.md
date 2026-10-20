# lvft-ordrel on refcoco-testA (spatial subset)

Track A hybrid: LV-ft reranker (dim-full-fp32head) over SAM3 candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 2801 | 0.629 | 0.576 | 0.706 | 0.163 |
| absolute | 2133 | 0.670 | 0.632 | 0.753 | 0.000 |
| ordinal | 401 | 0.569 | 0.462 | 0.638 | 0.726 |
| relative | 267 | 0.386 | 0.265 | 0.431 | 0.622 |
