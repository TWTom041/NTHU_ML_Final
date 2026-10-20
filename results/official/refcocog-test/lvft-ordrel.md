# lvft-ordrel on refcocog-test (spatial subset)

Track A hybrid: LV-ft reranker (dim-full-fp32head) over SAM3 candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 2980 | 0.575 | 0.482 | 0.647 | 0.531 |
| absolute | 980 | 0.645 | 0.595 | 0.721 | 0.000 |
| ordinal | 171 | 0.470 | 0.316 | 0.509 | 0.760 |
| relative | 1829 | 0.547 | 0.442 | 0.620 | 0.793 |
