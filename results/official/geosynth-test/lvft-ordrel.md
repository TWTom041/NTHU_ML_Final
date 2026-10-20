# lvft-ordrel on geosynth-test (spatial subset)

Track A hybrid: LV-ft reranker (dim-full-fp32head) over SAM3 candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 3000 | 0.608 | 0.556 | 0.695 | 0.658 |
| absolute | 1000 | 0.684 | 0.622 | 0.781 | 0.000 |
| ordinal | 1000 | 0.560 | 0.494 | 0.641 | 0.995 |
| relative | 1000 | 0.581 | 0.551 | 0.663 | 0.978 |
