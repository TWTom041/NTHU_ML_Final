# lvft-ordrel on geosynth-dev (spatial subset)

Track A hybrid: LV-ft reranker (dim-full-fp32head) over SAM3 candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 3000 | 0.589 | 0.517 | 0.673 | 0.652 |
| absolute | 1000 | 0.672 | 0.608 | 0.774 | 0.000 |
| ordinal | 1000 | 0.525 | 0.453 | 0.596 | 0.985 |
| relative | 1000 | 0.570 | 0.498 | 0.648 | 0.970 |
