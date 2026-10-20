# lvft-ordrel on custom (spatial subset)

Track A hybrid: LV-ft reranker (dim-full-fp32head) over SAM3 candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 211 | 0.422 | 0.281 | 0.464 | 0.441 |
| absolute | 70 | 0.536 | 0.332 | 0.571 | 0.000 |
| ordinal | 61 | 0.362 | 0.172 | 0.393 | 0.574 |
| relative | 80 | 0.368 | 0.304 | 0.425 | 0.725 |
