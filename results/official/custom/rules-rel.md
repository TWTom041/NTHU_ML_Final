# rules-rel on custom (spatial subset)

geometry rules for relative expressions only, plain SAM3 otherwise.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 211 | 0.483 | 0.303 | 0.526 | 0.180 |
| absolute | 70 | 0.536 | 0.332 | 0.571 | 0.000 |
| ordinal | 61 | 0.517 | 0.286 | 0.557 | 0.000 |
| relative | 80 | 0.410 | 0.284 | 0.463 | 0.475 |
