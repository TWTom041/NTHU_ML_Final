# rules-rel on geosynth-dev (spatial subset)

geometry rules for relative expressions only, plain SAM3 otherwise.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 3000 | 0.613 | 0.542 | 0.703 | 0.292 |
| absolute | 1000 | 0.672 | 0.608 | 0.774 | 0.000 |
| ordinal | 1000 | 0.531 | 0.434 | 0.608 | 0.000 |
| relative | 1000 | 0.636 | 0.582 | 0.728 | 0.876 |
