# rules-rel on geosynth-test (spatial subset)

geometry rules for relative expressions only, plain SAM3 otherwise.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 3000 | 0.615 | 0.550 | 0.702 | 0.296 |
| absolute | 1000 | 0.684 | 0.622 | 0.781 | 0.000 |
| ordinal | 1000 | 0.535 | 0.405 | 0.612 | 0.000 |
| relative | 1000 | 0.626 | 0.605 | 0.714 | 0.888 |
