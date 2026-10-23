# lv-zs on geosynth-dev (spatial subset)

LV-zs: zero-shot Laya Vision (thaitea/laya-vision, `dim` rendering) argmax over SAM3 target-phrase candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 3000 | 0.390 | 0.338 | 0.445 | 0.652 |
| absolute | 1000 | 0.672 | 0.608 | 0.774 | 0.000 |
| ordinal | 1000 | 0.211 | 0.180 | 0.236 | 0.985 |
| relative | 1000 | 0.286 | 0.249 | 0.325 | 0.970 |
