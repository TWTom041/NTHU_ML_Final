# lv-zs on custom (spatial subset)

LV-zs: zero-shot Laya Vision (thaitea/laya-vision, `dim` rendering) argmax over SAM3 target-phrase candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 211 | 0.368 | 0.215 | 0.403 | 0.441 |
| absolute | 70 | 0.536 | 0.332 | 0.571 | 0.000 |
| ordinal | 61 | 0.270 | 0.098 | 0.295 | 0.574 |
| relative | 80 | 0.295 | 0.187 | 0.338 | 0.725 |
