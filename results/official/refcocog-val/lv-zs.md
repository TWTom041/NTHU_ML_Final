# lv-zs on refcocog-val (spatial subset)

LV-zs: zero-shot Laya Vision (thaitea/laya-vision, `dim` rendering) argmax over SAM3 target-phrase candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 1512 | 0.479 | 0.403 | 0.532 | 0.534 |
| absolute | 503 | 0.656 | 0.603 | 0.724 | 0.000 |
| ordinal | 89 | 0.257 | 0.178 | 0.281 | 0.809 |
| relative | 920 | 0.404 | 0.327 | 0.451 | 0.800 |
