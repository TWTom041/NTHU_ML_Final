# lv-zs on refcoco-testB (spatial subset)

LV-zs: zero-shot Laya Vision (thaitea/laya-vision, `dim` rendering) argmax over SAM3 target-phrase candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 3667 | 0.566 | 0.489 | 0.625 | 0.191 |
| absolute | 2710 | 0.678 | 0.603 | 0.755 | 0.000 |
| ordinal | 559 | 0.226 | 0.162 | 0.225 | 0.710 |
| relative | 398 | 0.284 | 0.210 | 0.304 | 0.761 |
