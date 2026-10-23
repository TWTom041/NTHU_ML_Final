# lv-zs on refcoco+-testA (spatial subset)

LV-zs: zero-shot Laya Vision (thaitea/laya-vision, `dim` rendering) argmax over SAM3 target-phrase candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 322 | 0.240 | 0.163 | 0.264 | 0.661 |
| absolute | 16 | 0.309 | 0.282 | 0.375 | 0.000 |
| ordinal | 9 | 0.393 | 0.186 | 0.444 | 0.333 |
| relative | 297 | 0.232 | 0.156 | 0.253 | 0.707 |
