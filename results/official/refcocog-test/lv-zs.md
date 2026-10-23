# lv-zs on refcocog-test (spatial subset)

LV-zs: zero-shot Laya Vision (thaitea/laya-vision, `dim` rendering) argmax over SAM3 target-phrase candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 2980 | 0.463 | 0.374 | 0.517 | 0.531 |
| absolute | 980 | 0.645 | 0.595 | 0.721 | 0.000 |
| ordinal | 171 | 0.267 | 0.157 | 0.287 | 0.760 |
| relative | 1829 | 0.383 | 0.291 | 0.429 | 0.793 |
