# lv-zs on refcoco+-val (spatial subset)

LV-zs: zero-shot Laya Vision (thaitea/laya-vision, `dim` rendering) argmax over SAM3 target-phrase candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 1060 | 0.256 | 0.184 | 0.277 | 0.679 |
| absolute | 70 | 0.501 | 0.401 | 0.557 | 0.000 |
| ordinal | 43 | 0.191 | 0.117 | 0.163 | 0.674 |
| relative | 947 | 0.241 | 0.173 | 0.262 | 0.730 |
