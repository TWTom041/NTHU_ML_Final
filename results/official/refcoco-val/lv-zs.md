# lv-zs on refcoco-val (spatial subset)

LV-zs: zero-shot Laya Vision (thaitea/laya-vision, `dim` rendering) argmax over SAM3 target-phrase candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 6518 | 0.573 | 0.509 | 0.635 | 0.175 |
| absolute | 4941 | 0.678 | 0.617 | 0.755 | 0.000 |
| ordinal | 911 | 0.240 | 0.177 | 0.254 | 0.726 |
| relative | 666 | 0.252 | 0.174 | 0.273 | 0.722 |
