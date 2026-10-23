# lv-zs on refcoco+-testB (spatial subset)

LV-zs: zero-shot Laya Vision (thaitea/laya-vision, `dim` rendering) argmax over SAM3 target-phrase candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 755 | 0.258 | 0.221 | 0.279 | 0.723 |
| absolute | 61 | 0.559 | 0.494 | 0.623 | 0.000 |
| ordinal | 28 | 0.121 | 0.099 | 0.107 | 0.607 |
| relative | 666 | 0.236 | 0.204 | 0.255 | 0.794 |
