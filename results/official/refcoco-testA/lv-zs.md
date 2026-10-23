# lv-zs on refcoco-testA (spatial subset)

LV-zs: zero-shot Laya Vision (thaitea/laya-vision, `dim` rendering) argmax over SAM3 target-phrase candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 2801 | 0.579 | 0.531 | 0.649 | 0.163 |
| absolute | 2133 | 0.670 | 0.632 | 0.753 | 0.000 |
| ordinal | 401 | 0.305 | 0.233 | 0.337 | 0.726 |
| relative | 267 | 0.263 | 0.154 | 0.288 | 0.622 |
