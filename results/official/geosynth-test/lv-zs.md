# lv-zs on geosynth-test (spatial subset)

LV-zs: zero-shot Laya Vision (thaitea/laya-vision, `dim` rendering) argmax over SAM3 target-phrase candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 3000 | 0.398 | 0.353 | 0.451 | 0.658 |
| absolute | 1000 | 0.684 | 0.622 | 0.781 | 0.000 |
| ordinal | 1000 | 0.194 | 0.163 | 0.218 | 0.995 |
| relative | 1000 | 0.315 | 0.287 | 0.355 | 0.978 |
