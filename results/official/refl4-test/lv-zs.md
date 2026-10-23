# lv-zs on refl4-test (spatial subset)

LV-zs: zero-shot Laya Vision (thaitea/laya-vision, `dim` rendering) argmax over SAM3 target-phrase candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | box gIoU | box cIoU | box Acc@0.5 | n mask | mask gIoU | mask cIoU | mask Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| spatial | 24364 | 0.548 | 0.396 | 0.564 | 16073 | 0.506 | 0.416 | 0.564 | 0.423 |
| absolute | 8401 | 0.662 | 0.501 | 0.693 | 5618 | 0.642 | 0.553 | 0.716 | 0.000 |
| ordinal | 1399 | 0.406 | 0.253 | 0.405 | 1054 | 0.389 | 0.255 | 0.425 | 0.479 |
| relative | 14564 | 0.495 | 0.340 | 0.506 | 9401 | 0.438 | 0.344 | 0.488 | 0.662 |
