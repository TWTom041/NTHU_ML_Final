# laya-text-ft on refl4-test (spatial subset)

Laya-text-ft (M5 ablation): text-only Laya (run text-v2-100m) on candidate geometry (box, area, SAM3 score) over SAM3 target-phrase candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | box gIoU | box cIoU | box Acc@0.5 | n mask | mask gIoU | mask cIoU | mask Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| spatial | 24364 | 0.600 | 0.415 | 0.622 | 16073 | 0.563 | 0.452 | 0.629 | 0.423 |
| absolute | 8401 | 0.662 | 0.501 | 0.693 | 5618 | 0.642 | 0.553 | 0.716 | 0.000 |
| ordinal | 1399 | 0.434 | 0.279 | 0.433 | 1054 | 0.407 | 0.263 | 0.451 | 0.479 |
| relative | 14564 | 0.579 | 0.375 | 0.600 | 9401 | 0.533 | 0.406 | 0.597 | 0.662 |
