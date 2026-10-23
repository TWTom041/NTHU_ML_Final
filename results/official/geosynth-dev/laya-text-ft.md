# laya-text-ft on geosynth-dev (spatial subset)

Laya-text-ft (M5 ablation): text-only Laya (run text-v2-100m) on candidate geometry (box, area, SAM3 score) over SAM3 target-phrase candidates for ordinal + relative, plain SAM3 otherwise.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 3000 | 0.537 | 0.454 | 0.615 | 0.652 |
| absolute | 1000 | 0.672 | 0.608 | 0.774 | 0.000 |
| ordinal | 1000 | 0.422 | 0.347 | 0.477 | 0.985 |
| relative | 1000 | 0.517 | 0.444 | 0.595 | 0.970 |
