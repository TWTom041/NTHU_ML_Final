# sam3sp on custom (spatial subset)

SAM3-Sp v2 control (B4: LoRA text r1 + fusion r9, referring + localization loss): full sentence, top-1 query.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| spatial | 211 | 0.487 | 0.366 | 0.555 | 0.000 |
| absolute | 70 | 0.534 | 0.402 | 0.600 | 0.000 |
| ordinal | 61 | 0.463 | 0.301 | 0.508 | 0.000 |
| relative | 80 | 0.463 | 0.371 | 0.550 | 0.000 |
