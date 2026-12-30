# sam3sp on refcocog-val-full (whole split)

SAM3-Sp v2 control (B4: LoRA text r1 + fusion r9, referring + localization loss): full sentence, top-1 query.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| full | 4896 | 0.702 | 0.639 | 0.789 | 0.000 |
| non-spatial | 3384 | 0.717 | 0.657 | 0.806 | 0.000 |
| spatial | 1512 | 0.669 | 0.591 | 0.751 | 0.000 |
| absolute | 503 | 0.743 | 0.711 | 0.835 | 0.000 |
| ordinal | 89 | 0.562 | 0.498 | 0.618 | 0.000 |
| relative | 920 | 0.639 | 0.536 | 0.718 | 0.000 |
