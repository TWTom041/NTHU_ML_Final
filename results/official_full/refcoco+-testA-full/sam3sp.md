# sam3sp on refcoco+-testA-full (whole split)

SAM3-Sp v2 control (B4: LoRA text r1 + fusion r9, referring + localization loss): full sentence, top-1 query.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| full | 5726 | 0.730 | 0.666 | 0.820 | 0.000 |
| non-spatial | 5404 | 0.744 | 0.683 | 0.836 | 0.000 |
| spatial | 322 | 0.482 | 0.363 | 0.550 | 0.000 |
| absolute | 16 | 0.567 | 0.507 | 0.625 | 0.000 |
| ordinal | 9 | 0.296 | 0.267 | 0.333 | 0.000 |
| relative | 297 | 0.483 | 0.360 | 0.552 | 0.000 |
