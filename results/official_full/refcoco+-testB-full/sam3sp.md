# sam3sp on refcoco+-testB-full (whole split)

SAM3-Sp v2 control (B4: LoRA text r1 + fusion r9, referring + localization loss): full sentence, top-1 query.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| full | 4889 | 0.561 | 0.469 | 0.617 | 0.000 |
| non-spatial | 4134 | 0.588 | 0.492 | 0.648 | 0.000 |
| spatial | 755 | 0.411 | 0.327 | 0.450 | 0.000 |
| absolute | 61 | 0.699 | 0.620 | 0.787 | 0.000 |
| ordinal | 28 | 0.365 | 0.288 | 0.393 | 0.000 |
| relative | 666 | 0.386 | 0.307 | 0.422 | 0.000 |
