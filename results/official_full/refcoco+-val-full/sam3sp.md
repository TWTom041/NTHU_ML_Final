# sam3sp on refcoco+-val-full (whole split)

SAM3-Sp v2 control (B4: LoRA text r1 + fusion r9, referring + localization loss): full sentence, top-1 query.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| full | 10758 | 0.647 | 0.566 | 0.721 | 0.000 |
| non-spatial | 9698 | 0.671 | 0.593 | 0.748 | 0.000 |
| spatial | 1060 | 0.429 | 0.305 | 0.480 | 0.000 |
| absolute | 70 | 0.590 | 0.486 | 0.671 | 0.000 |
| ordinal | 43 | 0.471 | 0.346 | 0.535 | 0.000 |
| relative | 947 | 0.415 | 0.292 | 0.464 | 0.000 |
