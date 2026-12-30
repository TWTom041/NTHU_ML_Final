# sam3sp on refcoco-testB-full (whole split)

SAM3-Sp v2 control (B4: LoRA text r1 + fusion r9, referring + localization loss): full sentence, top-1 query.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| full | 5095 | 0.710 | 0.645 | 0.786 | 0.000 |
| non-spatial | 1428 | 0.686 | 0.612 | 0.758 | 0.000 |
| spatial | 3667 | 0.720 | 0.664 | 0.797 | 0.000 |
| absolute | 2710 | 0.785 | 0.747 | 0.871 | 0.000 |
| ordinal | 559 | 0.570 | 0.451 | 0.624 | 0.000 |
| relative | 398 | 0.483 | 0.360 | 0.535 | 0.000 |
