# sam3sp on refcocog-test-full (whole split)

SAM3-Sp v2 control (B4: LoRA text r1 + fusion r9, referring + localization loss): full sentence, top-1 query.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| full | 9602 | 0.710 | 0.647 | 0.799 | 0.000 |
| non-spatial | 6622 | 0.726 | 0.665 | 0.814 | 0.000 |
| spatial | 2980 | 0.675 | 0.596 | 0.764 | 0.000 |
| absolute | 980 | 0.726 | 0.667 | 0.817 | 0.000 |
| ordinal | 171 | 0.602 | 0.514 | 0.684 | 0.000 |
| relative | 1829 | 0.654 | 0.566 | 0.744 | 0.000 |
