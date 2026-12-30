# sam3sp on refcoco-val-full (whole split)

SAM3-Sp v2 control (B4: LoRA text r1 + fusion r9, referring + localization loss): full sentence, top-1 query.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| full | 10834 | 0.752 | 0.702 | 0.839 | 0.000 |
| non-spatial | 4316 | 0.753 | 0.696 | 0.838 | 0.000 |
| spatial | 6518 | 0.751 | 0.709 | 0.839 | 0.000 |
| absolute | 4941 | 0.802 | 0.774 | 0.892 | 0.000 |
| ordinal | 911 | 0.653 | 0.559 | 0.738 | 0.000 |
| relative | 666 | 0.508 | 0.383 | 0.581 | 0.000 |
