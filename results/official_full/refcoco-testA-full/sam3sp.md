# sam3sp on refcoco-testA-full (whole split)

SAM3-Sp v2 control (B4: LoRA text r1 + fusion r9, referring + localization loss): full sentence, top-1 query.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| full | 5657 | 0.778 | 0.743 | 0.874 | 0.000 |
| non-spatial | 2856 | 0.775 | 0.736 | 0.867 | 0.000 |
| spatial | 2801 | 0.782 | 0.753 | 0.882 | 0.000 |
| absolute | 2133 | 0.819 | 0.804 | 0.923 | 0.000 |
| ordinal | 401 | 0.742 | 0.685 | 0.840 | 0.000 |
| relative | 267 | 0.539 | 0.392 | 0.618 | 0.000 |
