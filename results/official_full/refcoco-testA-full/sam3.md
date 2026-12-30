# sam3 on refcoco-testA-full (whole split)

plain SAM3: full sentence as prompt, top-1 query.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| full | 5657 | 0.625 | 0.590 | 0.695 | 0.000 |
| non-spatial | 2856 | 0.626 | 0.608 | 0.690 | 0.000 |
| spatial | 2801 | 0.624 | 0.569 | 0.699 | 0.000 |
| absolute | 2133 | 0.671 | 0.633 | 0.753 | 0.000 |
| ordinal | 401 | 0.553 | 0.430 | 0.618 | 0.000 |
| relative | 267 | 0.354 | 0.241 | 0.386 | 0.000 |
