# sam3 on refcoco-val-full (whole split)

plain SAM3: full sentence as prompt, top-1 query.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| full | 10834 | 0.610 | 0.549 | 0.673 | 0.000 |
| non-spatial | 4316 | 0.605 | 0.571 | 0.659 | 0.000 |
| spatial | 6518 | 0.613 | 0.531 | 0.683 | 0.000 |
| absolute | 4941 | 0.677 | 0.617 | 0.755 | 0.000 |
| ordinal | 911 | 0.476 | 0.327 | 0.526 | 0.000 |
| relative | 666 | 0.320 | 0.211 | 0.365 | 0.000 |
