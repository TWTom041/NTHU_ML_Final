# sam3 on refcoco-testB-full (whole split)

plain SAM3: full sentence as prompt, top-1 query.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| full | 5095 | 0.598 | 0.521 | 0.661 | 0.000 |
| non-spatial | 1428 | 0.589 | 0.535 | 0.651 | 0.000 |
| spatial | 3667 | 0.602 | 0.514 | 0.665 | 0.000 |
| absolute | 2710 | 0.677 | 0.602 | 0.754 | 0.000 |
| ordinal | 559 | 0.434 | 0.317 | 0.454 | 0.000 |
| relative | 398 | 0.329 | 0.248 | 0.357 | 0.000 |
