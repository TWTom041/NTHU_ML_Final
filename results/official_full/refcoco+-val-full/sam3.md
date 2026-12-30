# sam3 on refcoco+-val-full (whole split)

plain SAM3: full sentence as prompt, top-1 query.

| subset | n | gIoU | cIoU | Acc@0.5 | routed |
|---|---:|---:|---:|---:|---:|
| full | 10758 | 0.486 | 0.431 | 0.525 | 0.000 |
| non-spatial | 9698 | 0.509 | 0.458 | 0.549 | 0.000 |
| spatial | 1060 | 0.280 | 0.192 | 0.304 | 0.000 |
| absolute | 70 | 0.501 | 0.401 | 0.557 | 0.000 |
| ordinal | 43 | 0.308 | 0.167 | 0.302 | 0.000 |
| relative | 947 | 0.262 | 0.181 | 0.285 | 0.000 |
