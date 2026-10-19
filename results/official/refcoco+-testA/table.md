# refcoco+-testA — spatial subset, all methods

| method | subset | n | gIoU | cIoU | Acc@0.5 | routed | latency median (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| sam3 | spatial | 322 | 0.299 | 0.201 | 0.335 | 0.000 | 203.9 |
| rules-rel | spatial | 322 | 0.336 | 0.243 | 0.376 | 0.357 | 263.3 |
| sam3 | absolute | 16 | 0.309 | 0.282 | 0.375 | 0.000 | 203.9 |
| rules-rel | absolute | 16 | 0.309 | 0.282 | 0.375 | 0.000 | 263.3 |
| sam3 | ordinal | 9 | 0.387 | 0.205 | 0.444 | 0.000 | 203.9 |
| rules-rel | ordinal | 9 | 0.387 | 0.204 | 0.444 | 0.000 | 263.3 |
| sam3 | relative | 297 | 0.296 | 0.197 | 0.330 | 0.000 | 203.9 |
| rules-rel | relative | 297 | 0.336 | 0.244 | 0.374 | 0.387 | 263.3 |
