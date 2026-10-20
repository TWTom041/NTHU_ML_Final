# refcoco+-testA — spatial subset, all methods

| method | subset | n | gIoU | cIoU | Acc@0.5 | routed | latency median (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| sam3 | spatial | 322 | 0.299 | 0.201 | 0.335 | 0.000 | 203.9 |
| rules-rel | spatial | 322 | 0.336 | 0.243 | 0.376 | 0.357 | 263.3 |
| sam3sp | spatial | 322 | 0.482 | 0.363 | 0.550 | 0.000 | 210.9 |
| lvft-ordrel | spatial | 322 | 0.346 | 0.259 | 0.398 | 0.661 | 325.9 |
| final | spatial | 322 | 0.500 | 0.378 | 0.565 | 0.373 | 212.3 |
| sam3 | absolute | 16 | 0.309 | 0.282 | 0.375 | 0.000 | 203.9 |
| rules-rel | absolute | 16 | 0.309 | 0.282 | 0.375 | 0.000 | 263.3 |
| sam3sp | absolute | 16 | 0.567 | 0.507 | 0.625 | 0.000 | 210.9 |
| lvft-ordrel | absolute | 16 | 0.309 | 0.282 | 0.375 | 0.000 | 325.9 |
| final | absolute | 16 | 0.567 | 0.507 | 0.625 | 0.000 | 212.3 |
| sam3 | ordinal | 9 | 0.387 | 0.205 | 0.444 | 0.000 | 203.9 |
| rules-rel | ordinal | 9 | 0.387 | 0.204 | 0.444 | 0.000 | 263.3 |
| sam3sp | ordinal | 9 | 0.296 | 0.267 | 0.333 | 0.000 | 210.9 |
| lvft-ordrel | ordinal | 9 | 0.393 | 0.186 | 0.444 | 0.333 | 325.9 |
| final | ordinal | 9 | 0.296 | 0.267 | 0.333 | 0.000 | 212.3 |
| sam3 | relative | 297 | 0.296 | 0.197 | 0.330 | 0.000 | 203.9 |
| rules-rel | relative | 297 | 0.336 | 0.244 | 0.374 | 0.387 | 263.3 |
| sam3sp | relative | 297 | 0.483 | 0.360 | 0.552 | 0.000 | 210.9 |
| lvft-ordrel | relative | 297 | 0.347 | 0.263 | 0.397 | 0.707 | 325.9 |
| final | relative | 297 | 0.502 | 0.377 | 0.569 | 0.404 | 212.3 |
