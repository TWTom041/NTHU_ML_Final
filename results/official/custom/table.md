# custom — spatial subset, all methods

| method | subset | n | gIoU | cIoU | Acc@0.5 | routed | latency median (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| sam3 | spatial | 211 | 0.467 | 0.302 | 0.512 | 0.000 | 203.9 |
| rules-rel | spatial | 211 | 0.483 | 0.303 | 0.526 | 0.180 | 263.3 |
| sam3sp | spatial | 211 | 0.487 | 0.366 | 0.555 | 0.000 | 210.9 |
| lvft-ordrel | spatial | 211 | 0.422 | 0.281 | 0.464 | 0.441 | 325.9 |
| final | spatial | 211 | 0.485 | 0.351 | 0.550 | 0.057 | 212.3 |
| sam3 | absolute | 70 | 0.536 | 0.332 | 0.571 | 0.000 | 203.9 |
| rules-rel | absolute | 70 | 0.536 | 0.332 | 0.571 | 0.000 | 263.3 |
| sam3sp | absolute | 70 | 0.534 | 0.402 | 0.600 | 0.000 | 210.9 |
| lvft-ordrel | absolute | 70 | 0.536 | 0.332 | 0.571 | 0.000 | 325.9 |
| final | absolute | 70 | 0.534 | 0.402 | 0.600 | 0.000 | 212.3 |
| sam3 | ordinal | 61 | 0.517 | 0.286 | 0.557 | 0.000 | 203.9 |
| rules-rel | ordinal | 61 | 0.517 | 0.286 | 0.557 | 0.000 | 263.3 |
| sam3sp | ordinal | 61 | 0.463 | 0.301 | 0.508 | 0.000 | 210.9 |
| lvft-ordrel | ordinal | 61 | 0.362 | 0.172 | 0.393 | 0.574 | 325.9 |
| final | ordinal | 61 | 0.463 | 0.301 | 0.508 | 0.000 | 212.3 |
| sam3 | relative | 80 | 0.368 | 0.282 | 0.425 | 0.000 | 203.9 |
| rules-rel | relative | 80 | 0.410 | 0.284 | 0.463 | 0.475 | 263.3 |
| sam3sp | relative | 80 | 0.463 | 0.371 | 0.550 | 0.000 | 210.9 |
| lvft-ordrel | relative | 80 | 0.368 | 0.304 | 0.425 | 0.725 | 325.9 |
| final | relative | 80 | 0.458 | 0.336 | 0.537 | 0.150 | 212.3 |
