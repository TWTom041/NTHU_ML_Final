# refcoco-testB — spatial subset, all methods

| method | subset | n | gIoU | cIoU | Acc@0.5 | routed | latency median (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| sam3 | spatial | 3667 | 0.603 | 0.515 | 0.666 | 0.000 | 203.9 |
| rules-rel | spatial | 3667 | 0.608 | 0.521 | 0.672 | 0.040 | 263.3 |
| sam3 | absolute | 2710 | 0.678 | 0.603 | 0.755 | 0.000 | 203.9 |
| rules-rel | absolute | 2710 | 0.678 | 0.603 | 0.755 | 0.000 | 263.3 |
| sam3 | ordinal | 559 | 0.435 | 0.318 | 0.456 | 0.000 | 203.9 |
| rules-rel | ordinal | 559 | 0.435 | 0.318 | 0.456 | 0.000 | 263.3 |
| sam3 | relative | 398 | 0.329 | 0.248 | 0.357 | 0.000 | 203.9 |
| rules-rel | relative | 398 | 0.371 | 0.278 | 0.410 | 0.369 | 263.3 |
