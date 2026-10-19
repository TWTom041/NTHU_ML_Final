# refcocog-val — spatial subset, all methods

| method | subset | n | gIoU | cIoU | Acc@0.5 | routed | latency median (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| sam3 | spatial | 1512 | 0.549 | 0.448 | 0.609 | 0.000 | 203.9 |
| rules-rel | spatial | 1512 | 0.566 | 0.481 | 0.630 | 0.280 | 263.3 |
| sam3 | absolute | 503 | 0.656 | 0.603 | 0.724 | 0.000 | 203.9 |
| rules-rel | absolute | 503 | 0.656 | 0.603 | 0.724 | 0.000 | 263.3 |
| sam3 | ordinal | 89 | 0.458 | 0.369 | 0.517 | 0.000 | 203.9 |
| rules-rel | ordinal | 89 | 0.458 | 0.369 | 0.517 | 0.000 | 263.3 |
| sam3 | relative | 920 | 0.500 | 0.384 | 0.555 | 0.000 | 203.9 |
| rules-rel | relative | 920 | 0.528 | 0.430 | 0.590 | 0.460 | 263.3 |
