# refcocog-val — spatial subset, all methods

| method | subset | n | gIoU | cIoU | Acc@0.5 | routed | latency median (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| sam3 | spatial | 1512 | 0.549 | 0.448 | 0.609 | 0.000 | 203.9 |
| rules-rel | spatial | 1512 | 0.566 | 0.481 | 0.630 | 0.280 | 263.3 |
| sam3sp | spatial | 1512 | 0.669 | 0.591 | 0.751 | 0.000 | 210.9 |
| lvft-ordrel | spatial | 1512 | 0.575 | 0.503 | 0.640 | 0.534 | 325.9 |
| final | spatial | 1512 | 0.663 | 0.589 | 0.744 | 0.147 | 212.3 |
| sam3 | absolute | 503 | 0.656 | 0.603 | 0.724 | 0.000 | 203.9 |
| rules-rel | absolute | 503 | 0.656 | 0.603 | 0.724 | 0.000 | 263.3 |
| sam3sp | absolute | 503 | 0.743 | 0.711 | 0.835 | 0.000 | 210.9 |
| lvft-ordrel | absolute | 503 | 0.656 | 0.603 | 0.724 | 0.000 | 325.9 |
| final | absolute | 503 | 0.743 | 0.711 | 0.835 | 0.000 | 212.3 |
| sam3 | ordinal | 89 | 0.458 | 0.369 | 0.517 | 0.000 | 203.9 |
| rules-rel | ordinal | 89 | 0.458 | 0.369 | 0.517 | 0.000 | 263.3 |
| sam3sp | ordinal | 89 | 0.562 | 0.498 | 0.618 | 0.000 | 210.9 |
| lvft-ordrel | ordinal | 89 | 0.503 | 0.386 | 0.551 | 0.809 | 325.9 |
| final | ordinal | 89 | 0.562 | 0.498 | 0.618 | 0.000 | 212.3 |
| sam3 | relative | 920 | 0.500 | 0.384 | 0.555 | 0.000 | 203.9 |
| rules-rel | relative | 920 | 0.528 | 0.430 | 0.590 | 0.460 | 263.3 |
| sam3sp | relative | 920 | 0.639 | 0.536 | 0.718 | 0.000 | 210.9 |
| lvft-ordrel | relative | 920 | 0.538 | 0.462 | 0.603 | 0.800 | 325.9 |
| final | relative | 920 | 0.628 | 0.533 | 0.707 | 0.241 | 212.3 |
