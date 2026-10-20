# refcoco-testA — spatial subset, all methods

| method | subset | n | gIoU | cIoU | Acc@0.5 | routed | latency median (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| sam3 | spatial | 2801 | 0.624 | 0.569 | 0.699 | 0.000 | 203.9 |
| rules-rel | spatial | 2801 | 0.623 | 0.571 | 0.699 | 0.035 | 263.3 |
| sam3sp | spatial | 2801 | 0.782 | 0.753 | 0.882 | 0.000 | 210.9 |
| lvft-ordrel | spatial | 2801 | 0.629 | 0.576 | 0.706 | 0.163 | 325.9 |
| final | spatial | 2801 | 0.782 | 0.754 | 0.883 | 0.013 | 212.3 |
| sam3 | absolute | 2133 | 0.670 | 0.632 | 0.753 | 0.000 | 203.9 |
| rules-rel | absolute | 2133 | 0.670 | 0.632 | 0.753 | 0.000 | 263.3 |
| sam3sp | absolute | 2133 | 0.819 | 0.804 | 0.923 | 0.000 | 210.9 |
| lvft-ordrel | absolute | 2133 | 0.670 | 0.632 | 0.753 | 0.000 | 325.9 |
| final | absolute | 2133 | 0.819 | 0.804 | 0.923 | 0.000 | 212.3 |
| sam3 | ordinal | 401 | 0.553 | 0.430 | 0.618 | 0.000 | 203.9 |
| rules-rel | ordinal | 401 | 0.553 | 0.430 | 0.618 | 0.000 | 263.3 |
| sam3sp | ordinal | 401 | 0.742 | 0.685 | 0.840 | 0.000 | 210.9 |
| lvft-ordrel | ordinal | 401 | 0.569 | 0.462 | 0.638 | 0.726 | 325.9 |
| final | ordinal | 401 | 0.742 | 0.685 | 0.840 | 0.000 | 212.3 |
| sam3 | relative | 267 | 0.358 | 0.247 | 0.393 | 0.000 | 203.9 |
| rules-rel | relative | 267 | 0.349 | 0.251 | 0.390 | 0.367 | 263.3 |
| sam3sp | relative | 267 | 0.539 | 0.392 | 0.618 | 0.000 | 210.9 |
| lvft-ordrel | relative | 267 | 0.386 | 0.265 | 0.431 | 0.622 | 325.9 |
| final | relative | 267 | 0.547 | 0.398 | 0.625 | 0.139 | 212.3 |
