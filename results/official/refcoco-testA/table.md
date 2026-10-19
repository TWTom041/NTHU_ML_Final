# refcoco-testA — spatial subset, all methods

| method | subset | n | gIoU | cIoU | Acc@0.5 | routed | latency median (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| sam3 | spatial | 2801 | 0.624 | 0.569 | 0.699 | 0.000 | 203.9 |
| rules-rel | spatial | 2801 | 0.623 | 0.571 | 0.699 | 0.035 | 263.3 |
| sam3 | absolute | 2133 | 0.670 | 0.632 | 0.753 | 0.000 | 203.9 |
| rules-rel | absolute | 2133 | 0.670 | 0.632 | 0.753 | 0.000 | 263.3 |
| sam3 | ordinal | 401 | 0.553 | 0.430 | 0.618 | 0.000 | 203.9 |
| rules-rel | ordinal | 401 | 0.553 | 0.430 | 0.618 | 0.000 | 263.3 |
| sam3 | relative | 267 | 0.358 | 0.247 | 0.393 | 0.000 | 203.9 |
| rules-rel | relative | 267 | 0.349 | 0.251 | 0.390 | 0.367 | 263.3 |
