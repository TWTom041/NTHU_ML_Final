# refcoco+-val — spatial subset, all methods

| method | subset | n | gIoU | cIoU | Acc@0.5 | routed | latency median (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| sam3 | spatial | 1060 | 0.278 | 0.192 | 0.302 | 0.000 | 203.9 |
| rules-rel | spatial | 1060 | 0.334 | 0.234 | 0.367 | 0.322 | 263.3 |
| sam3 | absolute | 70 | 0.501 | 0.401 | 0.557 | 0.000 | 203.9 |
| rules-rel | absolute | 70 | 0.501 | 0.401 | 0.557 | 0.000 | 263.3 |
| sam3 | ordinal | 43 | 0.308 | 0.167 | 0.302 | 0.000 | 203.9 |
| rules-rel | ordinal | 43 | 0.308 | 0.167 | 0.302 | 0.000 | 263.3 |
| sam3 | relative | 947 | 0.260 | 0.181 | 0.283 | 0.000 | 203.9 |
| rules-rel | relative | 947 | 0.323 | 0.227 | 0.356 | 0.360 | 263.3 |
