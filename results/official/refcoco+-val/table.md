# refcoco+-val — spatial subset, all methods

| method | subset | n | gIoU | cIoU | Acc@0.5 | routed | latency median (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| sam3 | spatial | 1060 | 0.278 | 0.192 | 0.302 | 0.000 | 203.9 |
| rules-rel | spatial | 1060 | 0.334 | 0.234 | 0.367 | 0.322 | 263.3 |
| sam3sp | spatial | 1060 | 0.429 | 0.306 | 0.481 | 0.000 | 210.9 |
| lvft-ordrel | spatial | 1060 | 0.382 | 0.273 | 0.425 | 0.679 | 325.9 |
| final | spatial | 1060 | 0.464 | 0.330 | 0.517 | 0.362 | 212.3 |
| sam3 | absolute | 70 | 0.501 | 0.401 | 0.557 | 0.000 | 203.9 |
| rules-rel | absolute | 70 | 0.501 | 0.401 | 0.557 | 0.000 | 263.3 |
| sam3sp | absolute | 70 | 0.590 | 0.486 | 0.671 | 0.000 | 210.9 |
| lvft-ordrel | absolute | 70 | 0.501 | 0.401 | 0.557 | 0.000 | 325.9 |
| final | absolute | 70 | 0.590 | 0.486 | 0.671 | 0.000 | 212.3 |
| sam3 | ordinal | 43 | 0.308 | 0.167 | 0.302 | 0.000 | 203.9 |
| rules-rel | ordinal | 43 | 0.308 | 0.167 | 0.302 | 0.000 | 263.3 |
| sam3sp | ordinal | 43 | 0.471 | 0.346 | 0.535 | 0.000 | 210.9 |
| lvft-ordrel | ordinal | 43 | 0.490 | 0.314 | 0.488 | 0.674 | 325.9 |
| final | ordinal | 43 | 0.471 | 0.346 | 0.535 | 0.000 | 212.3 |
| sam3 | relative | 947 | 0.260 | 0.181 | 0.283 | 0.000 | 203.9 |
| rules-rel | relative | 947 | 0.323 | 0.227 | 0.356 | 0.360 | 263.3 |
| sam3sp | relative | 947 | 0.416 | 0.293 | 0.465 | 0.000 | 210.9 |
| lvft-ordrel | relative | 947 | 0.369 | 0.263 | 0.413 | 0.730 | 325.9 |
| final | relative | 947 | 0.455 | 0.319 | 0.505 | 0.405 | 212.3 |
