# refcocog-test — spatial subset, all methods

| method | subset | n | gIoU | cIoU | Acc@0.5 | routed | latency median (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| sam3 | spatial | 2980 | 0.541 | 0.442 | 0.607 | 0.000 | 203.9 |
| rules-rel | spatial | 2980 | 0.549 | 0.456 | 0.619 | 0.273 | 263.3 |
| sam3sp | spatial | 2980 | 0.674 | 0.595 | 0.764 | 0.000 | 210.9 |
| lvft-ordrel | spatial | 2980 | 0.575 | 0.482 | 0.647 | 0.531 | 325.9 |
| final | spatial | 2980 | 0.673 | 0.592 | 0.762 | 0.159 | 212.3 |
| sam3 | absolute | 980 | 0.646 | 0.595 | 0.722 | 0.000 | 203.9 |
| rules-rel | absolute | 980 | 0.645 | 0.595 | 0.721 | 0.000 | 263.3 |
| sam3sp | absolute | 980 | 0.726 | 0.667 | 0.817 | 0.000 | 210.9 |
| lvft-ordrel | absolute | 980 | 0.645 | 0.595 | 0.721 | 0.000 | 325.9 |
| final | absolute | 980 | 0.726 | 0.667 | 0.817 | 0.000 | 212.3 |
| sam3 | ordinal | 171 | 0.442 | 0.309 | 0.485 | 0.000 | 203.9 |
| rules-rel | ordinal | 171 | 0.442 | 0.308 | 0.485 | 0.000 | 263.3 |
| sam3sp | ordinal | 171 | 0.602 | 0.514 | 0.684 | 0.000 | 210.9 |
| lvft-ordrel | ordinal | 171 | 0.470 | 0.316 | 0.509 | 0.760 | 325.9 |
| final | ordinal | 171 | 0.602 | 0.514 | 0.684 | 0.000 | 212.3 |
| sam3 | relative | 1829 | 0.495 | 0.384 | 0.557 | 0.000 | 203.9 |
| rules-rel | relative | 1829 | 0.508 | 0.404 | 0.577 | 0.445 | 263.3 |
| sam3sp | relative | 1829 | 0.653 | 0.565 | 0.743 | 0.000 | 210.9 |
| lvft-ordrel | relative | 1829 | 0.547 | 0.442 | 0.620 | 0.793 | 325.9 |
| final | relative | 1829 | 0.652 | 0.560 | 0.740 | 0.259 | 212.3 |
