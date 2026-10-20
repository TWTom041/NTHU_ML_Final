# geosynth-test — spatial subset, all methods

| method | subset | n | gIoU | cIoU | Acc@0.5 | routed | latency median (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| sam3 | spatial | 3000 | 0.554 | 0.468 | 0.633 | 0.000 | 203.9 |
| rules-rel | spatial | 3000 | 0.615 | 0.550 | 0.702 | 0.296 | 263.3 |
| sam3sp | spatial | 3000 | 0.628 | 0.524 | 0.713 | 0.000 | 210.9 |
| lvft-ordrel | spatial | 3000 | 0.608 | 0.556 | 0.695 | 0.658 | 325.9 |
| sam3 | absolute | 1000 | 0.684 | 0.622 | 0.781 | 0.000 | 203.9 |
| rules-rel | absolute | 1000 | 0.684 | 0.622 | 0.781 | 0.000 | 263.3 |
| sam3sp | absolute | 1000 | 0.689 | 0.578 | 0.781 | 0.000 | 210.9 |
| lvft-ordrel | absolute | 1000 | 0.684 | 0.622 | 0.781 | 0.000 | 325.9 |
| sam3 | ordinal | 1000 | 0.535 | 0.405 | 0.612 | 0.000 | 203.9 |
| rules-rel | ordinal | 1000 | 0.535 | 0.405 | 0.612 | 0.000 | 263.3 |
| sam3sp | ordinal | 1000 | 0.614 | 0.506 | 0.701 | 0.000 | 210.9 |
| lvft-ordrel | ordinal | 1000 | 0.560 | 0.494 | 0.641 | 0.995 | 325.9 |
| sam3 | relative | 1000 | 0.443 | 0.401 | 0.506 | 0.000 | 203.9 |
| rules-rel | relative | 1000 | 0.626 | 0.605 | 0.714 | 0.888 | 263.3 |
| sam3sp | relative | 1000 | 0.582 | 0.490 | 0.658 | 0.000 | 210.9 |
| lvft-ordrel | relative | 1000 | 0.581 | 0.551 | 0.663 | 0.978 | 325.9 |
