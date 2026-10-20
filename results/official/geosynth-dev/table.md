# geosynth-dev — spatial subset, all methods

| method | subset | n | gIoU | cIoU | Acc@0.5 | routed | latency median (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| sam3 | spatial | 3000 | 0.548 | 0.450 | 0.628 | 0.000 | 203.9 |
| rules-rel | spatial | 3000 | 0.613 | 0.542 | 0.703 | 0.292 | 263.3 |
| sam3sp | spatial | 3000 | 0.621 | 0.530 | 0.708 | 0.000 | 210.9 |
| lvft-ordrel | spatial | 3000 | 0.589 | 0.517 | 0.673 | 0.652 | 325.9 |
| sam3 | absolute | 1000 | 0.672 | 0.608 | 0.774 | 0.000 | 203.9 |
| rules-rel | absolute | 1000 | 0.672 | 0.608 | 0.774 | 0.000 | 263.3 |
| sam3sp | absolute | 1000 | 0.686 | 0.572 | 0.777 | 0.000 | 210.9 |
| lvft-ordrel | absolute | 1000 | 0.672 | 0.608 | 0.774 | 0.000 | 325.9 |
| sam3 | ordinal | 1000 | 0.531 | 0.434 | 0.608 | 0.000 | 203.9 |
| rules-rel | ordinal | 1000 | 0.531 | 0.434 | 0.608 | 0.000 | 263.3 |
| sam3sp | ordinal | 1000 | 0.577 | 0.496 | 0.658 | 0.000 | 210.9 |
| lvft-ordrel | ordinal | 1000 | 0.525 | 0.453 | 0.596 | 0.985 | 325.9 |
| sam3 | relative | 1000 | 0.439 | 0.349 | 0.502 | 0.000 | 203.9 |
| rules-rel | relative | 1000 | 0.636 | 0.582 | 0.728 | 0.876 | 263.3 |
| sam3sp | relative | 1000 | 0.599 | 0.518 | 0.689 | 0.000 | 210.9 |
| lvft-ordrel | relative | 1000 | 0.570 | 0.498 | 0.648 | 0.970 | 325.9 |
