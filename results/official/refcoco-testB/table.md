# refcoco-testB — spatial subset, all methods

| method | subset | n | gIoU | cIoU | Acc@0.5 | routed | latency median (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| sam3 | spatial | 3667 | 0.603 | 0.515 | 0.666 | 0.000 | 203.9 |
| rules-rel | spatial | 3667 | 0.608 | 0.521 | 0.672 | 0.040 | 263.3 |
| sam3sp | spatial | 3667 | 0.720 | 0.664 | 0.797 | 0.000 | 210.9 |
| lvft-ordrel | spatial | 3667 | 0.612 | 0.527 | 0.677 | 0.191 | 325.9 |
| final | spatial | 3667 | 0.720 | 0.665 | 0.798 | 0.019 | 212.3 |
| sam3 | absolute | 2710 | 0.678 | 0.603 | 0.755 | 0.000 | 203.9 |
| rules-rel | absolute | 2710 | 0.678 | 0.603 | 0.755 | 0.000 | 263.3 |
| sam3sp | absolute | 2710 | 0.785 | 0.747 | 0.871 | 0.000 | 210.9 |
| lvft-ordrel | absolute | 2710 | 0.678 | 0.603 | 0.755 | 0.000 | 325.9 |
| final | absolute | 2710 | 0.785 | 0.747 | 0.871 | 0.000 | 212.3 |
| sam3 | ordinal | 559 | 0.435 | 0.318 | 0.456 | 0.000 | 203.9 |
| rules-rel | ordinal | 559 | 0.435 | 0.318 | 0.456 | 0.000 | 263.3 |
| sam3sp | ordinal | 559 | 0.570 | 0.451 | 0.624 | 0.000 | 210.9 |
| lvft-ordrel | ordinal | 559 | 0.432 | 0.310 | 0.460 | 0.710 | 325.9 |
| final | ordinal | 559 | 0.570 | 0.451 | 0.624 | 0.000 | 212.3 |
| sam3 | relative | 398 | 0.329 | 0.248 | 0.357 | 0.000 | 203.9 |
| rules-rel | relative | 398 | 0.371 | 0.278 | 0.410 | 0.369 | 263.3 |
| sam3sp | relative | 398 | 0.483 | 0.360 | 0.535 | 0.000 | 210.9 |
| lvft-ordrel | relative | 398 | 0.420 | 0.318 | 0.455 | 0.761 | 325.9 |
| final | relative | 398 | 0.487 | 0.371 | 0.543 | 0.178 | 212.3 |
