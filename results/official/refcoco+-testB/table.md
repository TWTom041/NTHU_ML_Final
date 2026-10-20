# refcoco+-testB — spatial subset, all methods

| method | subset | n | gIoU | cIoU | Acc@0.5 | routed | latency median (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| sam3 | spatial | 755 | 0.292 | 0.241 | 0.311 | 0.000 | 203.9 |
| rules-rel | spatial | 755 | 0.360 | 0.294 | 0.393 | 0.325 | 263.3 |
| sam3sp | spatial | 755 | 0.411 | 0.327 | 0.450 | 0.000 | 210.9 |
| lvft-ordrel | spatial | 755 | 0.370 | 0.309 | 0.408 | 0.723 | 325.9 |
| final | spatial | 755 | 0.453 | 0.353 | 0.490 | 0.327 | 212.3 |
| sam3 | absolute | 61 | 0.559 | 0.494 | 0.623 | 0.000 | 203.9 |
| rules-rel | absolute | 61 | 0.559 | 0.494 | 0.623 | 0.000 | 263.3 |
| sam3sp | absolute | 61 | 0.699 | 0.620 | 0.787 | 0.000 | 210.9 |
| lvft-ordrel | absolute | 61 | 0.559 | 0.494 | 0.623 | 0.000 | 325.9 |
| final | absolute | 61 | 0.699 | 0.620 | 0.787 | 0.000 | 212.3 |
| sam3 | ordinal | 28 | 0.236 | 0.160 | 0.214 | 0.000 | 203.9 |
| rules-rel | ordinal | 28 | 0.236 | 0.160 | 0.214 | 0.000 | 263.3 |
| sam3sp | ordinal | 28 | 0.365 | 0.288 | 0.393 | 0.000 | 210.9 |
| lvft-ordrel | ordinal | 28 | 0.287 | 0.186 | 0.286 | 0.607 | 325.9 |
| final | ordinal | 28 | 0.365 | 0.288 | 0.393 | 0.000 | 212.3 |
| sam3 | relative | 666 | 0.270 | 0.226 | 0.287 | 0.000 | 203.9 |
| rules-rel | relative | 666 | 0.347 | 0.285 | 0.380 | 0.368 | 263.3 |
| sam3sp | relative | 666 | 0.386 | 0.307 | 0.422 | 0.000 | 210.9 |
| lvft-ordrel | relative | 666 | 0.357 | 0.300 | 0.393 | 0.794 | 325.9 |
| final | relative | 666 | 0.434 | 0.336 | 0.467 | 0.371 | 212.3 |
