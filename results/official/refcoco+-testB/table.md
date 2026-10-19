# refcoco+-testB — spatial subset, all methods

| method | subset | n | gIoU | cIoU | Acc@0.5 | routed | latency median (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| sam3 | spatial | 755 | 0.292 | 0.241 | 0.311 | 0.000 | 203.9 |
| rules-rel | spatial | 755 | 0.360 | 0.294 | 0.393 | 0.325 | 263.3 |
| sam3 | absolute | 61 | 0.559 | 0.494 | 0.623 | 0.000 | 203.9 |
| rules-rel | absolute | 61 | 0.559 | 0.494 | 0.623 | 0.000 | 263.3 |
| sam3 | ordinal | 28 | 0.236 | 0.160 | 0.214 | 0.000 | 203.9 |
| rules-rel | ordinal | 28 | 0.236 | 0.160 | 0.214 | 0.000 | 263.3 |
| sam3 | relative | 666 | 0.270 | 0.226 | 0.287 | 0.000 | 203.9 |
| rules-rel | relative | 666 | 0.347 | 0.285 | 0.380 | 0.368 | 263.3 |
