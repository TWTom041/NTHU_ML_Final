# refcoco-val — spatial subset, all methods

| method | subset | n | gIoU | cIoU | Acc@0.5 | routed | latency median (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| sam3 | spatial | 6518 | 0.613 | 0.532 | 0.683 | 0.000 | 203.9 |
| rules-rel | spatial | 6518 | 0.616 | 0.536 | 0.685 | 0.039 | 263.3 |
| sam3 | absolute | 4941 | 0.678 | 0.617 | 0.755 | 0.000 | 203.9 |
| rules-rel | absolute | 4941 | 0.678 | 0.617 | 0.755 | 0.000 | 263.3 |
| sam3 | ordinal | 911 | 0.476 | 0.328 | 0.525 | 0.000 | 203.9 |
| rules-rel | ordinal | 911 | 0.476 | 0.328 | 0.525 | 0.000 | 263.3 |
| sam3 | relative | 666 | 0.319 | 0.211 | 0.363 | 0.000 | 203.9 |
| rules-rel | relative | 666 | 0.351 | 0.236 | 0.390 | 0.384 | 263.3 |
