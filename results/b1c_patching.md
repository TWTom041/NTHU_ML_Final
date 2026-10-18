# B1(c) activation patching — plain SAM3, dev split

Routes: E = text→fusion encoder, D = text→decoder cross-attention/presence, S = text→scoring head.

| | horizontal | vertical |
|---|---:|---:|
| cases (extremes matched in all 8 conditions) | 198 | 196 |
| cases with effect (abs margin change > 0.5) | 184 | 176 |
| effect in the right direction | 0.712 | 0.643 |
| sufficiency E, median | 0.996 | 1.002 |
| sufficiency D, median | -0.001 | 0.004 |
| sufficiency S, median | 0.000 | 0.025 |
| necessity E, median | 1.001 | 0.973 |
| necessity D, median | 0.004 | 0.002 |
| necessity S, median | 0.000 | -0.004 |
