# B1(c) activation patching — plain SAM3, dev split

Routes: E = text→fusion encoder, D = text→decoder cross-attention/presence, S = text→scoring head. Brackets: 95% bootstrap over images.

## Margin between the two named instances

An instance's score is the highest logit of any query on it; the second row of each pair uses only its best-box query (the earlier rule).

| | horizontal | vertical |
|---|---:|---:|
| cases (both instances matched in all 8 conditions) | 198 | 195 |
| cases (both instances matched in all 8 conditions) — best-box query only | 198 | 196 |
| cases with effect (abs margin change > 0.5) | 191 | 180 |
| cases with effect (abs margin change > 0.5) — best-box query only | 184 | 176 |
| effect in the right direction | 0.985 | 0.954 |
| effect in the right direction — best-box query only | 0.712 | 0.643 |
| same, cases with effect only | 0.990 | 0.961 |
| same, cases with effect only — best-box query only | 0.723 | 0.659 |
| sufficiency E, median | 0.993 [0.992, 0.994] | 1.003 [0.999, 1.006] |
| sufficiency E, median — best-box query only | 0.996 [0.993, 0.999] | 1.002 [0.993, 1.006] |
| sufficiency D, median | -0.003 [-0.004, -0.002] | -0.000 [-0.002, 0.002] |
| sufficiency D, median — best-box query only | -0.001 [-0.003, 0.002] | 0.004 [0.002, 0.009] |
| sufficiency S, median | -0.001 [-0.001, -0.000] | 0.018 [0.015, 0.020] |
| sufficiency S, median — best-box query only | 0.000 [-0.001, 0.002] | 0.025 [0.017, 0.030] |
| necessity E, median | 1.004 [1.003, 1.005] | 0.983 [0.979, 0.985] |
| necessity E, median — best-box query only | 1.001 [0.995, 1.003] | 0.973 [0.958, 0.983] |
| necessity D, median | 0.004 [0.004, 0.006] | 0.003 [0.002, 0.003] |
| necessity D, median — best-box query only | 0.004 [0.001, 0.006] | 0.002 [-0.001, 0.004] |
| necessity S, median | 0.002 [0.001, 0.003] | -0.005 [-0.009, -0.002] |
| necessity S, median — best-box query only | 0.000 [-0.002, 0.002] | -0.004 [-0.008, 0.001] |

Interquartile range over cases:

| | horizontal | vertical |
|---|---:|---:|
| sufficiency E | 0.988 to 0.998 | 0.987 to 1.015 |
| sufficiency E — best-box query only | 0.969 to 1.018 | 0.957 to 1.032 |
| sufficiency D | -0.006 to 0.000 | -0.007 to 0.008 |
| sufficiency D — best-box query only | -0.008 to 0.014 | -0.009 to 0.038 |
| sufficiency S | -0.004 to 0.001 | 0.007 to 0.032 |
| sufficiency S — best-box query only | -0.005 to 0.010 | 0.001 to 0.051 |
| necessity E | 1.001 to 1.008 | 0.969 to 0.995 |
| necessity E — best-box query only | 0.967 to 1.011 | 0.907 to 1.007 |
| necessity D | 0.001 to 0.008 | -0.002 to 0.007 |
| necessity D — best-box query only | -0.011 to 0.017 | -0.013 to 0.024 |
| necessity S | -0.000 to 0.004 | -0.017 to 0.007 |
| necessity S — best-box query only | -0.011 to 0.007 | -0.024 to 0.015 |

## Choice: the instance under the model's overall top query

No rule for matching the pair. Flip rates are over the cases where the two unpatched runs choose different instances, patching in both directions.

| | horizontal | vertical |
|---|---:|---:|
| cases | 200 | 200 |
| top query on no instance of X, either prompt | 45 | 34 |
| same instance under both prompts | 6 | 70 |
| different instances | 149 | 96 |
| different instances, both as named | 127 | 50 |
| patching E flips the choice to the other run's instance | 1.000 [1.000, 1.000] | 0.995 [0.984, 1.000] |
| patching D flips the choice to the other run's instance | 0.000 [0.000, 0.000] | 0.005 [0.000, 0.016] |
| patching S flips the choice to the other run's instance | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| patching E changes the choice at all | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| patching D changes the choice at all | 0.000 [0.000, 0.000] | 0.010 [0.000, 0.027] |
| patching S changes the choice at all | 0.000 [0.000, 0.000] | 0.005 [0.000, 0.016] |
