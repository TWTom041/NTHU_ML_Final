# B1(c) activation patching, ordinal and relative prompts — plain SAM3, dev split

Prompt pairs: extreme = `the leftmost X` / `the rightmost X`; second = `the second X from the left` / `... right` (>= 4 instances of X, margin
between the second-from-left and second-from-right instances); second, plain left/right = the same cases and instances with `the X on the left` /
`... right`; relative = `the X next to the A` / `the X next to the B`.

Routes: E = text→fusion encoder, D = text→decoder cross-attention/presence, S = text→scoring head. Brackets: 95% bootstrap over images.

## Margin between the two named instances

An instance's score is the highest logit of any query on it; the second row of each pair uses only its best-box query (the earlier rule).

| | extreme | second | second, plain left/right | relative |
|---|---:|---:|---:|---:|
| cases (both instances matched in all 8 conditions) | 198 | 187 | 189 | 168 |
| cases (both instances matched in all 8 conditions) — best-box query only | 198 | 187 | 189 | 168 |
| cases with effect (abs margin change > 0.5) | 194 | 170 | 170 | 116 |
| cases with effect (abs margin change > 0.5) — best-box query only | 188 | 166 | 160 | 138 |
| effect in the right direction | 0.990 | 0.936 | 0.942 | 0.762 |
| effect in the right direction — best-box query only | 0.717 | 0.706 | 0.720 | 0.577 |
| same, cases with effect only | 0.995 | 0.941 | 0.971 | 0.836 |
| same, cases with effect only — best-box query only | 0.718 | 0.711 | 0.738 | 0.594 |
| sufficiency E, median | 0.990 [0.989, 0.992] | 0.999 [0.998, 1.001] | 0.995 [0.993, 0.998] | 0.998 [0.995, 1.003] |
| sufficiency E, median — best-box query only | 0.990 [0.985, 0.993] | 1.001 [0.999, 1.004] | 0.999 [0.995, 1.001] | 0.998 [0.995, 1.002] |
| sufficiency D, median | -0.003 [-0.004, -0.002] | 0.001 [-0.000, 0.002] | -0.003 [-0.005, -0.002] | -0.001 [-0.003, 0.002] |
| sufficiency D, median — best-box query only | -0.002 [-0.004, -0.001] | 0.002 [-0.001, 0.004] | -0.001 [-0.002, 0.001] | 0.002 [-0.000, 0.005] |
| sufficiency S, median | -0.005 [-0.005, -0.004] | -0.001 [-0.001, -0.000] | -0.002 [-0.003, -0.001] | 0.001 [-0.004, 0.004] |
| sufficiency S, median — best-box query only | -0.005 [-0.007, -0.003] | 0.000 [-0.001, 0.001] | 0.000 [-0.001, 0.003] | -0.002 [-0.004, 0.001] |
| necessity E, median | 1.009 [1.007, 1.010] | 1.000 [0.998, 1.001] | 1.006 [1.003, 1.007] | 1.000 [0.996, 1.004] |
| necessity E, median — best-box query only | 1.008 [1.004, 1.012] | 0.999 [0.997, 1.002] | 0.999 [0.993, 1.002] | 0.999 [0.995, 1.002] |
| necessity D, median | 0.004 [0.003, 0.005] | -0.000 [-0.001, 0.001] | 0.002 [0.001, 0.005] | -0.001 [-0.003, 0.002] |
| necessity D, median — best-box query only | 0.004 [0.003, 0.006] | -0.001 [-0.004, 0.000] | -0.001 [-0.002, 0.001] | -0.001 [-0.003, 0.003] |
| necessity S, median | 0.005 [0.005, 0.006] | 0.001 [0.001, 0.002] | 0.003 [0.002, 0.005] | 0.001 [-0.001, 0.004] |
| necessity S, median — best-box query only | 0.006 [0.004, 0.008] | 0.000 [-0.001, 0.001] | 0.001 [-0.000, 0.004] | 0.001 [-0.001, 0.003] |

Interquartile range over cases:

| | extreme | second | second, plain left/right | relative |
|---|---:|---:|---:|---:|
| sufficiency E | 0.985 to 0.996 | 0.992 to 1.004 | 0.986 to 1.001 | 0.983 to 1.012 |
| sufficiency E — best-box query only | 0.948 to 1.011 | 0.985 to 1.015 | 0.977 to 1.014 | 0.948 to 1.019 |
| sufficiency D | -0.007 to -0.000 | -0.003 to 0.006 | -0.008 to 0.001 | -0.013 to 0.006 |
| sufficiency D — best-box query only | -0.015 to 0.029 | -0.009 to 0.014 | -0.007 to 0.018 | -0.008 to 0.018 |
| sufficiency S | -0.008 to -0.001 | -0.003 to 0.002 | -0.006 to 0.001 | -0.009 to 0.012 |
| sufficiency S — best-box query only | -0.016 to 0.003 | -0.003 to 0.003 | -0.004 to 0.014 | -0.010 to 0.009 |
| necessity E | 1.003 to 1.014 | 0.994 to 1.005 | 0.999 to 1.012 | 0.986 to 1.013 |
| necessity E — best-box query only | 0.971 to 1.036 | 0.983 to 1.009 | 0.969 to 1.010 | 0.968 to 1.011 |
| necessity D | 0.001 to 0.007 | -0.004 to 0.005 | -0.003 to 0.008 | -0.009 to 0.005 |
| necessity D — best-box query only | -0.013 to 0.031 | -0.012 to 0.009 | -0.009 to 0.010 | -0.015 to 0.022 |
| necessity S | 0.003 to 0.010 | -0.000 to 0.004 | -0.001 to 0.009 | -0.005 to 0.012 |
| necessity S — best-box query only | -0.005 to 0.017 | -0.004 to 0.004 | -0.007 to 0.010 | -0.009 to 0.012 |

## Choice: the instance under the model's overall top query

No rule for matching the pair. Flip rates are over the cases where the two unpatched runs choose different instances, patching in both directions.

| | extreme | second | second, plain left/right | relative |
|---|---:|---:|---:|---:|
| cases | 200 | 191 | 191 | 175 |
| top query on no instance of X, either prompt | 51 | 25 | 15 | 39 |
| same instance under both prompts | 6 | 50 | 5 | 81 |
| different instances | 143 | 116 | 171 | 55 |
| different instances, both as named | 132 | 36 | 13 | 37 |
| patching E flips the choice to the other run's instance | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.994 [0.985, 1.000] | 1.000 [1.000, 1.000] |
| patching D flips the choice to the other run's instance | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| patching S flips the choice to the other run's instance | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| patching E changes the choice at all | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| patching D changes the choice at all | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.003 [0.000, 0.009] | 0.000 [0.000, 0.000] |
| patching S changes the choice at all | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |

## Which instance is chosen (overall top query, unpatched, both prompts)

The second-from-left instance is also left of the second-from-right one: a right-direction effect for `second` does not show that the ordinal is
understood, only that the side word is used. These rows separate the two.

| | extreme | second | second, plain left/right | relative |
|---|---:|---:|---:|---:|
| mean instances of X | 3.05 | 5.27 | 5.27 | 2.96 |
| chance | 0.396 | 0.209 | 0.209 | 0.400 |
| referent | 0.797 | 0.419 | 0.230 | 0.483 |
| extreme on the named side | 0.000 | 0.199 | 0.678 | 0.000 |
| referent of the other prompt | 0.018 | 0.139 | 0.021 | 0.274 |
| another X | 0.043 | 0.160 | 0.021 | 0.080 |
| no annotated X | 0.142 | 0.084 | 0.050 | 0.163 |
