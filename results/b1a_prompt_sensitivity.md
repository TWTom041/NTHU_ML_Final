# B1(a) prompt sensitivity — plain SAM3, dev split

| metric | {x} on the left | the {x} on the left | left {x} | {x} at the top | the {x} at the top | top {x} |
|---|---:|---:|---:|---:|---:|---:|
| cases (both extremes detected) | 199 | 199 | 199 | 197 | 197 | 197 |
| mean instances per case | 3.06 | 3.06 | 3.06 | 3.63 | 3.63 | 3.63 |
| chance top-1 | 0.395 | 0.395 | 0.395 | 0.349 | 0.349 | 0.349 |
| top-1 = first instance, bare noun | 0.387 | 0.387 | 0.387 | 0.315 | 0.315 | 0.315 |
| top-1 accuracy, first prompt (left/top) | 0.608 | 0.568 | 0.472 | 0.431 | 0.386 | 0.401 |
| top-1 accuracy, second prompt (right/bottom) | 0.653 | 0.658 | 0.598 | 0.477 | 0.513 | 0.518 |
| sensitivity (top-1 differs) | 0.643 | 0.638 | 0.563 | 0.599 | 0.528 | 0.553 |
| directional gain, mean | +0.2373 | +0.2219 | +0.1359 | +0.1027 | +0.0711 | +0.0647 |
| directional gain > 0 rate | 0.789 | 0.749 | 0.729 | 0.665 | 0.670 | 0.685 |
| returned @0.5: both | 0.023 | 0.020 | 0.078 | 0.079 | 0.145 | 0.033 |
| returned @0.5: referent only | 0.427 | 0.437 | 0.324 | 0.282 | 0.254 | 0.162 |
| returned @0.5: other only | 0.013 | 0.013 | 0.048 | 0.099 | 0.129 | 0.048 |
| returned @0.5: neither | 0.538 | 0.530 | 0.550 | 0.541 | 0.472 | 0.756 |
| presence, bare noun | 0.959 | 0.959 | 0.959 | 0.962 | 0.962 | 0.962 |
| presence, spatial prompts | 0.797 | 0.824 | 0.796 | 0.647 | 0.744 | 0.472 |

Median stage ratio d(first, second) / d(X, first):

| stage | {x} on the left | the {x} on the left | left {x} | {x} at the top | the {x} at the top | top {x} |
|---|---:|---:|---:|---:|---:|---:|
| text_tokens | 0.337 | 0.267 | 0.931 | 0.480 | 0.379 | 1.112 |
| fused_memory | 1.124 | 1.112 | 1.168 | 1.030 | 1.092 | 1.199 |
| queries | 5.135 | 5.203 | 4.364 | 1.217 | 1.386 | 1.476 |
| pooled_prompt | 0.326 | 0.227 | 0.264 | 0.362 | 0.259 | 0.450 |
| scores | 0.998 | 1.003 | 1.031 | 1.091 | 1.095 | 1.073 |
