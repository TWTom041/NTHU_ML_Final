# Linear probes — referent identification, dev split

| top-1 among same-category candidates | overall | absolute | ordinal | relative |
|---|---:|---:|---:|---:|
| test expressions | 2394 | 1410 | 274 | 710 |
| chance | 0.316 | 0.327 | 0.215 | 0.334 |
| SAM3 score | 0.724 | 0.840 | 0.602 | 0.542 |
| SAM3 score, best-box query only | 0.508 | 0.550 | 0.423 | 0.456 |
| geometry, linear | 0.389 | 0.409 | 0.255 | 0.403 |
| geometry x prompt | 0.638 | 0.758 | 0.500 | 0.452 |
| vision, linear | 0.397 | 0.413 | 0.299 | 0.403 |
| vision x prompt | 0.670 | 0.770 | 0.624 | 0.487 |
| memory, linear | 0.775 | 0.885 | 0.679 | 0.594 |
| memory x prompt | 0.729 | 0.838 | 0.650 | 0.544 |
| query, linear | 0.764 | 0.872 | 0.664 | 0.589 |
| query x prompt | 0.708 | 0.822 | 0.609 | 0.520 |
| top query, linear | 0.769 | 0.877 | 0.657 | 0.597 |

probe minus SAM3 score [95% interval, resampling images]:

- query, linear, overall: +0.040 [+0.023, +0.057]
- query, linear, absolute: +0.033 [+0.015, +0.051]
- query, linear, ordinal: +0.062 [+0.017, +0.106]
- query, linear, relative: +0.046 [+0.010, +0.083]
- top query, linear, overall: +0.044 [+0.029, +0.060]
- top query, linear, absolute: +0.037 [+0.021, +0.053]
- top query, linear, ordinal: +0.055 [+0.017, +0.093]
- top query, linear, relative: +0.055 [+0.018, +0.093]
- memory, linear, overall: +0.051 [+0.034, +0.068]
- memory, linear, absolute: +0.045 [+0.027, +0.064]
- memory, linear, ordinal: +0.077 [+0.033, +0.122]
- memory, linear, relative: +0.052 [+0.012, +0.092]

SAM3-Sp (top query, correct if mask IoU >= 0.5) minus probe:

- query, linear, all (2394): +0.023 [+0.002, +0.044]
- query, linear, both models on the category (1929): +0.065 [+0.046, +0.085]
- memory, linear, all (2394): +0.012 [-0.006, +0.030]
- memory, linear, both models on the category (1929): +0.047 [+0.031, +0.063]
