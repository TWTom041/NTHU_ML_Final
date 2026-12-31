# Official comparisons: 95% intervals resampling images

| Difference in gIoU | Expressions | Images | Mean | 95% interval |
|---|---:|---:|---:|---|
| SAM 3-Sp - SAM 3, RefCOCO/+/g, ordinal + relative | 8201 | 3431 | +0.158 | [+0.148, +0.168] |
| SAM 3-Sp with the rule for near - SAM 3-Sp, same expressions | 8201 | 3431 | +0.007 | [+0.002, +0.012] |
| SAM 3-Sp - SAM 3, Ref-L4 (box IoU) | 34566 | 8885 | +0.068 | [+0.062, +0.074] |
| SAM 3-Sp - Agent 8B, all sessions | 1600 | 1231 | +0.068 | [+0.045, +0.091] |
| SAM 3-Sp - Agent 8B, completed sessions | 1324 | 1064 | -0.025 | [-0.048, -0.002] |
| SAM 3-Sp - Agent 27B, all sessions | 1600 | 1231 | -0.102 | [-0.123, -0.081] |
| SAM 3-Sp - Agent 27B, completed sessions | 1530 | 1192 | -0.126 | [-0.147, -0.106] |
