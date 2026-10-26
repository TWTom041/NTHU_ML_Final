# SAM3 Agent (Qwen3.8-27B, 4-bit GPTQ community quant (palmfuture, rev d85a556), vLLM 0.19.1 fp16 activations) on the official-split sample (1600 / 1600 sessions done)

Sample `data/agent_sample.csv`: 200 spatial expressions per RefCOCO/+/g split, seed 0. Official agent loop, MLLM (vLLM) and SAM3 (fp16) on one V100; agent errors count as IoU 0. `median s (concurrent)` is per session with several sessions sharing the GPU; single-stream latency is in `latency_sam3-agent-27b.json`.

| benchmark | subset | sample n | n | gIoU | cIoU | Acc@0.5 | error rate | MLLM calls | median s (concurrent) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| refcoco-val | spatial | 200 | 200 | 0.791 | 0.793 | 0.900 | 0.035 | 2.170 | 150.864 |
| refcoco-val | absolute | 139 | 139 | 0.811 | 0.817 | 0.921 | 0.029 | 2.108 | 130.183 |
| refcoco-val | ordinal | 34 | 34 | 0.818 | 0.819 | 0.941 | 0.000 | 2.235 | 233.214 |
| refcoco-val | relative | 27 | 27 | 0.656 | 0.567 | 0.741 | 0.111 | 2.407 | 174.312 |
| refcoco-testA | spatial | 200 | 200 | 0.784 | 0.790 | 0.905 | 0.040 | 2.200 | 153.161 |
| refcoco-testA | absolute | 146 | 146 | 0.816 | 0.818 | 0.945 | 0.027 | 2.171 | 141.102 |
| refcoco-testA | ordinal | 32 | 32 | 0.772 | 0.757 | 0.875 | 0.062 | 2.062 | 168.588 |
| refcoco-testA | relative | 22 | 22 | 0.595 | 0.589 | 0.682 | 0.091 | 2.591 | 207.266 |
| refcoco-testB | spatial | 200 | 200 | 0.767 | 0.715 | 0.845 | 0.035 | 2.360 | 150.931 |
| refcoco-testB | absolute | 162 | 162 | 0.767 | 0.718 | 0.846 | 0.025 | 2.407 | 143.921 |
| refcoco-testB | ordinal | 24 | 24 | 0.752 | 0.602 | 0.833 | 0.125 | 2.042 | 224.170 |
| refcoco-testB | relative | 14 | 14 | 0.782 | 0.820 | 0.857 | 0.000 | 2.357 | 303.990 |
| refcoco+-val | spatial | 200 | 200 | 0.667 | 0.559 | 0.755 | 0.030 | 2.510 | 167.006 |
| refcoco+-val | absolute | 6 | 6 | 0.875 | 0.875 | 1.000 | 0.000 | 2.333 | 163.799 |
| refcoco+-val | ordinal | 9 | 9 | 0.585 | 0.557 | 0.667 | 0.222 | 2.667 | 406.068 |
| refcoco+-val | relative | 185 | 185 | 0.664 | 0.550 | 0.751 | 0.022 | 2.508 | 161.360 |
| refcoco+-testA | spatial | 200 | 200 | 0.650 | 0.616 | 0.750 | 0.055 | 2.250 | 171.346 |
| refcoco+-testA | absolute | 10 | 10 | 0.606 | 0.596 | 0.600 | 0.100 | 2.000 | 186.219 |
| refcoco+-testA | ordinal | 5 | 5 | 0.331 | 0.111 | 0.400 | 0.200 | 2.200 | 135.950 |
| refcoco+-testA | relative | 185 | 185 | 0.661 | 0.650 | 0.768 | 0.049 | 2.265 | 168.638 |
| refcoco+-testB | spatial | 200 | 200 | 0.652 | 0.649 | 0.735 | 0.085 | 2.290 | 174.571 |
| refcoco+-testB | absolute | 18 | 18 | 0.654 | 0.612 | 0.722 | 0.167 | 2.333 | 196.419 |
| refcoco+-testB | ordinal | 6 | 6 | 0.578 | 0.554 | 0.667 | 0.000 | 4.000 | 189.779 |
| refcoco+-testB | relative | 176 | 176 | 0.654 | 0.656 | 0.739 | 0.080 | 2.227 | 166.061 |
| refcocog-val | spatial | 200 | 200 | 0.726 | 0.741 | 0.800 | 0.030 | 2.225 | 142.145 |
| refcocog-val | absolute | 66 | 66 | 0.696 | 0.703 | 0.742 | 0.061 | 2.258 | 117.992 |
| refcocog-val | ordinal | 7 | 7 | 0.731 | 0.827 | 0.857 | 0.000 | 2.000 | 135.359 |
| refcocog-val | relative | 127 | 127 | 0.741 | 0.756 | 0.827 | 0.016 | 2.220 | 144.854 |
| refcocog-test | spatial | 200 | 200 | 0.727 | 0.693 | 0.825 | 0.040 | 2.320 | 150.095 |
| refcocog-test | absolute | 71 | 71 | 0.724 | 0.680 | 0.789 | 0.042 | 2.338 | 149.551 |
| refcocog-test | ordinal | 15 | 15 | 0.783 | 0.814 | 0.867 | 0.000 | 2.000 | 131.876 |
| refcocog-test | relative | 114 | 114 | 0.720 | 0.689 | 0.842 | 0.044 | 2.351 | 161.325 |
| pooled | spatial | 1600 | 1600 | 0.720 | 0.695 | 0.814 | 0.044 | 2.291 | 157.716 |

Errors: error: ValueError × 67, error: AssertionError × 3
