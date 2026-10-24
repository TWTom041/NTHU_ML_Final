# SAM3 Agent (Qwen3-VL-8B-Thinking, vLLM 0.19.1 fp16) on the official-split sample (1600 / 1600 sessions done)

Sample `data/agent_sample.csv`: 200 spatial expressions per RefCOCO/+/g split, seed 0. Official agent loop, MLLM (vLLM) and SAM3 (fp16) on one V100; agent errors count as IoU 0. `median s (concurrent)` is per session with several sessions sharing the GPU; single-stream latency is in `latency_sam3-agent.json`.

| benchmark | subset | sample n | n | gIoU | cIoU | Acc@0.5 | error rate | MLLM calls | median s (concurrent) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| refcoco-val | spatial | 200 | 200 | 0.631 | 0.666 | 0.710 | 0.120 | 2.795 | 141.148 |
| refcoco-val | absolute | 139 | 139 | 0.665 | 0.718 | 0.741 | 0.129 | 2.748 | 136.869 |
| refcoco-val | ordinal | 34 | 34 | 0.614 | 0.606 | 0.706 | 0.118 | 2.647 | 138.164 |
| refcoco-val | relative | 27 | 27 | 0.474 | 0.366 | 0.556 | 0.074 | 3.222 | 170.625 |
| refcoco-testA | spatial | 200 | 200 | 0.636 | 0.672 | 0.725 | 0.150 | 3.190 | 147.834 |
| refcoco-testA | absolute | 146 | 146 | 0.663 | 0.685 | 0.760 | 0.137 | 2.904 | 141.871 |
| refcoco-testA | ordinal | 32 | 32 | 0.635 | 0.673 | 0.719 | 0.094 | 3.969 | 178.996 |
| refcoco-testA | relative | 22 | 22 | 0.456 | 0.537 | 0.500 | 0.318 | 3.955 | 208.772 |
| refcoco-testB | spatial | 200 | 200 | 0.638 | 0.603 | 0.705 | 0.125 | 2.815 | 140.401 |
| refcoco-testB | absolute | 162 | 162 | 0.688 | 0.634 | 0.759 | 0.105 | 2.846 | 134.285 |
| refcoco-testB | ordinal | 24 | 24 | 0.491 | 0.469 | 0.542 | 0.125 | 2.417 | 172.134 |
| refcoco-testB | relative | 14 | 14 | 0.309 | 0.347 | 0.357 | 0.357 | 3.143 | 179.356 |
| refcoco+-val | spatial | 200 | 200 | 0.429 | 0.371 | 0.470 | 0.235 | 3.105 | 184.803 |
| refcoco+-val | absolute | 6 | 6 | 0.513 | 0.615 | 0.500 | 0.000 | 5.167 | 148.146 |
| refcoco+-val | ordinal | 9 | 9 | 0.415 | 0.391 | 0.444 | 0.222 | 2.000 | 142.424 |
| refcoco+-val | relative | 185 | 185 | 0.427 | 0.363 | 0.470 | 0.243 | 3.092 | 188.109 |
| refcoco+-testA | spatial | 200 | 200 | 0.409 | 0.402 | 0.465 | 0.260 | 3.360 | 193.571 |
| refcoco+-testA | absolute | 10 | 10 | 0.402 | 0.286 | 0.400 | 0.100 | 2.300 | 162.226 |
| refcoco+-testA | ordinal | 5 | 5 | 0.517 | 0.393 | 0.600 | 0.000 | 4.600 | 317.732 |
| refcoco+-testA | relative | 185 | 185 | 0.406 | 0.410 | 0.465 | 0.276 | 3.384 | 193.209 |
| refcoco+-testB | spatial | 200 | 200 | 0.465 | 0.491 | 0.515 | 0.235 | 3.190 | 175.480 |
| refcoco+-testB | absolute | 18 | 18 | 0.518 | 0.481 | 0.556 | 0.333 | 3.333 | 295.477 |
| refcoco+-testB | ordinal | 6 | 6 | 0.451 | 0.413 | 0.500 | 0.167 | 3.500 | 239.060 |
| refcoco+-testB | relative | 176 | 176 | 0.460 | 0.495 | 0.511 | 0.227 | 3.165 | 173.317 |
| refcocog-val | spatial | 200 | 200 | 0.627 | 0.594 | 0.695 | 0.110 | 3.040 | 162.461 |
| refcocog-val | absolute | 66 | 66 | 0.646 | 0.633 | 0.697 | 0.091 | 2.758 | 152.150 |
| refcocog-val | ordinal | 7 | 7 | 0.716 | 0.608 | 0.857 | 0.000 | 2.571 | 155.185 |
| refcocog-val | relative | 127 | 127 | 0.613 | 0.573 | 0.685 | 0.126 | 3.213 | 172.231 |
| refcocog-test | spatial | 200 | 200 | 0.569 | 0.553 | 0.645 | 0.145 | 2.920 | 158.210 |
| refcocog-test | absolute | 71 | 71 | 0.566 | 0.518 | 0.606 | 0.169 | 3.268 | 149.588 |
| refcocog-test | ordinal | 15 | 15 | 0.725 | 0.743 | 0.867 | 0.000 | 2.000 | 122.152 |
| refcocog-test | relative | 114 | 114 | 0.551 | 0.558 | 0.640 | 0.149 | 2.825 | 175.128 |
| pooled | spatial | 1600 | 1600 | 0.550 | 0.543 | 0.616 | 0.172 | 3.052 | 161.676 |

Errors: error: ValueError × 275, error: AssertionError × 1
