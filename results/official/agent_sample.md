# SAM3 Agent on the official-split sample (161 / 1600 sessions done)

Sample `data/agent_sample.csv`: 200 spatial expressions per RefCOCO/+/g split, seed 0. Official agent loop, Qwen3-VL-8B-Thinking (vLLM fp16) and SAM3 on one V100; agent errors count as IoU 0. `median s (concurrent)` is per session with several sessions sharing the GPU; single-stream latency is in `latency_sam3-agent.json`.

| benchmark | subset | sample n | n | gIoU | cIoU | Acc@0.5 | error rate | MLLM calls | median s (concurrent) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| refcoco-val | spatial | 200 | 19 | 0.593 | 0.584 | 0.684 | 0.105 | 2.895 | 151.630 |
| refcoco-val | absolute | 139 | 11 | 0.609 | 0.636 | 0.727 | 0.182 | 3.545 | 151.630 |
| refcoco-val | ordinal | 34 | 4 | 0.642 | 0.646 | 0.750 | 0.000 | 2.000 | 134.945 |
| refcoco-val | relative | 27 | 4 | 0.503 | 0.400 | 0.500 | 0.000 | 2.000 | 171.001 |
| refcoco-testA | spatial | 200 | 20 | 0.734 | 0.621 | 0.800 | 0.000 | 2.800 | 144.230 |
| refcoco-testA | absolute | 146 | 16 | 0.723 | 0.594 | 0.812 | 0.000 | 3.000 | 140.896 |
| refcoco-testA | ordinal | 32 | 3 | 0.909 | 0.917 | 1.000 | 0.000 | 2.000 | 183.592 |
| refcoco-testA | relative | 22 | 1 | 0.386 | 0.386 | 0.000 | 0.000 | 2.000 | 191.838 |
| refcoco-testB | spatial | 200 | 20 | 0.535 | 0.642 | 0.600 | 0.150 | 3.500 | 147.756 |
| refcoco-testB | absolute | 162 | 14 | 0.574 | 0.645 | 0.643 | 0.143 | 3.929 | 112.112 |
| refcoco-testB | ordinal | 24 | 5 | 0.352 | 0.524 | 0.400 | 0.200 | 2.600 | 191.517 |
| refcoco-testB | relative | 14 | 1 | 0.901 | 0.901 | 1.000 | 0.000 | 2.000 | 216.773 |
| refcoco+-val | spatial | 200 | 21 | 0.343 | 0.240 | 0.333 | 0.286 | 2.762 | 123.381 |
| refcoco+-val | absolute | 6 | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 2.000 | 115.604 |
| refcoco+-val | ordinal | 9 | 2 | 0.469 | 0.637 | 0.500 | 0.500 | 2.000 | 115.664 |
| refcoco+-val | relative | 185 | 18 | 0.348 | 0.223 | 0.333 | 0.278 | 2.889 | 138.953 |
| refcoco+-testA | spatial | 200 | 21 | 0.337 | 0.288 | 0.381 | 0.333 | 2.619 | 212.676 |
| refcoco+-testA | absolute | 10 | 2 | 0.638 | 0.605 | 0.500 | 0.000 | 4.000 | 211.639 |
| refcoco+-testA | ordinal | 5 | 0 | — | — | — | — | — | — |
| refcoco+-testA | relative | 185 | 19 | 0.305 | 0.261 | 0.368 | 0.368 | 2.474 | 236.720 |
| refcoco+-testB | spatial | 200 | 20 | 0.419 | 0.437 | 0.450 | 0.200 | 3.050 | 183.144 |
| refcoco+-testB | absolute | 18 | 3 | 0.736 | 0.598 | 0.667 | 0.000 | 4.000 | 470.534 |
| refcoco+-testB | ordinal | 6 | 0 | — | — | — | — | — | — |
| refcoco+-testB | relative | 176 | 17 | 0.363 | 0.408 | 0.412 | 0.235 | 2.882 | 163.047 |
| refcocog-val | spatial | 200 | 20 | 0.641 | 0.612 | 0.750 | 0.050 | 2.800 | 133.988 |
| refcocog-val | absolute | 66 | 7 | 0.657 | 0.709 | 0.714 | 0.143 | 2.429 | 132.278 |
| refcocog-val | ordinal | 7 | 3 | 0.544 | 0.400 | 0.667 | 0.000 | 3.333 | 149.337 |
| refcocog-val | relative | 127 | 10 | 0.659 | 0.661 | 0.800 | 0.000 | 2.900 | 129.434 |
| refcocog-test | spatial | 200 | 20 | 0.446 | 0.334 | 0.500 | 0.200 | 2.150 | 138.399 |
| refcocog-test | absolute | 71 | 8 | 0.387 | 0.134 | 0.375 | 0.125 | 2.125 | 104.999 |
| refcocog-test | ordinal | 15 | 2 | 0.896 | 0.876 | 1.000 | 0.000 | 2.000 | 178.028 |
| refcocog-test | relative | 114 | 10 | 0.402 | 0.302 | 0.500 | 0.300 | 2.200 | 138.399 |
| pooled | spatial | 1600 | 161 | 0.503 | 0.477 | 0.559 | 0.168 | 2.820 | 154.699 |

Errors: error: ValueError × 27
