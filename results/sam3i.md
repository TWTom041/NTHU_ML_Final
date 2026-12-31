# SAM3-I on our evaluation sets

gIoU / cIoU / P@0.5, in %.

| expressions | n | SAM3-I, best query | SAM3-I, their read-out | SAM3-Sp | SAM 3 | gIoU, SAM3-Sp minus SAM3-I (best query) |
| --- | --- | --- | --- | --- | --- | --- |
| 300 spatial expressions (speed table) | 300 | 63.2 / 53.8 / 71.3 | 63.2 / 53.8 / 71.3 | 63.1 / 53.3 / 70.3 | 48.7 / 35.5 / 55.3 | -0.2 [-3.2, +2.9] |
| RefCOCO val, first sentence of each object (their evaluation set) | 3811 | 75.5 / 70.9 / 84.5 | 75.5 / 70.9 / 84.5 | 74.6 / 69.3 / 83.2 | 60.9 / 54.8 / 67.5 | -0.9 [-1.6, -0.1] |
| RefCOCO val | 10834 | 76.2 / 71.9 / 85.4 | 76.1 / 71.8 / 85.4 | 75.2 / 70.2 / 83.9 | 61.0 / 54.9 / 67.3 | -0.9 [-1.4, -0.5] |
| RefCOCO testA | 5657 | 78.6 / 75.4 / 88.6 | 78.6 / 75.4 / 88.6 | 77.8 / 74.3 / 87.4 | 62.5 / 59.0 / 69.5 | -0.8 [-1.4, -0.2] |
| RefCOCO testB | 5095 | 74.0 / 68.9 / 82.3 | 74.0 / 68.9 / 82.3 | 71.0 / 64.5 / 78.6 | 59.8 / 52.1 / 66.1 | -2.9 [-3.7, -2.1] |
| RefCOCO+ val | 10758 | 65.6 / 58.1 / 73.6 | 65.5 / 58.1 / 73.6 | 64.7 / 56.6 / 72.1 | 48.6 / 43.1 / 52.5 | -0.8 [-1.5, -0.2] |
| RefCOCO+ testA | 5726 | 72.2 / 65.9 / 81.5 | 72.2 / 65.9 / 81.5 | 73.0 / 66.6 / 82.0 | 53.6 / 49.8 / 58.6 | +0.8 [+0.0, +1.5] |
| RefCOCO+ testB | 4889 | 57.1 / 48.7 / 63.4 | 57.1 / 48.8 / 63.4 | 56.1 / 46.9 / 61.7 | 43.7 / 36.6 / 48.2 | -1.0 [-2.1, +0.0] |
| RefCOCOg val | 4896 | 70.1 / 64.3 / 78.9 | 70.1 / 64.3 / 78.9 | 70.2 / 63.9 / 78.9 | 62.5 / 55.5 / 70.2 | +0.2 [-0.7, +1.1] |
| RefCOCOg test | 9602 | 70.4 / 64.2 / 79.4 | 70.4 / 64.2 / 79.4 | 71.0 / 64.7 / 79.9 | 61.7 / 54.4 / 69.5 | +0.6 [+0.0, +1.2] |
| ordinal and relative, all splits | 8201 | 57.7 / 46.7 / 65.2 | 57.7 / 46.7 / 65.2 | 56.7 / 45.1 / 63.9 | 40.9 / 29.8 / 45.3 | -1.0 [-1.8, -0.2] |
| all splits, image not in SAM3-I's training files | 7482 | 65.5 / 56.9 / 73.8 | 65.5 / 56.9 / 73.8 | 64.7 / 56.2 / 72.5 | 48.8 / 40.4 / 53.2 | -0.8 [-1.6, -0.1] |
| ordinal and relative, image not in SAM3-I's training files | 1376 | 50.6 / 37.7 / 57.1 | 50.6 / 37.7 / 57.1 | 49.4 / 37.6 / 55.9 | 33.4 / 21.8 / 35.9 | -1.1 [-3.0, +0.8] |

## Notes

SAM3-I (ACL 2026, arXiv 2512.04585), code 5656d47, released Stage 3 checkpoint, run with `src/spatial_sam3/evaluation/sam3i.py` on one AMD R9700 (bf16, as in the authors' script). SAM3-Sp and SAM 3: our official results (`results/official_full`, V100, fp16). Best query: the highest-scoring query, always returned. Their read-out: the same query, but an empty mask if its score is 0.5 or less. Intervals: 95%, paired, images resampled.

- **Published number.** The paper gives 76.3 gIoU / 85.5 P@50 on RefCOCO without naming the split. RefCOCO val with all sentences comes closest (76.1 / 85.4). The released evaluation file is RefCOCO val with only the first sentence of each object (3,811 expressions); on it the authors' own scripts give 75.48 / 84.52, and ours 75.5 / 84.5.
- **Training data.** The released training files contain 5,980 of our 6,549 evaluation images: RefCOCO/+/g train of the other datasets, gRefCOCO, Ref-ZOM (5,166 alone), and MMR and HMPL-Instruct on COCO train2017. 34,775 of the 57,457 evaluation expressions describe an object that is a training target there, and 1,035 occur with the same sentence on the same image. We take the files and configs as released; we cannot check what the checkpoint was in fact trained on. SAM3-Sp has seen none of these images.
- **Parameters.** 1,154.6M in total and 314.1M in adapters and projections (published: 1.1B and 311.9M). In the released checkpoint every weight matrix of the text-encoder adapters is exactly zero (311.4M parameters); of these adapters only bias vectors act. For sentences that name their target (all of ours), 645,120 trained parameters are non-zero and act: 398,592 in the fusion encoder and decoder, 197,376 in a copy of the mask predictor, 49,152 biases in the text encoder. SAM3-Sp trains 495,872. Likely cause, from the code: both projections of each adapter start at zero, so neither receives a gradient.
- **Checkpoint state.** Its metadata says stage 3, epoch 2; the released config trains 4 epochs.
- **Speed** on our V100 (`latency_competitors.md`): 236 ms for one expression, 81 ms for each further one on the same image (SAM3-Sp: 212 and 73). 16 ms of the 236 are image resizing on the CPU, as released.
- **ROCm.** Batches are padded to 16 prompts, because ROCm compiles kernels for every new batch size. On the 300 expressions, 2 IoUs differ by more than 0.05 between this run and the V100 (fp16).

## Training files

| training file | COCO images | of our 6,549 evaluation images |
| --- | --- | --- |
| HMPL-Instruct_1to1 | 33588 | 2101 |
| HMPL-Instruct_1toAll | 19675 | 1650 |
| HMPL-Instruct_1toN | 1785 | 152 |
| MMR | 45618 | 2911 |
| ReasonSeg | 0 | 0 |
| Ref-ZOM | 31907 | 5166 |
| RefCOCO | 16985 | 1889 |
| RefCOCOg | 21780 | 1856 |
| RefCOCOplus | 16981 | 1890 |
| gRefCOCO | 16831 | 1878 |
