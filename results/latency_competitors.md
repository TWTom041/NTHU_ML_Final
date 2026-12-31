# Same-GPU comparison with published RES models

| model | gIoU | cIoU | median ms | p90 ms | extra ms per additional expression | peak memory (GiB) | total params | trained params | precision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SAM 3 | 0.487 | 0.355 | 203 | 204 | 65 | 3.8 | 841M | – | fp16 |
| SAM3-Sp (ours) | 0.631 | 0.533 | 212 | 213 | 73 | 3.8 | 841M | 0.50M | fp16 |
| SAM3-I | 0.633 | 0.538 | 236 | 238 | 81 | 5.0 | 1154M | ≈312M [3] | fp16 |
| SSP-SAM-336 | 0.683 | 0.611 | 258 | 261 | 21 | 5.7 | 1084M | 18.73M [1] | fp16 |
| SSP-SAM-224 | 0.648 | 0.571 | 242 | 246 | 19 | 4.7 | 805M | 18.37M [1] | fp16 |
| EVF-SAM | 0.775 | 0.761 | 264 | 268 | 43 | 4.0 | 1315M | ≈678M [2] | fp16 |
| EVF-SAM2 | 0.772 | 0.757 | 142 | 145 | 44 | 2.1 | 898M | ≈674M [2] | fp16 |

## Caveats

Measured 2026-12-31 on one Tesla V100-PCIE-32GB with no other process on the GPU, torch 2.14.1+cu126, 8 CPU cores. 300 spatial val expressions (`data/latency_sample.csv`), one at a time from image path to mask at the original resolution. Records and GPU state: `latency_competitors.json`; code: `src/spatial_sam3/evaluation/latency_competitors.py`.

- **Result.** EVF-SAM2 is the fastest. EVF-SAM and EVF-SAM2 are the most accurate, 0.003 gIoU apart. SAM3-Sp is third of seven in time for a single expression (after EVF-SAM2 and SAM 3) and sixth of seven in accuracy, ahead of SAM 3 only; its gaps to SSP-SAM-224 and SAM3-I are within noise. What SAM3-Sp has fewer of is trained parameters.
- **Several expressions per image.** SAM3-I (81 ms) and SAM3-Sp (73 ms) have the highest cost per additional expression. SSP-SAM is faster than SAM3-Sp from the second expression on, EVF-SAM from the third, EVF-SAM2 always. Reused: the image encoder output and the preprocessed image. EVF-SAM must rerun BEiT-3, which mixes image and text from its first layer.
- **Training images.** 160 of the 300 expressions are on images in the train split of another RefCOCO dataset. SAM3-Sp was trained without any val or test image. SSP-SAM's pre-training file (`merge.json`) contains these 160 images with boxes; EVF-SAM's released training loader takes all RefCOCO/+/g train expressions without a filter; SAM3-I's training files contain 234 of the 280 sample images. On the other 140 expressions the order at the top and bottom is the same (Details).
- **Checkpoints.** SSP-SAM has one checkpoint per dataset; each expression used the matching one (RefCOCO, RefCOCO+, RefCOCOg-umd). The other models use one checkpoint for everything.
- **SSP-SAM's published times** (27 and 53 ms on an A100 [1]) are not comparable: the released loader reads SAM image embeddings from disk, so they appear to leave out the SAM ViT-H encoder (our inference; the paper does not say). Here it runs for every expression. The released forward pass also copies debug tensors to the host, about 1 ms, which we left in.
- **Preprocessing** follows each release: on the CPU for SSP-SAM, EVF-SAM and SAM3-I (16 to 27 ms), on the GPU for SAM 3 (1 ms). Subtracting it does not change the order of SAM3-Sp and any other model.
- **Precision.** fp16 autocast for all (EVF-SAM also has fp16 weights, as released). fp32 changes gIoU by less than 0.001 for SSP-SAM and EVF-SAM. The SAM3-I authors use bf16, which the V100 lacks; bf16 on another GPU gives gIoU 0.632 instead of 0.633.
- **Attention.** SAM 3 and SAM3-I: PyTorch SDPA. SAM ViT-H (SSP-SAM, EVF-SAM) and BEiT-3: explicit matrix products. CLIP: SDPA except the last 6 vision blocks. SAM 2: SDPA. No xformers; the V100 has no flash attention, so ratios on newer GPUs can differ.
- **Code versions.** SSP-SAM 7d69aaf, EVF-SAM 9935dc5, SAM3-I 5656d47. The evf-sam2 checkpoint belongs to older code (single mask, two-step resize), which we follow; with the current code it takes 130 ms at gIoU 0.765.
- **Parameters.** Total = all parameters loaded. EVF-SAM's trained count is derived: BEiT-3 673M and projector 1.3M, plus 4M SAM prompt encoder and mask decoder for EVF-SAM (frozen in EVF-SAM2). SAM3-I: without the unused second copy of the text encoder that its loader keeps; almost all of its 312M adapter weights are zero in the released checkpoint (`sam3i.md`).
- **Memory** is the peak allocated by PyTorch, weights included.
- **Not measured.** LISA (does not fit on disk); Effi-EVF-SAM (no public weights found).

[1] SSP-SAM, arXiv 2603.18086, Table VII (trained parameters, time) and Table II (accuracy). [2] EVF-SAM, arXiv 2406.20076, Tables 1, 5 and 6, and the repository README. [3] SAM3-I, ACL 2026, Appendix D.

## Details

Median time per stage (ms), and mean total:

| model | mean total | load | preprocess | encode | rest | output |
| --- | --- | --- | --- | --- | --- | --- |
| SAM 3 | 203 | 2.7 | 1.2 | 134.2 | 65.0 | 0.1 |
| SAM3-Sp (ours) | 212 | 2.7 | 1.2 | 134.4 | 73.3 | 0.1 |
| SAM3-I | 236 | 3.1 | 16.3 | 134.0 | 82.4 | 0.1 |
| SSP-SAM-336 | 258 | 3.0 | 19.0 | 214.4 | 21.2 | 0.1 |
| SSP-SAM-336, fp32 | 665 | 3.0 | 19.3 | 623.1 | 19.2 | 0.1 |
| SSP-SAM-224 | 242 | 2.9 | 17.6 | 201.9 | 19.4 | 0.1 |
| SSP-SAM-224, fp32 | 625 | 3.0 | 18.3 | 587.6 | 15.5 | 0.1 |
| EVF-SAM | 264 | 3.0 | 23.2 | 193.6 | 43.7 | 0.1 |
| EVF-SAM, fp32 | 634 | 3.1 | 20.6 | 577.3 | 32.8 | 0.1 |
| EVF-SAM2 | 142 | 3.0 | 27.4 | 66.8 | 44.9 | 0.1 |
| EVF-SAM2, fp32 | 263 | 3.0 | 25.0 | 199.9 | 34.2 | 0.1 |

gIoU / cIoU per dataset (100 expressions each); gIoU on the expressions whose image is in no RefCOCO/+/g train split; gIoU of SAM3-Sp minus the model's on all 300 (95% paired bootstrap):

| model | refcoco | refcoco+ | refcocog | gIoU, image in no train split (n = 140) | SAM3-Sp minus model |
| --- | --- | --- | --- | --- | --- |
| SAM 3 | 0.567 / 0.429 | 0.316 / 0.217 | 0.579 / 0.424 | 0.459 | +0.143 [+0.101, +0.186] |
| SAM3-Sp (ours) | 0.722 / 0.702 | 0.437 / 0.330 | 0.732 / 0.597 | 0.596 | – |
| SAM3-I | 0.733 / 0.684 | 0.470 / 0.371 | 0.694 / 0.565 | 0.591 | -0.002 [-0.033, +0.029] |
| SSP-SAM-336 | 0.777 / 0.752 | 0.523 / 0.391 | 0.750 / 0.698 | 0.680 | -0.053 [-0.099, -0.007] |
| SSP-SAM-336, fp32 | 0.777 / 0.753 | 0.523 / 0.391 | 0.750 / 0.698 | 0.680 | -0.053 [-0.099, -0.007] |
| SSP-SAM-224 | 0.739 / 0.695 | 0.514 / 0.383 | 0.692 / 0.646 | 0.619 | -0.018 [-0.063, +0.028] |
| SSP-SAM-224, fp32 | 0.739 / 0.695 | 0.514 / 0.382 | 0.692 / 0.646 | 0.619 | -0.018 [-0.063, +0.028] |
| EVF-SAM | 0.827 / 0.823 | 0.679 / 0.637 | 0.818 / 0.817 | 0.709 | -0.144 [-0.189, -0.099] |
| EVF-SAM, fp32 | 0.827 / 0.823 | 0.679 / 0.637 | 0.818 / 0.817 | 0.709 | -0.144 [-0.189, -0.099] |
| EVF-SAM2 | 0.797 / 0.796 | 0.697 / 0.656 | 0.820 / 0.814 | 0.694 | -0.141 [-0.186, -0.096] |
| EVF-SAM2, fp32 | 0.797 / 0.796 | 0.698 / 0.656 | 0.820 / 0.814 | 0.695 | -0.141 [-0.187, -0.097] |

Setup check: gIoU / cIoU on 200 random expressions from each whole val split (non-spatial included), next to the published whole-split numbers:

| model | refcoco | refcoco+ | refcocog | published val (RefCOCO, RefCOCO+, RefCOCOg) |
| --- | --- | --- | --- | --- |
| SAM3-Sp (ours) | 0.735 / 0.690 | 0.648 / 0.574 | 0.653 / 0.550 | – |
| SSP-SAM-336 | 0.807 / 0.792 | 0.704 / 0.641 | 0.701 / 0.667 | gIoU .794, .712, .723; cIoU .771, .660, .683 [1] |
| SSP-SAM-224 | 0.766 / 0.760 | 0.697 / 0.640 | 0.681 / 0.682 | gIoU .779, .691, .697; cIoU .751, .639, .653 [1] |
| EVF-SAM | 0.828 / 0.807 | 0.805 / 0.785 | 0.742 / 0.732 | cIoU .821, .752, .768 [2] |
| EVF-SAM2 | 0.816 / 0.796 | 0.809 / 0.785 | 0.769 / 0.750 | cIoU .827, .763, .770 [2] |
