# Published full-split referring segmentation results

Every number below was read from the cited table. "cIoU" and "oIoU" are the same quantity (total intersection / total union over the split). "mIoU" and "gIoU" (as LISA, EVF-SAM and SAM3-I use it) are both the per-sample mean IoU. **Never compare a cIoU/oIoU row with an mIoU/gIoU row.** RefCOCOg is the UMD split.

## A. Same metric: cIoU / oIoU (directly comparable columns)

| Method | Backbone / MLLM | Training data | RefCOCO val / testA / testB | RefCOCO+ val / testA / testB | RefCOCOg val / test | Source |
|---|---|---|---|---|---|---|
| LISA-7B | LLaVA 7B + SAM | mixed (semantic seg., referring seg., VQA) | 74.1 / 76.5 / 71.1 | 62.4 / 67.4 / 56.5 | 66.4 / 68.5 | Table 2, https://arxiv.org/abs/2308.00692 |
| LISA-7B (fine-tuned on referring seg.) | same | mixed, then referring seg. | 74.9 / 79.1 / 72.3 | 65.1 / 70.8 / 58.1 | 67.9 / 70.6 | Table 2, same |
| GLaMM-7B | Vicuna 7B | GranD pre-training, then RefCOCO/+/g | 79.5 / 83.2 / 76.9 | 72.6 / 78.7 / 64.6 | 74.2 / 74.9 | Table 4 and App. A, https://arxiv.org/abs/2311.03356 [1] |
| EVF-SAM (RefCOCO/+/g only) | BEIT-3-Large 673M + SAM ViT-H; 1.32B total (Table 5) | RefCOCO/+/g only | 82.1 / 83.7 / 80.0 | 75.2 / 78.3 / 70.1 | 76.8 / 77.4 | Table 1, https://arxiv.org/abs/2406.20076 |
| EVF-SAM (extra data) | BEIT-3-Large 673M + SAM | mixed: + Objects365, ADE20K, Pascal-Part, PartImageNet, HumanParsing | 82.4 / 84.2 / 80.2 | 76.5 / 80.0 / 71.9 | 78.2 / 78.3 | Table 1, same |
| Sa2VA-4B | InternVL2 4B + SAM 2 | mixed (image/video QA and seg., incl. RefCOCO/+/g) | 80.4 / – / – | 74.3 / – / – | 76.7 / – | Table 6, https://arxiv.org/abs/2501.04001 [2] |
| Sa2VA-8B | InternVL2 8B + SAM 2 | same | 81.9 / – / – | 76.5 / – / – | 78.9 / – | Table 6, same [2] |
| Sa2VA-26B | InternVL2 26B + SAM 2 | same | 82.5 / – / – | 78.8 / – / – | 79.7 / – | Table 6, same [2] |
| Qwen3-VL-Seg | Qwen3-VL-4B + 17M decoder | RefCOCO series; a later stage adds LVIS, COCO, SA1B-ORS [3] | 82.3 / 83.7 / 79.1 | 76.2 / 80.2 / 70.8 | 78.2 / 78.1 | Table 1, https://arxiv.org/abs/2605.07141 |
| SAM 3 Agent | Qwen2.5-VL 7B + SAM 3 | zero-shot [4] | 59.4 / 64.3 / 55.0 | 51.4 / 57.0 / 44.9 | 57.2 / 58.8 | Table 42, https://arxiv.org/abs/2511.16719; repeated in Table II, https://arxiv.org/abs/2512.24702 |
| SAM 3 Agent | Qwen3-VL 8B Thinking | zero-shot [4] | 68.6 / 72.3 / 63.9 | 59.3 / 64.5 / 55.6 | 66.4 / 66.9 | Table 42, https://arxiv.org/abs/2511.16719 |
| SAM 3 Agent | Qwen2.5-VL 72B | zero-shot [4] | 71.6 / 74.9 / 66.0 | 64.9 / 70.8 / 57.9 | 68.8 / 70.2 | Table 42, same |
| SAM 3 Agent | Qwen3-VL "235" Thinking (as printed) | zero-shot [4] | 73.9 / 77.0 / 69.7 | 66.9 / 70.9 / 62.2 | 72.1 / 72.9 | Table 42, same |
| SAM 3 Agent (best) | Gemini 2.5 Pro | zero-shot [4] | 75.5 / 77.6 / 71.0 | 67.3 / 71.1 / 63.4 | 73.4 / 74.0 | Table 42, same |
| EVOL-SAM3 | Qwen2.5-VL 7B + SAM 3 | zero-shot | 68.7 / 73.7 / 64.4 | 64.4 / 67.8 / 54.0 | 64.7 / 65.5 | Table II, https://arxiv.org/abs/2512.24702 |
| SAM 3 alone, raw expression (oIoU) | SAM 3, no MLLM | zero-shot | 38.77 / 37.43 / 41.80 | 31.62 / 32.44 / 30.70 | 35.04 / 35.81 | Table 1, https://arxiv.org/abs/2605.13122 |

## B. Same metric: mIoU / gIoU (per-sample mean)

| Method | Backbone / MLLM | Training data | RefCOCO val / testA / testB | RefCOCO+ val / testA / testB | RefCOCOg val / test | Source |
|---|---|---|---|---|---|---|
| SAM3-I | SAM 3 + adapters, 1.1B total, no MLLM | HMPL-Instruct; RefCOCO training not stated | 76.3 gIoU, 85.5 P@50, **split not stated** | not reported | not reported | Table 4, https://aclanthology.org/2026.acl-long.1255 [5] |
| SAM 3 Agent, as run by SAM3-I's authors | Qwen3-VL-8B + SAM 3 | zero-shot | 71.1 gIoU, 81.9 P@50, **split not stated** | not reported | not reported | Table 4, same [5] |
| SAM 3 alone, raw expression (mIoU) | SAM 3, no MLLM | zero-shot | 34.80 / 33.36 / 38.91 | 26.83 / 28.30 / 25.56 | 32.14 / 32.08 | Table 1, https://arxiv.org/abs/2605.13122 |

## Notes

1. GLaMM's own Table 4 does not name its metric. EVF-SAM Table 1 and SAM 3 Table 42 reprint the same numbers as cIoU.
2. Sa2VA reports one number per dataset; its appendix calls the image scores "val cIoU". No testA/testB. Newer backbones in its Table 14: InternVL3-14B 83.6 / 79.9 / 83.6, Qwen3-VL-4B 81.7 / 77.4 / 80.0 (RefCOCO / + / g).
3. The paper trains on the RefCOCO series first and on the open-world mix second. Table 1 does not say which stage it scores.
4. "Zero-shot" means no RefCOCO segmentation training. SAM 3's Table 42 caption warns that "nearly all MLLMs were trained on RefCOCO/RefCOCO+/RefCOCOg bbox datasets".
5. SAM3-I cannot go in a cIoU table. Cite its 76.3 only as gIoU with an unstated split.
6. **Trap:** Table 1 of 2605.07141 has a "SAM3" row (75.5 / 77.6 / 71.0, ...). It is identical to the SAM 3 *Agent* + Gemini 2.5 Pro row of SAM 3's Table 42. It is not SAM 3 alone; do not cite it as such.

## SAM3-I: what it does, and how our work differs

- **What is trained:** cascaded bottleneck adapters (S-Adapter for simple referring instructions, C-Adapter for complex ones) in every text-encoder block, the multimodal decoder and the pixel decoder. The SAM 3 backbone stays frozen.
- **Parameters:** "approximately 311.9M (0.3B)" trainable (appendix); 0.8B grows to 1.1B in Table 2.
- **Data:** HMPL-Instruct, built from PACO-LVIS: 44,109 images, 849,792 positive instructions, covering one-to-one, one-to-many and one-to-all targets.
- **Losses:** SAM 3's segmentation loss plus four alignment losses (instruction contrastive, parent-rank concept anchoring, mask-distribution KL, uncertainty-weighted hard-region CE), in a three-stage curriculum.
- **Diagnosis of SAM 3:** none by experiment. It attributes the limit to SAM 3 being "fundamentally designed around atomic concept prompts". We found no probing, internal analysis or presence-score analysis in the text.
- **Objective in isolation:** not tested. Table 5 ablates stages, adapters and the added losses. No run holds data and adapters fixed and changes only "all instances" to "the referred one".
- **Must be conceded:** SAM3-I already shows that a single-pass SAM 3 without an MLLM can learn referring expressions, and its S-Adapter targets "attribute, position, and relation semantics". With the segmentation loss alone, stage 1 reaches 57.6 gIoU on its simple instructions (Table 5). Do not claim to be first at this.
- **Safe difference:** we ask why SAM 3 fails, isolate the training objective as the variable, and use about 0.5M trainable parameters (project figure) against 311.9M.

## SAM 3's own statement that referring expressions are out of scope

Model card, SAM 3 paper, appendix I.2, row "Out-of-scope use cases" (https://arxiv.org/abs/2511.16719):

> "SAM 3 does not support complex text queries or queries including referring expressions."

Limitations section (appendix B) of the same paper:

> "SAM 3 is constrained to simple noun phrase prompts and does not support multi-attribute queries beyond one or two attributes or longer phrases including referring expressions."

The Hugging Face model card is access-gated and was not readable, so cite the paper's model card.

## Prior observations that overlap with ours

**2605.13122 (`earlysem`), appendix A4.** It already states both symptoms, so credit it:

> "First, SAM 3 often fails to predict the presence of the target object conditioned on the referring expression, resulting in a low recall rate. Second, even when the target object is successfully detected, the model tends to segment all instances belonging to the same semantic category, without adhering to instance-level constraints such as spatial relations specified in the referring expression."

It supports this with zero-shot scores and example images. Its own method uses image-editing models; it does not repair SAM 3 or trace the cause inside it.

**2611.25747 (`pcm`), abstract and Sec. 3.3.** It already shows that a low presence score hides usable evidence:

> "Its semantic path responds to many of these concepts, yet a low image-level presence score can block every detection of its instance path."

It calls this the "presence veto" and shows that setting presence to one, "and changing nothing else", restores much of the evidence. Its prompts are short noun phrases for concepts such as "camouflaged object" or "edges", not referring expressions, and it does not study choosing one instance among several. Its fix trains copies of SAM 3 modules.

**What remains ours to claim (if our experiments support it):** the information about *which* instance is present inside SAM 3, and the training objective is what keeps it from being used.
