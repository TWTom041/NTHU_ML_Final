# New since October 2026

## eSAM (`esam`): closest overlap, must be cited

Wang, Zhou, Hu, Liu, Ding (Fudan / SUFE), *eSAM: Editing SAM3 Attention for Training-Free Referring Segmentation*, NeurIPS 2026 poster. https://openreview.net/forum?id=If1BheAYFE, code https://github.com/FudanCVL/eSAM

**Update, Dec 31: the PDF has been read in full** (authors' copy, not in this repo). It replaces everything below that is marked unread or third-party.
- Cause (Sec. 3.1.2, Fig. 2): start-token attention 54.8% on average over 500 RefCOCO val samples, 38-68% per layer; 44.8% on RefCOCOg val (App. A).
- Evidence is attention mass plus the effect of the edit. No probe of instance identity, no same-category analysis, no relation-type breakdown, no training or training-objective analysis.
- Their Table 4: boosting content tokens alone 53.55 oIoU, with sink suppression 53.62. This is not evidence against the sink: boosting content tokens also lowers the start token's share, through the softmax (their Eq. 8). Do not use it as a challenge.
- alpha 5, beta 10, gamma 0.5, delta 0.3, layer L1, all chosen on RefCOCO val (Sec. 4.7).
- Table 1, oIoU, RefCOCO val/testA/testB, RefCOCO+ val/testA/testB, RefCOCOg val/test. SAM 3: 47.23/48.05/48.75, 37.43/42.17/33.10, 44.43/43.88. eSAM: 53.62/57.94/51.33, 43.15/50.19/36.06, 54.44/54.47. mIoU, eSAM: 58.56/61.48/56.97, 48.16/54.10/41.83, 61.39/61.27.
- How plain SAM 3 is read out (threshold, empty masks) is not stated. Our plain SAM 3 with the best query always returned: cIoU 54.9/59.0/52.1, 43.1/49.8/36.6, 55.5/54.4. This is level with eSAM's published numbers; being tested under matched readouts (`results/attention_sink.md`).

Earlier notes, written before the PDF was available. **The PDF was NOT read.** OpenReview answers with a human-verification page, and no copy was found on arXiv or in the NeurIPS proceedings. A person can open the forum link in a browser. No section, table or figure numbers can be given until then. Source labels used below:
- **[A]** official abstract (NeurIPS poster page, OpenReview record)
- **[R]** authors' public rebuttal comments, only 3 of them seen: "aMwj (3/4)", "KZVW (1/3)", "k4r3 (3/3)"
- **[C]** released code, read in full
- **[3rd]** AI-written third-party summaries (scime atlas, lacuna). Leads only; **do not cite numbers from these**.

**1. Why SAM 3 fails, according to them.** An attention sink. [A]: "We trace this gap to an attention sink in its multimodal fusion encoder, where the start-of-text token absorbs a substantial portion of each image patch's cross-attention mass, limiting the influence of content tokens." An earlier abstract (paperswithcode.co copy) gives 54.8% on average. Evidence seen: attention mass, plus interventions (editing attention improves the score) [A, R]. The KZVW rebuttal also announces "causal analyses", in a part we could not read. No probe, and no distinction between *which instance is encoded* and *which is chosen*, appears in the sources we read; **this does not show the paper lacks them**.

**2. Method [C].** Frozen SAM 3, one edit in the second fusion-encoder layer (index 1), image-to-text cross-attention.
- Attention logits: -10h for the start token, +5h for the content tokens. Values: x0.7 and x1.5.
- h is a 72x72 heatmap from **CLIPSeg**, a second model given the same expression. No LLM.
- The top-scoring mask above confidence 0.15 is returned. If none, it retries with the first noun (spaCy), so one or two text passes.
- Hyperparameters were chosen on RefCOCO val [3rd].
- Latency 0.146 s to 0.170 s per image; CLIPSeg adds 0.15B parameters [R].

**3. Numbers (oIoU = cIoU).**

| Split | SAM 3, their run | eSAM | eSAM without CLIPSeg | Source |
|---|---|---|---|---|
| RefCOCO val | 47.23 | 53.62 | 51.95 | [R] |
| RefCOCOg (split not named in the comment) | 44.43 | 54.44 | – | [R] |
| RefCOCO testA/testB, RefCOCO+, other RefCOCOg split | not obtained | not obtained | – | needs the PDF |

- mIoU on RefCOCO val: 58.56 for eSAM [3rd].
- EVOL-SAM3 plus eSAM on RefCOCO val: 68.7 to 69.4 oIoU [R].
- **Their plain SAM 3 protocol is not stated in what we read**, and the released code has no plain-SAM 3 mode. 2605.13122 reports 38.77 oIoU for plain SAM 3 on the same split, so protocols clearly differ between papers.
- **Not comparable to our best-query numbers:** eSAM can return an empty mask, our best-query protocol cannot. A fair comparison means running eSAM ourselves, scored both ways.

**4. Subsets and training.** Spatial, ordinal or relative subsets: not found in the sources read. Third-party pages mention multi-target and negation subsets of gRefCOCO only. Training or training-objective analysis: not found; the method is training-free. "All instances" training: not found. All three need checking in the PDF.

**5. Dates.** Submitted 2026-04-22; accepted 2026-09-24; OpenReview record public since 2026-11-18; poster 2026-12-08. The NeurIPS page metadata says 2026-09-25. GitHub repository created 2026-11-03, but its only commit ("code release") is dated 2026-12-30. No arXiv version found. Our experiments (Oct 19-26) are unpublished, so eSAM is prior work for this paper.

**6. Can we run it?** Probably, not tested.
- **Licence: none in the repository**, so there is no explicit permission to reuse the code. Do not copy it into ours or redistribute it. The edit is small enough to reimplement from the README's description; say so in the paper.
- Needs plain `sam3.pt`, `CIDAS/clipseg-rd64-refined` (603 MB per weight file) and spaCy `en_core_web_sm`. Input is one image and one expression.
- It pins SAM 3 commit 2ec3c07. `model/encoder.py` differs from 7f473cf only in lint comments and line wrapping, so the hook should fit our version.
- It requires BF16. Our V100s run FP16 autocast, so change the autocast dtype; `evaluate.py` otherwise refuses GPUs without BF16 support.
- Steps: (a) CLIPSeg logits for (image, expression), sigmoid, min-max scale, bilinear resize to 72x72; (b) pre-hook on `transformer.encoder.layers[1].cross_attn_image` adding the bias to `attn_mask` and scaling `value`, start token at index 0, content tokens after it; (c) normal text-prompt inference; (d) score twice: best query without threshold (our protocol), and threshold 0.15 with the noun retry (theirs).

**What remains ours (conservative).** We measure, on the same expressions, how often the intended instance can be read from SAM 3's frozen decoder queries and how often SAM 3's own score picks it. We compare training objectives with parameters, images and steps held fixed, and find that counting one correct answer helps while counting all instances does not. We report where this works and where it does not (order and direction versus nearness), which we have not found in eSAM's accessible text.

`earlysem` (2605.13122) does not state its SAM 3 read-out either: checked in the full text (Sec. 4, App. A4, Tables 1, A3, A4) on Dec 31.

**What we must concede.** eSAM already argues that SAM 3 has unused referring ability, places the bottleneck in the fusion encoder, and recovers part of it with no training at all. Its explanation (attention sink) competes with ours (training objective); we have not tested one against the other.

## Sweep of Oct 20 - Dec 31, 2026

Sources: arXiv API by date and keyword, GitHub, Hugging Face, web search. arXiv PDFs were opened unless marked. OpenReview is behind a human check, so **ICLR 2027 submissions were not searched**.

**Verdict.** In the sources we could read, nobody makes our exact claim (referent readable from SAM 3's decoder queries more often than its score selects it, and a fixed-budget comparison showing that the single-answer objective, not more training, fixes it). The broader statement "SAM 3 has unused referring ability, reached through the fusion encoder" is **no longer new**: eSAM has it. This holds only until someone reads the eSAM PDF.

### SAM 3 itself
- No official checkpoint newer than SAM 3.1 (`facebook/sam3.1`, 2026-03-27, video tracking).
- `facebookresearch/sam3` has 10 commits after 7f473cf: type-check cleanups, plus EDT, NMS and focal-loss kernel fixes. In the Agent, encoder and decoder files the changes are lint comments only.
- If our focal-loss run uses their Triton focal loss, note that commit 1b68f15 (2026-12-15) fixes NaN gradients "for gamma < 1 on saturated logits". It does not concern the usual gamma = 2.

### Numbers, cIoU (%)

| Method | Uses SAM 3? | Setting | RefCOCO val / testA / testB | RefCOCO+ val / testA / testB | RefCOCOg val / test | Source |
|---|---|---|---|---|---|---|
| SAM 3, text query | yes | **500 random items per split**, zero-shot | 42.0 / 42.8 / 44.2 | 33.6 / 37.0 / 32.9 | 40.0 / 39.7 | Table 7, https://arxiv.org/abs/2610.29409 |
| SAM 3 Agent, Gemma-4-31B | yes | same 500 items | 73.2 / 75.6 / 75.0 | 67.2 / 72.0 / 61.9 | 72.1 / 74.7 | Table 7, same |
| SAM 3 Agent, Gemini-3.7-Flash | yes | same 500 items | 73.2 / 76.7 / 75.5 | 68.4 / 72.0 / 68.5 | 76.5 / 76.9 | Table 7, same |
| SCoSeg-4B | yes, + 4B MLLM | trained, full splits | 85.3 / 86.2 / 82.8 | 82.3 / 84.7 / 79.6 | 82.4 / 82.9 | Table 1, https://arxiv.org/abs/2609.08867 (Sep 2026) |
| SPiXSeg | no, InternLM2.5-7B | trained, full splits | 84.5 / 87.1 / 81.3 | 80.5 / 84.9 / 74.2 | 80.6 / 81.9 | Table 1, https://arxiv.org/abs/2611.33842 |
| W2M-8B | no, 8B MLLM | trained, full splits | 82.8 / 84.2 / 80.6 | 77.3 / 81.7 / 72.6 | 80.0 / 80.5 | Table 1, https://arxiv.org/abs/2612.02971 |
| VTU-8B | no, InternVL3-8B | trained, full splits | 87.3 / 88.2 / 86.5 | 83.8 / 87.0 / 81.8 | 84.9 / 84.9 | Table 1, https://arxiv.org/abs/2612.30454 (ICLR 2027 per arXiv comment) |
| GR-SSD | yes, + 8B MLLM | not trained on the full RefCOCO sets | – / 79.7 / – | – / 73.9 / – | – / 74.2 | Table S11, https://arxiv.org/abs/2612.21425 |
| SSP-SAM-336 | no, SAM ViT-H + CLIP, **no LLM** | trained, full splits | 77.12 / 80.04 / 72.41 | 66.03 / 73.45 / 55.29 | 68.25 / 68.08 | Table II, https://arxiv.org/abs/2603.18086 (Mar 2026) |

Same-table gIoU rows (per-sample mean):

| Method | RefCOCO val / testA / testB | RefCOCO+ val / testA / testB | RefCOCOg val / test |
|---|---|---|---|
| SAM 3, text query (500 items) | 38.7 / 40.9 / 40.9 | 32.1 / 35.0 / 28.0 | 40.0 / 38.7 |
| SAM 3 Agent, Gemma-4-31B (500 items) | 74.9 / 75.6 / 76.7 | 69.8 / 72.9 / 67.1 | 75.5 / 76.5 |
| SAM 3 Agent, Gemini-3.7-Flash (500 items) | 75.3 / 76.9 / 76.1 | 71.2 / 74.2 / 71.2 | 78.4 / 77.3 |
| SSP-SAM-336 | 79.37 / 81.95 / 75.52 | 71.15 / 77.01 / 61.78 | 72.29 / 72.41 |

**Fine-tuned SAM 3 without an LLM on full RefCOCO/+/g:** no published per-split cIoU found. SAM3-I reports one RefCOCO gIoU with no split. SSP-SAM is the nearest LLM-free trained reference, but it uses the original SAM.

**Do not use:**
- 2611.06143 (PTQ4SAM3), Table 2: its full-precision SAM 3 baseline is 75.5 / 67.3 / 73.4 **Pr@0.5**. These equal the RefCOCO val, RefCOCO+ val and RefCOCOg val **cIoU** of SAM 3 Agent + Gemini 2.5 Pro in SAM 3's Table 42. The coincidence is unexplained.
- 2610.23279 (Xiaomi-Lens-0), Table 3: repeats the mislabelled "SAM 3" row (75.5 / 77.6 / 71.0), which is the Agent.
- 2604.07916 (Tarot-SAM3): withdrawn on arXiv ("We need to make a huge revision").

### Other overlapping papers

- **2611.11873, *Where Does Proposal Selection Fail?* (`proposalselect`).** Holds proposals fixed (Grounding DINO) and studies which one a frozen MLLM query selects. It finds that "the VLM's image-conditioned query encodes the referent's location" and that "the remaining errors are rankings among a few top candidates". Supervising with every valid proposal box, instead of one positive, helps; we read this as duplicate boxes on the referent, like our set P, not all instances of the category. *Overlap:* separates finding from choosing, with linear probes, on RefCOCO/+/g and Ref-L4. *Ours:* the gap inside a segmenter with no MLLM, and the objective comparison. *Concede:* selection as a separate failure is not a new idea; cite it.
- **2611.27142, *How Does SAM-3 Adapt?* (`sam3adapt`).** Compares LoRA variants and full fine-tuning on medical, remote-sensing and material data; compact adapters often match full fine-tuning. *Overlap:* small adapters suffice for SAM 3. *Ours:* referring expressions, component-wise budgets, objective. *Concede:* parameter efficiency alone is not a contribution.
- **2611.25747 (`pcm`).** Already covered below: the presence score hides evidence. Noun phrases only.
- **2605.26102, InstructSAM (May 2026).** Feeds MLLM-conditioned queries into SAM 3's detector; it reports gRefCOCO, not RefCOCO/+/g per split. No diagnosis of SAM 3 found.
- **PLG-SAM3, IEEE JSTARS vol. 19, doc 11775755 (2026-11-05).** Remote-sensing referring segmentation, **not RefCOCO**, so it is not in our setting. PDF not opened (IEEE blocks it); an indexed copy of the page says SAM 3 "tends to activate multiple similar instances [...] or completely miss the referred target", the same symptoms as ours. No bib entry, since the authors could not be verified.
- **EviSAM3 (NeurIPS 2026) and RefSAM3-RS (IEEE doc 11782434).** Also trained SAM 3 adaptations for remote-sensing referring. Only the GitHub README and an abstract were seen.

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
