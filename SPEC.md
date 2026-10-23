# SPEC — Completion Criteria

The project is **complete** when every item marked **[REQ]** holds and is backed by artifacts in this repo.

| Milestone | Date |
|---|---|
| Proposal talk (3 min) | 2026-11-03 |
| Development (~4 weeks of work) | 2026-11-04 → 2026-12-01 |
| Buffer: fix failed gates, iterate | 2026-12-02 → 2026-12-16 |
| Final presentation | 2026-12-17 |
| **Final report and code (completion)** | **2027-01-03** |

Two tracks run in parallel:

- **Track A — Selector**: keep SAM3 frozen; replace SAM3 Agent's MLLM loop with a parser, geometry rules, and a Laya Vision reranker.
- **Track B — Model**: find which SAM3 component loses spatial information, redesign that component, and fine-tune a new model (**SAM3-Sp**).

The headline targets (A1, S1) MAY be met by Track A, Track B, or a combination; the final pipeline is declared in the results table.

## 1. Definitions

- **Spatial expression**: a referring expression containing at least one term from the versioned lexicon `data/spatial_lexicon.txt`, covering three relation types:
  - *Absolute*: left, right, top, bottom, upper, lower, center, middle, …
  - *Ordinal*: first/second/third, leftmost, rightmost, topmost, last, … (including “second from left”)
  - *Relative*: next to, beside, near, behind, in front of, above, below, between, on, under, …
- **Spatial subset**: all expressions in a benchmark split matching the lexicon. Subset sizes per split are reported.
- **Prediction**: a set of zero or more masks. Scoring uses the **union** of the set; an empty set scores IoU 0 against a non-empty ground truth.
- **Metrics** (per expression):
  - **gIoU**: mean per-expression IoU (primary).
  - **cIoU**: cumulative intersection / cumulative union.
  - **Acc@0.5**: fraction of expressions with IoU ≥ 0.5.
- **Diagnostic metrics** (dev only, require GT):
  - **Candidate recall**: fraction of expressions where at least one SAM3 candidate for the parsed target phrase has IoU ≥ 0.5 with GT.
  - **Oracle gIoU**: gIoU when the best candidate is always chosen — the ceiling for any selector.
  - **Selection accuracy**: among expressions with candidate recall, fraction where the selected set scores IoU ≥ 0.5.
  - **Teacher precision**: fraction of SAM3 Agent outputs with IoU ≥ 0.5 vs GT.
  - **Prompt sensitivity**: on images with ≥ 2 instances of the target noun, fraction of opposite-relation prompt pairs (`X on the left` / `X on the right`) whose top-1 output differs.
- **Baselines**:
  - **SAM3**: plain SAM3 on the full prompt; prediction = highest-scoring mask.
  - **SAM3 Agent**: official agent pipeline (`sam3.agent.agent_core`, unchanged); MLLM Qwen3-VL-8B-Thinking at a pinned revision, served by vLLM 0.19.1 — serving setup and settings pinned in `agent_server/serve.sh` and `src/spatial_sam3/agent_runner.py` (amended 2026-10-22: there is no `configs/` directory).
- **Gap closure** on a split:

  $$G = \frac{\text{gIoU}_{\text{ours}} - \text{gIoU}_{\text{SAM3}}}{\text{gIoU}_{\text{Agent}} - \text{gIoU}_{\text{SAM3}}}$$

- **Latency**: end-to-end wall-clock per image–expression (model load excluded, warm cache), median over the same fixed sample of ≥ 200 expressions, on **1 V100**. SAM3 Agent is served with the fastest setup that runs on the hardware (vLLM with prefix caching if it supports sm70, otherwise HF Transformers); the choice is documented.

## 2. Targets

| ID | Requirement |
|---|---|
| **A1 [REQ]** | Gap closure on the RefCOCO, RefCOCO+, and RefCOCOg spatial subsets (each of `val`, `testA`, `testB`; `val`, `test` for RefCOCOg), computed on the fixed Agent sample: **pooled** $G \ge 0.70$ over all 8 splits, AND per split $G \ge 0.70$ wherever the Agent's gain over SAM3 on that split's sample exceeds 0.02; on splits where it does not ($G$ undefined or ill-conditioned), the final pipeline's gIoU must be ≥ the Agent's instead. (Amended 2026-10-22 with the user, after the 8B Agent did not beat SAM3 on RefCOCO val/testB.) |
| **A1b [REQ]** | Absolute floor (added 2026-10-19 after the Agent pilot showed only ≈ +0.035 gIoU over SAM3 with Qwen3-VL-8B-Thinking): the final pipeline's gIoU is ≥ SAM3's + 0.05 on the union of **ordinal and relative** expressions across all RefCOCO/+/g evaluation splits. |
| **A2 [REQ]** | The final pipeline has gIoU strictly above SAM3 on the Ref-L4 spatial subset, the custom set (D2), and the templated geometric test split (D3). |
| **A3 [REQ]** | Per-relation-type breakdown (absolute / ordinal / relative) reported for every method on RefCOCO/+/g. |
| **S1 [REQ]** | Median latency of the final pipeline ≤ 1/5 of SAM3 Agent's on the same sample (≥ 5× faster). |
| **S2 [REQ]** | Latency reported for every method, including plain SAM3, with a per-stage breakdown. |
| **B0 [REQ]** | SAM3-Sp (Track B) has gIoU strictly above SAM3 on every RefCOCO/+/g spatial split, regardless of which pipeline is final. |

Running SAM3 Agent over full splits is infeasible on 2 shared V100s (~41 s of both GPUs per expression), so Agent numbers (and therefore $G$) are computed on a fixed random sample of **200** spatial expressions per split (amended 2026-10-20 from 1,000; decided with the user, ~18 h of GPU). Sample IDs and seed are committed; all methods are evaluated on the identical sample for $G$, and $G$ is reported with a bootstrap 95% interval. Pooled $G$ over all 8 splits is reported alongside the per-split values.

## 3. Method

### 3.1 Track A — Selector

| ID | Requirement |
|---|---|
| **M1 [REQ]** | Expression parser extracting target phrase, relation type, and optional anchor phrase. Parser accuracy measured on ≥ 100 hand-checked dev expressions (amended 2026-10-22 with the user: the 120 gold labels in `data/parser_gold.csv` are written by the assistant and not user-verified; reported as such). |
| **M2 [REQ]** | Geometry-rule selector for absolute and ordinal relations over SAM3 candidate masks. |
| **M3 [REQ]** | **Laya Vision** reranker (`thaitea/laya-vision`): one `noul` question per candidate (“is mask *i* the referent?”); the selected candidate is the **argmax** P(true) (amended 2026-10-22: a dev-tuned threshold was not used — every expression has exactly one referent). Two variants: **LV-zs** (off-the-shelf) and **LV-ft** (fine-tuned with the Laya training objective and temperature calibration on candidate sets from RefCOCO/+/g **train ground truth** in synthetic-pool images — amended: Agent pseudo-labels were dropped after G2 failed, LOG 2026-10-19). |
| **M4 [REQ]** | Hybrid router combining M2 and M3. |
| **M6** | Input-format comparison for the reranker on dev (numbered overlay vs. per-candidate highlight vs. highlight + geometry text). |

Jev (TypeSafe) is excluded: hosted paid API, text-only, not fine-tunable.

### 3.2 Track B — Model (SAM3-Sp)

SAM3's text path (from source, image-model config in `model_builder.py`): a CLIP-style causal text transformer (`text_encoder_ve.py`, 49,408-token BPE, 32-token context) → 6-layer `TransformerEncoderFusion` (`encoder.py`) where image tokens cross-attend to text tokens (`add_pooled_text_to_img_feat=False`) → 6-layer DETR-style decoder with 200 queries, a presence token, and text cross-attention (`decoder.py`) → `DotProductScoring` (`model_misc.py`): each query is scored by a dot product with the **mean-pooled** prompt → mask head (`maskformer_segmentation.py`).

Candidate failure locations:

| Location | Hypothesis |
|---|---|
| **L1 Text encoder** | Spatial words are not encoded distinctly (`tree on the left` ≈ `tree on the right` ≈ `tree`). |
| **L2 Fusion** | Spatial information exists in text tokens but image tokens' cross-attention does not use it. |
| **L3 Decoder + scoring** | Information reaches the decoder but is lost when the prompt is mean-pooled for scoring, or per-query scoring cannot express relations between queries (e.g. “leftmost”, “next to the laptop”). |
| **L4 Objective** | Architecture is capable, but SAM3's exhaustive-instance training objective drives it to return all instances. |

| ID | Requirement |
|---|---|
| **B1 [REQ]** | **Diagnosis study** with these experiments, each run at every stage boundary (text tokens, fused memory, decoder queries, pooled scoring prompt, final scores): |
| | (a) *Prompt sensitivity*: output and per-query score change between `X`, `X on the left`, `X on the right`. |
| | (b) *Counterfactual similarity + linear probes*: feature distance between opposite-relation prompts, and whether relation type (text side) or the referent query (decoder side) is linearly decodable at each stage. |
| | (c) *Activation patching*: patch stage features from the `left` run into the `right` run; measure which stage flips the output. |
| | (d) *Component-isolated fine-tuning*: LoRA with a matched trainable-parameter budget on only L1 / only L2 / only L3, and on all with the objective changed (L4), same data and steps; compare dev gIoU gains. |
| | The diagnosis is **conclusive** when at least two independent experiments (of a–d) point to the same location(s). The conclusion and evidence go into the log and the report. |
| **B2 [REQ]** | **Redesign** of the diagnosed component(s), justified by B1 evidence, starting from the catalog below. Pure fine-tuning without an architectural change counts only if B1 concludes L4. |
| **B3 [REQ]** | **SAM3-Sp** checkpoint: SAM3 fine-tuned on spatial referring data (RefCOCO/+/g train GT in synthetic-pool images, image-disjoint per D4). Vision encoder MAY stay frozen. Amended 2026-10-22: because B1(e) concluded L4 and both redesigns failed B-G2 twice (LOG 2026-10-20/21), SAM3-Sp is the referring-objective fine-tune under B2's L4 clause, without a redesigned component. |
| **B4 [REQ]** | Ablation within Track B: SAM3, SAM3 + fine-tuning only (same data, no redesign), and each redesign — isolates the architectural contribution from the extra data. Amended 2026-10-22: since SAM3-Sp is the fine-tuning-only model (B3), B4 is the control-vs-redesign table (coord, gated/hard bidir, counterfactual and staged variants with zero-ablation) plus the objective ablation B1(e) (referring vs exhaustive, same capacity and data). |

Redesign catalog (starting point):

| Location | Candidate redesigns |
|---|---|
| L1 | Bidirectional attention in the text transformer (`no_causal_mask`) + fine-tune; augment with a stronger language encoder projected to `d_model`; explicit relation/anchor embeddings from the parser |
| L2 | Coordinate-aware fusion (explicit position features in image→text cross-attention); deeper text↔image cross-attention |
| L3 | Token-level scoring (each query attends to text tokens instead of one pooled vector); relational query module: self-attention among decoder queries with explicit box-geometry relative encodings; referring head (softmax over queries) alongside the exhaustive sigmoid head |
| L4 | Referring loss (single-target matching), counterfactual pairs (same image, opposite relation) as hard negatives |

### 3.3 Comparison

| ID | Requirement |
|---|---|
| **M5 [REQ]** | One ablation table, accuracy and latency on all eval sets: SAM3, rules-only, LV-zs, LV-ft, **Laya-text-ft** (text-only Laya fine-tuned on candidate geometry as JSON), Track A hybrid, SAM3 + fine-tuning only, SAM3-Sp, SAM3-Sp + Track A selector (if built), SAM3 Agent. Final pipeline marked. |

## 4. Data

| ID | Requirement |
|---|---|
| **D1 [REQ]** | Scripts that build spatial subsets for RefCOCO/+/g and Ref-L4 from official annotations. |
| **D2 [REQ]** | Custom set: ≥ 50 images, ≥ 100 spatial expressions with masks, focused on multi-instance scenes where SAM3 fails. Amended 2026-10-21 (with the user): expressions are drafted by the assistant on COCO train2014 images used by no RefCOCO/+/g or Ref-L4 split (image id ≡ 0 mod 10), with COCO instance masks as GT, then **verified and corrected by the user** in a local review tool; only user-verified items count. Format, image sources and review status documented. As executed (2026-10-21): the user confirmed in chat that all 211 drafted items are correct (blanket confirmation, no per-item edits); `verified.json` was generated by the assistant from the draft. |
| **D3 [REQ]** | Templated geometric set (amended 2026-10-21 with the user; replaces the Agent-generated set, whose labels were 60% precise — LOG 2026-10-19): expressions generated from COCO instance geometry (absolute, ordinal, relative-to-anchor templates) on COCO train2014 images used by no RefCOCO/+/g, Ref-L4 or D2 split (image id ≢ 0 mod 10), exact COCO masks as GT, split **by image ID** into dev / test with no overlap. No training on it. |
| **D4 [REQ]** | No leakage: images used for any training (RefCOCO/+/g train for Track B and LV-ft) or dev MUST NOT appear in any evaluation split (RefCOCO/+/g val/test of *all three* datasets — they share COCO images —, Ref-L4, custom D2, geosynth D3). A check script asserts this. |
| **D5 [REQ]** | Dev split: image-disjoint held-out RefCOCO-family train images with GT (geosynth-dev is reported for reference only). All tuning, threshold/checkpoint selection, diagnosis experiments, and gate checks use dev only. |
| **D6** | Generation prompts/templates, Agent config, label counts per relation type, and measured teacher precision documented. |

## 5. Development workflow

### 5.1 Gates

Each track proceeds through its gates in order. Each gate has an initial expectation measured on dev. An expectation MAY be revised only with a logged justification (e.g. an oracle ceiling proves it unreachable).

**Shared**

| Gate | Checks | Initial expectation |
|---|---|---|
| **G0 Environment** | SAM3, Laya Vision, SAM3 Agent run on a V100; fp16 vs fp32 compared on 50 dev samples; SAM3 fine-tuning step fits in memory on ≤ 2 V100s | fp16 mask IoU vs fp32 ≥ 0.99 mean; reranker decision agreement ≥ 98% |
| **G2 Teacher** | SAM3 Agent teacher precision on RefCOCO-family dev expressions with GT (amended 2026-10-22: there is no synthetic dev) | ≥ 85% |

**Track A**

| Gate | Checks | Initial expectation |
|---|---|---|
| **A-G1 Candidates** | Parser accuracy; candidate recall; oracle gIoU | Parser ≥ 90%; candidate recall ≥ 90%; oracle gIoU above the gIoU needed for $G = 0.70$ |
| **A-G3 LV-zs** | Zero-shot selection accuracy | Above SAM3 top-score selection and random-candidate selection |
| **A-G4 LV-ft** | Fine-tuned selection accuracy per relation type; dev $G$ for the hybrid | Dev $G \ge 0.70$; no relation type below SAM3 |
| **A-G5 Speed** | Per-stage latency vs SAM3 Agent | ≥ 5× faster |

**Track B**

| Gate | Checks | Initial expectation |
|---|---|---|
| **B-G1 Diagnosis** | B1 experiments a–d | Conclusive (≥ 2 experiments agree) |
| **B-G2 Redesign** | SAM3-Sp vs SAM3 and vs SAM3 + fine-tuning only, dev gIoU per relation type; prompt sensitivity | Beats both overall; prompt sensitivity > SAM3's |
| **B-G3 Speed** | Latency vs SAM3 | Within 1.5× of SAM3 |

Official val/test splits are evaluated only after a gate passes, never used for choosing configs, thresholds, or checkpoints.

### 5.2 When a gate fails

1. **Attribute.** The diagnosis script assigns every failing dev expression to exactly one bucket, in pipeline order:

   | Bucket | Criterion | Track |
   |---|---|---|
   | Parser | Wrong target/anchor phrase or relation type (on hand-checked subset) | A |
   | Candidate recall | No SAM3 candidate with IoU ≥ 0.5 | A |
   | Selection | A correct candidate exists, wrong one(s) selected | A |
   | Threshold | Correct candidate ranked top but rejected/accepted by the cutoff | A |
   | Over-selection | All instances of the noun returned (spatial words ignored) | B |
   | Wrong instance | One instance returned, not the referent | B |
   | Miss | Nothing returned / referent not detected | B |
   | Teacher noise | (training data) Agent label disagrees with GT | A, B |
   | Mask quality | Correct instance, IoU < 0.5 | A, B |

2. **Slice.** Report bucket counts by relation type, number of instances/candidates, mask area, dataset, and expression length.
3. **Inspect.** Render a gallery of ≥ 20 failures from the largest bucket (image, candidates/outputs, GT, query) and write observations.
4. **Probe.** State a hypothesis and run the cheapest experiment that can refute it before building a fix.
5. **Fix and re-run** the failed gate and all earlier gates of that track on dev.
6. **Log** in `experiments/LOG.md`: date, track, gate, git commit, Slurm job ID, config, hypothesis, probe result, fix, before/after metrics, decision.

### 5.3 Symptom → probe → fix catalog (starting point, extended as learned)

| Symptom | Probe | Candidate fixes |
|---|---|---|
| Low candidate recall (A) | Recall with GT noun phrase vs parsed phrase; vs lower SAM3 confidence threshold | Parser fixes; lower threshold / top-k; head-noun fallback; synonym prompts |
| LV fails on small or crowded masks | Accuracy vs mask area; per-candidate crop/highlight vs numbered overlay | Per-candidate highlight with shared-image batching; higher input resolution; crop context |
| LV fails even on trivial left/right | Synthetic diagnostic images (two identical shapes, known positions) | Candidate geometry as text in the state; unfreeze vision tower; more ordinal/absolute data; route to rules |
| Fine-tuned model good on synthetic, poor on RefCOCO dev | Same metric on both; label/expression style comparison | Mix GT-labeled RefCOCO train data; template diversity; regularize/shorter training |
| Errors match teacher mistakes | Teacher precision on the same slice | Filter Agent labels by GT agreement; use GT where available |
| Accuracy flat with more data | Learning curve at 25/50/100% of train | Capacity, input format, or label noise — not more data |
| Threshold errors dominate | Calibration (ECE) and threshold sweep | Refit temperature; per-relation thresholds; top-1 fallback |
| SAM3-Sp still over-selects | Prompt sensitivity and probes on the new model at each stage | Diagnosis was incomplete: re-run B1 on SAM3-Sp; redesign the next location |
| SAM3-Sp ≈ SAM3 + fine-tuning only | B4 ablation per relation type | Redesign not exercised: check gradients/attention into new module; counterfactual pairs; lower LR for pretrained parts |
| SAM3-Sp good on absolute, poor on relative | Bucket by relation type; anchor detected? | Anchor-aware relational module (L3); anchor phrase supervision |
| Out of memory fine-tuning SAM3 | Memory profile per component | Freeze vision encoder; activation checkpointing; LoRA; smaller batch + gradient accumulation; cache frozen image features |
| fp16 divergence / NaN | fp16 vs fp32 on failing samples; loss scale trace | Keep sensitive layers in fp32; fp32 master weights; lower LR |
| Latency misses target | Per-stage profile | Batch candidates; cache image encoding; cap candidates; reduce input resolution |

## 6. Deliverables

| ID | Requirement |
|---|---|
| **P1 [REQ]** | Python package managed with **`uv`** (`pyproject.toml` + committed `uv.lock`), Python 3.12. No conda or bare `pip` steps in setup instructions. |
| **P2 [REQ]** | CLI: given an image path and a prompt, writes the selected mask (PNG) and optionally an overlay; `--method` selects the pipeline (default: final pipeline). Example: `uv run spatial-sam3 segment img.jpg "the tree on the left" -o mask.png`. |
| **P3 [REQ]** | On the motivating example (two trees, `the tree on the left`), the CLI's default method returns only the left tree. |
| **E1 [REQ]** | One command per benchmark that runs all methods and writes a results table (CSV + Markdown) with gIoU, cIoU, Acc@0.5, latency. |
| **E2 [REQ]** | Slurm job wrappers for every GPU job, running via `uv run`, respecting the cluster limit (≤ 2 GPUs on `art2`). Amended 2026-10-22 with the user: `srun` wrappers (`scripts/art2`, `scripts/gpu_slot`, `scripts/agent_job.sh`, `scripts/agent_official.sh`) instead of `sbatch`, because the shared 2-slot GPU gate (flock on art1) and the yield-to-other-users watcher only work for jobs started through them. |
| **E3 [REQ]** | Seeds, checkpoints (LV-ft, SAM3-Sp; or download/regeneration instructions with hashes), and configs committed so results reproduce within ±0.5 gIoU. |
| **E4 [REQ]** | Diagnosis script implementing §5.2 steps 1–3 (buckets, slices, failure gallery) for both tracks. |
| **E5 [REQ]** | `experiments/LOG.md` with an entry for every gate run and every fix attempt, including failed ones. |
| **E6 [REQ]** | B1 diagnosis experiments as reproducible scripts with their figures/tables. |
| **R1 [REQ]** | Conference-style LaTeX report in `report/`, compiled PDF included: problem, both tracks, diagnosis findings, datasets, results, ablations, latency, failure analysis, and development findings from the log. Length (amended 2026-10-22): ≤ 8 pages of body, plus references and a ≤ 2-page appendix. |

## 7. Environment and constraints

- Compute: Slurm partition `gpu`, node `art2`, **≤ 2 V100 GPUs** at any time.
- V100 (sm70): no bf16, no FlashAttention 2/3. Models run in fp16 or fp32; precision changes from upstream defaults (SAM3 notebook autocasts bf16, Laya Vision latency is published in bf16) are documented with their accuracy impact (gate G0). Fine-tuning uses fp16 AMP with loss scaling or fp32.
- SAM3 is 848M parameters; Track B fine-tuning must fit ≤ 2 V100s (frozen vision encoder, LoRA, activation checkpointing as needed).
- `uv` for all environments; Python 3.12 (SAM3 requires ≥ 3.12). PyTorch from the **cu126** index (cu128 wheels drop Volta from PyTorch 2.11), configured as a `uv` index in `pyproject.toml`.
- SAM3 Agent's MLLM server (vLLM or HF Transformers) lives in a separate `uv` project under `agent_server/` to isolate dependency conflicts.
- Images only. Video, size, and depth relations are out of scope.

## 8. Not required

- Beating SAM3 Agent's absolute accuracy.
- A web/Gradio demo.
- Fine-tuning SAM3's vision encoder.
- SAM3-Sp meeting A1/S1 on its own (B0 is its bar).
