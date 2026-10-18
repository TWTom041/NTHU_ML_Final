# Experiment log

One entry per gate run and per fix attempt, including failed ones (SPEC E5).
Fields: date · track · gate · commit · Slurm job · config · hypothesis · probe · fix · before → after · decision.

---

## 2026-10-19 · Shared · G0 Environment — setup findings

- **Storage.** `/home` (repo) is NFS-shared from art1 and 97% full (14 GB free). Heavy state lives on art2's local disk at `/var/tmp/twtom/ml_final` (venv, uv cache, HF cache, data, checkpoints); see `scripts/env.sh`. All jobs go through `scripts/art2`.
- **Slurm memory.** A job without `--mem` gets the whole node (190 GB) and blocks every other job on art2. `scripts/art2` now always passes `--mem` (default 32G).
- **SAM3 weights.** `facebook/sam3` on Hugging Face is gated and no HF token is configured. Downloaded `sam3.pt` from the ModelScope mirror `facebook/sam3`; sha256 `9999e234…c8c9e` equals the Hugging Face LFS hash. Action for the user: accept the SAM license on Hugging Face.
- **PyTorch.** `torch 2.14.1+cu126`, arch list includes `sm_70`; V100-PCIE-32GB.
- **sam3 packaging** (commit `7f473cf`): imports `pkg_resources` (→ `setuptools<81`), pins `numpy<2` (→ `pyarrow<22`), and has undeclared runtime imports `einops`, `opencv-python-headless`, `psutil`, `scipy`, `hydra-core`. All pinned in `pyproject.toml`.
- **bf16 in the ViT.** `sam3/perflib/fused.py::addmm_act` always runs the ViT MLP's fc1+GELU in bf16 at inference. fp32 inference crashes (`mat1 and mat2 must have the same dtype`), and V100 has no native bf16. `Sam3Runner` replaces `vitdet.Mlp.forward` with the unfused, mathematically identical `fc2(act(fc1(x)))` in the ambient precision. Note for Track B: `addmm_act` also raises when grad is enabled, so the override is required for any fine-tuning through the ViT.
- **NFS staleness.** art2 executed an outdated `__pycache__` `.pyc` after a source edit on art1. `PYTHONDONTWRITEBYTECODE=1` in `scripts/env.sh`.

## 2026-10-19 · Shared · Data D1/D3–D5 — spatial subsets and splits

- Annotations: `jxu124/refcoco`, `jxu124/refcocoplus`, `jxu124/refcocog` (UNC / UMD splits, with COCO segmentation). Split sizes match the standard counts (RefCOCO val/testA/testB 10,834 / 5,657 / 5,095; RefCOCO+ 10,758 / 5,726 / 4,889; RefCOCOg val/test 4,896 / 9,602).
- Lexicon v1 (`data/spatial_lexicon.txt`). Spot check: "tank top" (278 sentences) matched `top` → added an `exclude` list; 58 remaining "tank top" sentences are genuinely spatial.
- Splits by image: eval 6,549 (all val/test images of all three datasets), dev 2,000 (seed 0, from train images), synthetic pool 22,407. Leakage check passes. Counts per relation type: `data/subsets_summary.md`.
- Observation: RefCOCO+ is almost entirely *relative* (750–950 per split) with few absolute/ordinal expressions, consistent with its collection protocol banning location words.

## 2026-10-19 · Shared · G0 Environment — SAM3 fp16 vs fp32 · **PASS**

- Config: `spatial_sam3.experiments.g0_precision`, 50 dev expressions (seed 0), plain SAM3, full sentence as prompt, prediction = top-scoring query. fp16 = `torch.autocast(float16)` over fp32 weights.
- Result (`results/g0_precision.json`):

  | metric | value | expectation |
  |---|---:|---|
  | mean mask IoU fp16 vs fp32 | 0.9995 | ≥ 0.99 |
  | min mask IoU fp16 vs fp32 | 0.983 | |
  | same top query | 100% | |
  | mean abs score diff | 0.0014 | |
  | gIoU vs GT, fp32 / fp16 | 0.6330 / 0.6330 | |
  | median s / expression, fp32 / fp16 | 0.60 / 0.20 | |

- Decision: fp16 autocast is the default for SAM3 inference. Remaining G0 items: Laya Vision fp16 agreement, SAM3 Agent serving, SAM3 fine-tuning memory.

## 2026-10-19 · Track B · B1(a) prompt sensitivity — plain SAM3

- Config: `spatial_sam3.experiments.b1a_prompt_sensitivity`, fp16. Dev images with ≥ 2 non-crowd COCO instances of one category (each ≥ 1% of the image) whose extreme instances are ≥ 15% of the image apart; 200 horizontal + 200 vertical cases (199 / 197 with both extremes detected). Prompts per case: `X`, then left/right (top/bottom) in three phrasings. Instances matched to queries by box IoU ≥ 0.5. Full table: `results/b1a_prompt_sensitivity.md`.
- Hypothesis (user report): spatial words are ignored, so `the tree on the left` returns both trees.
- Result:

  | | `X on the left` | `the X on the left` | `left X` | `X at the top` | `the X at the top` | `top X` |
  |---|---:|---:|---:|---:|---:|---:|
  | chance top-1 | 0.395 | 0.395 | 0.395 | 0.349 | 0.349 | 0.349 |
  | top-1 acc, left/top prompt | 0.608 | 0.568 | 0.472 | 0.431 | 0.386 | 0.401 |
  | top-1 acc, right/bottom prompt | 0.653 | 0.658 | 0.598 | 0.477 | 0.513 | 0.518 |
  | directional gain > 0 | 0.789 | 0.749 | 0.729 | 0.665 | 0.670 | 0.685 |
  | returned @0.5: both | 0.023 | 0.020 | 0.078 | 0.079 | 0.145 | 0.033 |
  | returned @0.5: referent only | 0.427 | 0.437 | 0.324 | 0.282 | 0.254 | 0.162 |
  | returned @0.5: neither | 0.538 | 0.530 | 0.550 | 0.541 | 0.472 | 0.756 |
  | presence, bare → spatial | 0.96 → 0.80 | 0.96 → 0.82 | 0.96 → 0.80 | 0.96 → 0.65 | 0.96 → 0.74 | 0.96 → 0.47 |
  | stage ratio: text tokens | 0.337 | 0.267 | 0.931 | 0.480 | 0.379 | 1.112 |
  | stage ratio: pooled prompt | 0.326 | 0.227 | 0.264 | 0.362 | 0.259 | 0.450 |
  | stage ratio: fused memory | 1.124 | 1.112 | 1.168 | 1.030 | 1.092 | 1.199 |
  | stage ratio: scores | 0.998 | 1.003 | 1.031 | 1.091 | 1.095 | 1.073 |

- Findings:
  1. SAM3 is **not blind** to absolute relations: scores move the right way in 67–79% of cases and top-1 accuracy is 1.2–1.7× chance. Horizontal works better than vertical.
  2. The user-facing failure on these prompts is mostly **returning nothing** (47–76%), not both instances (2–15%): adding a relation lowers the presence score.
  3. The left/right distinction is **not lost at any stage boundary**: it is a third of the "add a relation" change at the text encoder and pooled prompt, and as large as it at fused memory and scores. Evidence against an L1 collapse. Caveat: these are magnitudes, not direction-correctness; (b) probes and (c) patching test the latter.
- Decision: L1 deprioritized, not excluded. Next: B1(b)/(c) at the same boundaries, focused on relative/ordinal expressions (see baseline below).

## 2026-10-19 · Track B · Plain SAM3 baseline on dev, failure buckets

- Config: `spatial_sam3.experiments.baseline_dev`, fp16, all 9,865 dev spatial expressions + 2,000 non-spatial dev expressions; prediction = top-1 query. Full table: `results/baseline_dev.md`.
- Result (gIoU / Acc@0.5; top-1 wrong-instance rate; thresholded "nothing" and "referent + others" rates):

  | dataset | relation | n | gIoU | Acc@0.5 | wrong instance | @0.5 nothing | @0.5 over-select |
  |---|---|---:|---:|---:|---:|---:|---:|
  | refcoco | non-spatial | 449 | 0.596 | 0.657 | 0.114 | 0.448 | 0.131 |
  | refcoco | absolute | 3961 | 0.660 | 0.739 | 0.097 | 0.454 | 0.114 |
  | refcoco | ordinal | 771 | 0.497 | 0.547 | 0.287 | 0.625 | 0.108 |
  | refcoco | relative | 497 | 0.361 | 0.402 | 0.282 | 0.648 | 0.117 |
  | refcoco+ | non-spatial | 1004 | 0.525 | 0.552 | 0.198 | 0.488 | 0.188 |
  | refcoco+ | relative | 755 | 0.267 | 0.298 | 0.416 | 0.690 | 0.172 |
  | refcocog | non-spatial | 547 | 0.662 | 0.750 | 0.130 | 0.483 | 0.170 |
  | refcocog | absolute | 625 | 0.656 | 0.739 | 0.139 | 0.453 | 0.138 |
  | refcocog | ordinal | 89 | 0.556 | 0.640 | 0.213 | 0.506 | 0.225 |
  | refcocog | relative | 1072 | 0.482 | 0.537 | 0.258 | 0.551 | 0.241 |

- Findings:
  1. **Absolute expressions are not the weak spot** (RefCOCO gIoU 0.660 vs 0.596 non-spatial). **Ordinal and relative are**: gIoU −0.10 to −0.30 vs absolute, driven by picking the wrong instance of the right category (21–42%, 54% on RefCOCO+'s 33 ordinal expressions).
  2. At SAM3's 0.5 threshold, the dominant user-facing outcome is **nothing returned** (45–69%); over-selection (referent + same-category others) is 11–24%.
- Decision: the project's gap is relational/ordinal grounding and score calibration under referring prompts. This is consistent with L3 (independent per-query scoring against one pooled prompt cannot compare objects) and with L4. B1(b)–(d) concentrate on relative/ordinal dev expressions; Track A rules matter mainly for ordinal.
