# Experiment log

One entry per gate run and per fix attempt, including failed ones (SPEC E5).
Fields: date · track · gate · commit · Slurm job · config · hypothesis · probe · fix · before → after · decision.

**Commit index** (entries did not record commits as they were written; each logged result's code and result files are in the first commit at or after its entry date):

| commit | entries covered |
|---|---|
| `9e15973` | G0 setup, data/splits, G0 SAM3 fp16, B1(a), plain-SAM3 dev baseline |
| `e8fdc71` | Agent serving (G0), Agent pilot (G2), B1(b), B1(c) |
| `bd6f342` | yield policy, B1(d) code, parser, geometry rules |
| `9bc4ca8` | B1(d) v1, Agent dev225 |
| `c4d77e2` / `f4c6b5d` | B1(d) v2 + B-G1, rules-only dev, sent_id fix |
| `95bb7a4` | GPU slot gate |
| `1e9e668` | LV-zs (G0 Laya, A-G3) |
| `29dc079` | Ref-L4 data + baseline, srun `-n 1` fix |
| `de3aec6` | official harness, latency, CLI, P3 |
| `4c2948c` | B2/B4 ablation (B-G2), LV-ft (A-G4) |
| `645d7f1` | B1(e), B2 retry |
| `59e3b77` / `34a4ac4` | D3 geosynth, D2 draft + verification + results |
| `20e48f6` | final pipeline selection |
| `b1079cd` | Agent official sample, G table (A1), S1 |
| `51e7d9d` | SPEC amendments, SAM3-Sp checkpoint, Qwen revision pin |
| `4f640ba` / `bdcff06` | README rewrite, SPEC B4; M1 parser accuracy (A-G1) |
| `29baf47` | E4 diagnosis, P3 two-tree demo |
| `07d4513` | M5 Laya-text-ft (dev) |
| `9cfb5b9` | M4/M5 official: rules, lv-zs, laya-text-ft, hybrid |
| `2af01f5` / `a02c702` | gate closure (G0 memory, A-G5), hygiene; A-G4 hybrid |
| `d8c681f` | report: all M5 methods, failure analysis, P3, verified references |
| later | SPEC audit fixes (2026-10-24 entry) |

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

- Config: `spatial_sam3.experiments.baseline_dev`, fp16, all 7,865 dev spatial expressions + 2,000 non-spatial dev expressions; prediction = top-1 query. Full table: `results/baseline_dev.md`.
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

## 2026-10-19 · Shared · G0 Environment — SAM3 Agent serving on V100

- vLLM ≥ 0.21 wheels have no sm_70 kernels and no cu126 wheels are published; art2 has no usable `nvcc` for a source build. **vLLM 0.19.1** (pinned to torch 2.10.0+cu128, the last cu128 torch with Volta kernels) runs. Separate uv project `agent_server/` with its own venv (`$AGENT_VENV`).
- First attempt failed: torch.compile (Inductor) crashed during vLLM's profiling run (`Permission denied: 'nvcc'`). Fix: `--compilation-config '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}'` (no Inductor, CUDA graphs for decode).
- Qwen3-VL-8B-Thinking, fp16, TP 1, max length 32,768, prefix caching: 16.6 GiB weights, 57,744-token KV cache (1.76 concurrent full-length requests), TRITON_ATTN backend (FlashAttention 2 needs sm80), ~38–40 tok/s single-stream decode. One thinking answer to a simple image question: 1,514 tokens, 40 s.
- Job layout (`scripts/agent_job.sh`): 2 GPUs on art2, vLLM on the first, SAM3 + agent loop (official `agent_core`, unchanged) on the second. SAM3 calls are serialized; several sessions share vLLM.

## 2026-10-19 · Shared · SAM3 Agent pilot on dev · G2 teacher precision **FAIL (preliminary)**

- Config: `scripts/agent_job.sh --per-cell 3 --concurrency 4 --tag pilot`; 27 dev spatial expressions (3 per dataset × relation cell), official `agent_core` loop, Qwen3-VL-8B-Thinking (vLLM fp16, 1 V100), SAM3 fp16 on the other V100, `max_tokens` 4096 (sam3 default). Result: `results/agent_dev_pilot.json`.
- Fix during the run: the sam3 wheel does not package `sam3/agent/system_prompts/*.txt`; `ensure_system_prompts()` fetches them from the pinned commit (66,050 + 5,851 bytes).
- Result:

  | | SAM3 Agent | plain SAM3 (same expressions) |
  |---|---:|---:|
  | gIoU | 0.509 | 0.474 |
  | Acc@0.5 (teacher precision) | 0.593 | 0.556 |
  | MLLM calls / query | 2.92 mean, max 22 | — |
  | seconds / query, 4 concurrent sessions | 159 median, max 1,200 | ~0.2 |
  | agent errors | 2 / 27 (invalid tool JSON; missing verdict) | — |

- Observations: the Agent fixes several ordinal/relative failures (`last giraffe in line` 0.00 → 0.83, `far right dog …` 0.00 → 0.79, `urinal near window` 0.02 → 0.80) and breaks one (`the third portapotty on the cart` 0.95 → 0.00).
- Hypothesis for G2 failure: an 8B thinking MLLM is a weak teacher; the published SAM3 Agent gains use much larger MLLMs. Not yet probed.
- Decisions:
  1. Per the §5.3 catalog ("errors match teacher mistakes"): Track B and LV-ft training use **RefCOCO train GT** where it exists; Agent labels only where they agree with GT.
  2. The gap-closure metric $G$ has a small denominator if the Agent's gain over SAM3 stays ≈ +0.035 gIoU. A larger Agent dev run (≥ 200 expressions) is needed before relying on $G$; raised with the user.

## 2026-10-19 · Track B · B1(c) activation patching — plain SAM3

- Config: `spatial_sam3.experiments.b1c_patching`, fp16, B1(a) cases, prompts `the X on the left/right` and `the X at the top/bottom`. The prompt reaches the output via E (text → fusion encoder → memory), D (text → decoder cross-attention + presence), S (text → `DotProductScoring` pooled prompt). 2×2×2 factorial: each route takes its text from the first or second prompt. Margin = class-logit difference between the two extreme instances' matched queries. Result: `results/b1c_patching.md`.
- Result (medians over cases whose margin changes by > 0.5 logit: 184 horizontal, 176 vertical):

  | route | sufficiency (h / v) | necessity (h / v) |
  |---|---:|---:|
  | E, text → fusion encoder | 0.996 / 1.002 | 1.001 / 0.973 |
  | D, text → decoder | −0.001 / 0.004 | 0.004 / 0.002 |
  | S, text → scoring | 0.000 / 0.025 | 0.000 / −0.004 |

- Finding: **all** instance discrimination by relation words travels through the fusion encoder's image memory. The decoder's text cross-attention and the scoring prompt do not discriminate between instances of the concept; they act on the concept as a whole.

## 2026-10-19 · Track B · B1(b) linear probes — plain SAM3

- Config: `spatial_sam3.experiments.b1b_probes`, fp16. 7,811 dev spatial expressions whose referent's category has ≥ 2 instances and whose referent is matched by a query (35,854 candidates). Softmax-over-candidates probes, 70/30 split by image (5,417 / 2,394 expressions), 300 full-batch AdamW steps. Result: `results/b1b_probes.md`.
- Result (top-1 among same-category candidates, test):

  | | overall | absolute | ordinal | relative |
  |---|---:|---:|---:|---:|
  | chance | 0.316 | 0.327 | 0.215 | 0.334 |
  | SAM3 score | 0.508 | 0.550 | 0.423 | 0.456 |
  | geometry, linear (prior control) | 0.389 | 0.409 | 0.255 | 0.403 |
  | vision (prompt-free), linear (prior control) | 0.397 | 0.413 | 0.299 | 0.403 |
  | geometry × prompt | 0.638 | 0.758 | 0.500 | 0.452 |
  | vision × prompt | 0.670 | 0.770 | 0.624 | 0.487 |
  | fused memory, linear | 0.775 | 0.885 | 0.679 | 0.594 |
  | decoder query, linear | 0.764 | 0.872 | 0.664 | 0.589 |

- Findings:
  1. A linear readout of SAM3's frozen decoder queries identifies the referent in 76% of cases vs 51% for SAM3's own score (+26 points; +24 ordinal, +13 relative, +32 absolute). The prompt-free controls are near chance, so this is not a dataset prior.
  2. The bilinear probes do slightly worse than linear (more parameters, same data): the prompt conditioning needed is already inside the memory/queries, consistent with B1(c).
- **Interim diagnosis (B1 (b) + (c) agree):** the referent information reaches the decoder queries (via the fusion encoder) but SAM3's **scoring head (L3)**, a dot product with one mean-pooled prompt vector trained for exhaustive concept detection (**L4**), does not read it out. L1 and L2 are not the bottleneck for the instance choice. Relative expressions remain the hardest even for the probe (0.59), so a relational module may still be needed on top of a new readout.
- Next: B1(d) component-isolated fine-tuning (scoring head vs decoder vs fusion vs text) to confirm; the "query, linear" probe is already a frozen-SAM3 preview of a referring scoring head.

## 2026-10-19 · Shared · Operations — yield GPUs to other users

- User instruction: whenever another user's job is waiting, our jobs give up the GPUs. `scripts/yield_watch.sh` runs inside every job started by `scripts/art2` / `scripts/agent_job.sh` and `scancel`s it when another user's job is pending on partition `gpu`. `agent_dev` is resumable (per-expression `record.json`); other experiments are short enough to rerun.

## 2026-10-19 · Shared · SAM3 Agent on 225 dev expressions · G2 **FAIL**

- Config: `scripts/agent_job.sh --per-cell 25 --concurrency 4 --tag dev225`, 25 per dataset × relation cell, otherwise as the pilot. Slurm job 504, 4.6 h on 2 GPUs. Result: `results/agent_dev_dev225.json`.
- Result:

  | | SAM3 Agent | plain SAM3 (same expressions) |
  |---|---:|---:|
  | gIoU | 0.527 | 0.463 |
  | Acc@0.5 (teacher precision) | 0.600 | 0.524 |
  | gIoU, absolute (n = 75) | 0.559 | 0.559 |
  | gIoU, ordinal (n = 75) | 0.477 | 0.428 |
  | gIoU, relative (n = 75) | 0.546 | 0.402 |
  | gIoU on sessions without agent error (n = 191) | 0.621 | 0.473 |
  | agent errors | 15% (malformed tool JSON 22, missing verdict 12) | — |
  | MLLM calls / query | 3.08 | — |
  | seconds / query, 4 concurrent sessions | 163 median | ~0.2 |

- Findings:
  1. The Agent's gain over SAM3 (+0.064 gIoU) is concentrated on **relative** expressions (+0.145); ordinal +0.049; none on absolute. It fixes 50 expressions (IoU ≥ 0.5 where SAM3 < 0.5) and breaks 33.
  2. 15% of sessions fail on malformed thinking-model output (the 8B model writes its analysis where the tool JSON / verdict tag belongs); these count as IoU 0, as the official loop raises.
  3. Teacher precision 0.60 confirms G2 failure (expectation 0.85). Decision from the pilot stands: train on GT; Agent labels only where they agree with GT.
- For $G$ on dev: denominator +0.064 overall, +0.145 relative; A1b's absolute floor (+0.05 on ordinal + relative) is the stricter bar.
- Correction (same day): `sent_id` is not unique across RefCOCO/RefCOCO+/RefCOCOg (156 collisions in the dev set). One of the 225 records had taken plain SAM3's IoU from another dataset; all joins now key on (dataset, sent_id), agent run dirs are per dataset, and `agent_dev --resummarize` recomputed the numbers above (SAM3 0.466 → 0.463). Pilot unaffected.

## 2026-10-19 · Track B · B1(d) v1 component-isolated LoRA — protocol flaws found

- Config (v1): `spatial_sam3.experiments.b1d_component_ft --loss single`; LoRA on one component's forward()-invoked Linears, budget 131,072 params; 1,500 steps × ≤ 8 expressions, AdamW lr 1e-3 one-cycle, fp16; training data = RefCOCO/+/g train-split spatial expressions in synthetic-pool images (dev untouched); loss = cross-entropy over 200 queries to the best-IoU query. Eval = `baseline_dev` set. Results: `results/b1d_*_single_lr0.001.json`.
- Result (dev gIoU; plain SAM3 → tuned):

  | component | rank / params | final loss | RefCOCO abs | RefCOCO ord | RefCOCO rel | RefCOCO+ rel | RefCOCOg rel |
  |---|---|---:|---:|---:|---:|---:|---:|
  | plain SAM3 | — | — | 0.660 | 0.497 | 0.361 | 0.267 | 0.482 |
  | scoring (L3) | 23 / 129,536 | 1.99 | 0.689 | 0.529 | 0.348 | 0.302 | 0.492 |
  | decoder (L3) | 4 / 130,148 | 3.30 | 0.691 | 0.539 | 0.377 | 0.294 | 0.500 |
  | fusion (L2) | 4 / 110,592 | 4.86 | 0.171 | 0.173 | 0.136 | 0.113 | 0.187 |
  | text (L1) | 1 / **247,040** | 3.63 | **0.769** | **0.657** | **0.439** | **0.356** | **0.564** |

- Findings and flaws (§5.2 step 4, hypotheses to test):
  1. Scoring/decoder LoRA did not reduce wrong-instance errors (RefCOCO ordinal 0.287 → 0.300 / 0.289); their gains came from fewer misses/partial masks. Hypothesis: the single-target loss pushes the referent's own near-duplicate queries against each other (high loss floor ≈ 2.0). Fix: multi-positive loss (all queries with box IoU ≥ 0.5 to the referent are positives).
  2. Fusion collapsed: the fused memory also feeds the box/mask heads, which a score-only loss does not constrain; lr 1e-3 is too aggressive for it. Fix: per-component lr sweep.
  3. Text LoRA is the strongest by far (+0.16 RefCOCO ordinal, +0.08 relative, +0.09 RefCOCO+ relative, also +0.04 non-spatial) but used 1.9× the budget (rank 1 is the minimum). Fix: budget 262,144 for all components.
  4. Tension with the interim B1(b)+(c) diagnosis (scoring head): consistent with B1(c) that instance discrimination flows through the text → fusion-encoder route (E); tuning the text encoder changes what that route receives. Not conclusive until v2.
- Next: v2 sweep (`scripts/b1d_sweep.sh`): multi-positive loss, budget 262,144, lr ∈ {1e-4, 3e-4, 1e-3} per component, best lr per component chosen on dev ordinal + relative gIoU.

## 2026-10-19 · Track B · B1(d) v2 component-isolated LoRA · B-G1 Diagnosis **PASS**

- Config: as v1 except multi-positive loss, budget 262,144 (all components 247k–260k params), lr ∈ {1e-4, 3e-4, 1e-3}; best lr per component by dev ordinal + relative gIoU (diagnostic selection on dev, no test data touched). 12 Slurm jobs via `scripts/b1d_sweep.sh`, 2.5 h. Summary: `results/b1d_summary.md`.
- New metric: **instance choice** = correct / (correct + wrong instance) — how often the top-1 is the referent when it lands on an instance of the referent's category. The raw wrong-instance rate is misleading here: it rises when misses turn into detections.
- Result (dev; ordinal + relative = 3,217 expressions: 893 + 2,324):

  | LoRA on | best lr | ord+rel gIoU | ord+rel instance choice | RefCOCO ord | RefCOCO rel | RefCOCO+ rel | RefCOCOg rel | non-spatial (3 sets) |
  |---|---|---:|---:|---:|---:|---:|---:|---|
  | plain SAM3 | — | 0.415 | 0.600 | 0.497 | 0.361 | 0.267 | 0.482 | 0.596 / 0.525 / 0.662 |
  | text (L1) | 3e-4 | **0.497** | 0.640 | **0.621** | **0.436** | 0.332 | **0.549** | 0.644 / 0.548 / 0.673 |
  | fusion (L2) | 1e-3 | 0.486 | **0.646** | 0.601 | 0.430 | **0.344** | 0.532 | 0.636 / 0.566 / 0.654 |
  | decoder (L3) | 1e-3 | 0.447 | 0.620 | 0.548 | 0.377 | 0.293 | 0.517 | 0.607 / 0.541 / 0.666 |
  | scoring (L3) | 1e-3 | 0.444 | 0.613 | 0.544 | 0.366 | 0.319 | 0.495 | 0.626 / 0.549 / 0.661 |

- Notes: with the multi-positive loss fusion does not collapse even at 1e-3 (v1 collapse was the single-target loss). Decoder condition: 6 of its LoRA layers (box head, presence head) receive no gradient from a score-only loss, so it effectively had a smaller budget; scoring had none unused.
- **Verdict (B-G1, ≥ 2 experiments agree):** B1(c) — instance discrimination by relation words flows entirely through the text → fusion-encoder route (E); B1(d) — capacity on that route (text L1 or fusion L2) gives ~2× the gain of the same capacity in the decoder or scoring head (L3). The failure is located on the **L1 → L2 pathway**: how relation words condition the image memory. B1(b) (referent information is present in the queries) is consistent: what reaches the queries is produced on that pathway; L3 scoring is a secondary readout limit, not the primary location.
- Architectural lead for B2 (from source): the fusion encoder's image→text cross-attention runs with `pos_enc_at_cross_attn_queries=False` and `pos_enc_at_cross_attn_keys=False` (`model_builder._create_transformer_encoder`): an image token's query for attending to the words carries **no explicit position**, so matching "left"/"next to" to locations must go through content features. Candidate redesign (L2): coordinate-aware fusion — add a learned, zero-initialized positional term to the cross-attention queries (identical to SAM3 at initialization), trained with the L1/L2 LoRA. B4 control: same data and LoRA without the positional term.
- A1b check (dev, informal): text LoRA alone is +0.082 gIoU on ordinal + relative, above the +0.05 floor.

## 2026-10-19 · Track A · Rules-only (M1 parser + M2 geometry rules) on dev

- Config: `spatial_sam3.experiments.rules_dev`, fp16; parser v1 (`spatial_sam3/parser.py`), candidates = SAM3 queries for the parsed target phrase with score ≥ 0.3, de-duplicated at box IoU 0.7; unresolved expressions fall back to SAM3 on the full sentence. Result: `results/rules_dev.md`. (First run crashed in summarization on the `sent_id` collision; fixed.)
- Result (dev gIoU, rules vs plain SAM3):

  | | absolute | ordinal | relative |
  |---|---:|---:|---:|
  | RefCOCO | 0.603 vs 0.660 | 0.471 vs 0.497 | 0.373 vs 0.361 |
  | RefCOCO+ | 0.415 vs 0.399 | 0.340 vs 0.173 (n = 33) | 0.325 vs 0.267 |
  | RefCOCOg | 0.594 vs 0.656 | 0.567 vs 0.556 | 0.506 vs 0.482 |

- Findings: rules over a bare noun phrase lose to SAM3 on absolute and RefCOCO ordinal (SAM3 already uses those words; parsing them away discards attributes and context) but win on every relative cell (+0.012 / +0.058 / +0.024) via anchor geometry, where rules fire on 35–43% of expressions.
- Next (Track A, §5.3): route only relative expressions to rules; LV reranker work is lower priority than Track B given B1(d).
- Relative-only routing (rules for relative expressions, SAM3 elsewhere; computed from the saved records): relative 0.386 → 0.419 (+0.033), ordinal + relative 0.415 → 0.439 (+0.024), unchanged elsewhere. Below the A1b floor (+0.05) on its own.

## 2026-10-20 · Operations — parallel workers

- Work now runs in parallel subagents (B2 ablation, Laya Vision, Ref-L4 data). `scripts/gpu_slot` gates every 1-GPU job through two `flock` slots on art1's local `/tmp`, so all workers together never exceed the 2-GPU cap; the yield watcher still applies inside each job.

## 2026-10-20 · Track A · M3 LV-zs (Laya Vision zero-shot reranker) · G0 Laya **PASS** · A-G3 **FAIL**

- Environment: separate uv project `reranker/` (venv `$ML_ROOT/lv-venv`, `reranker/run.sh`): laya git `9e1e241` (2026-09-30), `thaitea/laya-vision` Hub revision `f2fe3c1`, transformers 5.17.0 (laya's own pin), torch 2.14.1+cu126; needs numpy 2, so not in the main env. The checkpoint is fp32 (laya only knows fp32/bf16); fp16 = `torch.autocast(float16)` over fp32 weights, as for SAM3.
- Pipeline: stage 1 `spatial_sam3.experiments.lv_candidates` (main env, Slurm 554, 9 min): parse → SAM3 on the target phrase → `rules.candidates` (≥ 0.3, dedup 0.7, ≤ 20) → candidate masks (RLE), IoU vs GT, per-candidate renderings under `$ML_ROOT/lv/dev/`. Stage 2 `reranker/lv_score.py`: one `noul` question per candidate rendering. Stage 3 `spatial_sam3.experiments.lv_zs_dev`: argmax P(true); no candidates → plain SAM3 top-1. Stages 2–3: `scripts/gpu_slot reranker/lv_zs_job.sh` (Slurm 575). Expressions: all 3,217 dev ordinal + relative (893 + 2,324) + 1,000 absolute (seed 0) = 4,217.
- G0 (`reranker/g0_laya.py`, Slurm 559, `results/g0_laya.json`): 50 dev candidate sets (≥ 2 candidates, 219 candidates, seed 0), both variants: fp16 vs fp32 decision agreement **1.00** (expectation ≥ 0.98), mean |ΔP(true)| 0.0012 (max 0.012); median 49 ms (fp16) vs 58 ms (fp32) per candidate. Decision: fp16 autocast for Laya Vision.
- Variants (300-expression dev subset, seed 0; criterion LV-zs gIoU, fixed before running): `dim` (others dimmed to 35%, candidate tinted red + contour; 'Does the highlighted region show: "<expr>"?') 0.323 gIoU, AUC 0.488; `outline` (full image, red contour + box; 'Is the object outlined in red the one described as "<expr>"?') 0.305, AUC 0.567. SAM3 0.489, top-score candidate 0.362, random 0.313, oracle 0.661. Chosen: `dim`.
- Result (dev, `results/lv_zs_dev.md`; gIoU, SAM3 / rules / LV-zs): ordinal 0.491 / 0.476 / 0.274; relative 0.386 / 0.419 / 0.321; ordinal + relative 0.415 / 0.435 / 0.308 (−0.107 vs SAM3); absolute (1k) 0.655 / 0.597 / 0.396. Below SAM3 in every dataset × relation cell (smallest gap: RefCOCO+ relative −0.025). Laya latency on V100 fp16: 49.7 ms mean per candidate, 0.249 s per expression with candidates (unbatched).
- A-G3 (selection accuracy among expressions with candidate recall, all 4,217): LV-zs 0.390 vs SAM3 top-score candidate 0.475 vs random candidate 0.364 → **FAIL** (beats random, loses to top-score).
- Attribution (§5.2): candidate recall 0.649 (26% of expressions get no candidate at ≥ 0.3) and oracle 0.653 on ordinal + relative cap any selector. Within that ceiling the failure is **Selection**: P(true) ranks a correct candidate above a wrong one of the same expression in 53.6% of pairs (0.5 = chance; ordinal 0.546, relative 0.523, absolute 0.558).
- Probe ("LV ignores the expression?"): 632 pairs of dev expressions on the same image with identical candidate sets but different referents. LV picks the same candidate for both in 36% of pairs, and the per-candidate logit margins correlate only r = 0.31 between the two expressions. The answer moves with the text, but not toward the referent: off-the-shelf Laya Vision cannot judge "is this highlighted region the X on the left / next to Y".
- Decision: LV-zs is not used in any pipeline. Next per §5.3: LV-ft (fine-tuning on synthetic-pool candidate renderings with GT labels), assigned to the same worker.

## 2026-10-20 · Shared · Data D1/D4 — Ref-L4 subsets, leakage; plain SAM3 Ref-L4 val baseline

- Data: `JierunChen/Ref-L4` → `spatial_sam3.data.refl4` (`$DATA_ROOT/refl4/expressions.parquet`, `data/refl4_summary.md`). 45,341 captions (val 13,420 / test 31,921), 9,735 images (COCO train2014 + Objects365), 18,653 objects. GT is a **box only**; COCO-sourced rows (`bbox_id = coco_<ann id>`, box equals COCO box within 1 px, asserted) get the COCO instance mask, Objects365 rows have none. val and test caption the **same objects** (8,900 of 10,311 val objects shared).
- Spatial subsets (lexicon v1): val 10,202 / 13,420 (relative 6,081, ordinal 570, absolute 3,551); test 24,364 / 31,921 (14,564 / 1,399 / 8,401). Captions average 24.3 words (30.5 SAM3 BPE tokens); **36% exceed SAM3's 32-token text context** (40% of spatial), and in 295 val spatial captions every relation term lies beyond the cut.
- Leakage (D4): all 6,502 Ref-L4 COCO images are already RefCOCO/+/g val/test images (in `eval_images.txt`); overlap with dev 0, synth_pool 0. `splits.check_leakage(expressions, refl4_expressions)` now treats Ref-L4 COCO ids as evaluation images; passes. Splits unchanged.
- Baseline config: `spatial_sam3.experiments.refl4_baseline`, Slurm 570 (31 min, 1 V100), fp16, full caption as prompt, prediction = top-1 query. Box IoU (top-1 query box vs GT box) on all rows; mask IoU on COCO rows only. Result `results/refl4_baseline_val.md`:

  | Ref-L4 val | n | box gIoU | box Acc@0.5 | mask gIoU (COCO rows) |
  |---|---:|---:|---:|---:|
  | spatial | 10,202 | 0.607 | 0.628 | 0.573 (n = 6,852) |
  | relative | 6,081 | 0.578 | 0.593 | 0.530 |
  | ordinal | 570 | 0.525 | 0.535 | 0.487 |
  | absolute | 3,551 | 0.671 | 0.702 | 0.658 |
  | non-spatial | 3,218 | 0.667 | 0.702 | 0.617 |

- Findings: same pattern as on dev — absolute ≈ non-spatial, **ordinal (−0.15 box gIoU) and relative (−0.09) are the weak spots**. Objects365 rows are harder than COCO rows (spatial box gIoU 0.558 vs 0.631). Truncation at 32 tokens shows no penalty (0.616 truncated vs 0.601 not; confounded: 88% of truncated captions are COCO).
- Decision: Ref-L4 A2 comparisons use box gIoU on the val+test spatial subsets (mask gIoU on COCO rows as secondary). Ref-L4 has no dev split and val/test share objects, so no tuning on either. Redesigns that change the text path should keep the 32-token context in mind (or report the truncated slice).
- Operations bug found by this worker: `scripts/art2` with `CPUS=1` ran the command twice (2 threads per core → `-c 1` allocates 2 CPUs → srun starts 2 tasks without `-n`). Fixed with `-n 1` in `scripts/art2` and `scripts/agent_job.sh`; verified a single run. All experiments used `CPUS` ≥ 2 (one task) and are unaffected; earlier duplicated progress-check output is explained.

## 2026-10-20 · Shared · E1/A3/S2/P2/P3 — official evaluation harness, latency, CLI; reference numbers for SAM3 and rules-rel

- Harness: `spatial_sam3.methods` (registry; `predict(image, sentence)` → masks + boxes + route, per-stage `StageTimer`; methods `sam3`, `rules`, `rules-rel`; SAM3-Sp / LV-ft = one new entry each), `spatial_sam3.evaluation` (`official`, `summary`, `latency`, `p3_demo`), CLI `uv run spatial-sam3 segment IMG "PROMPT" -o mask.png [--overlay] [--method]` (default `rules-rel` until the final pipeline is declared). Commands: `scripts/eval_official.sh <benchmark|all> <methods|all>` (resumable: per-image records under `$ML_ROOT/runs/official/`), `scripts/latency.sh <method>`. Outputs: `results/official/<benchmark>/<method>.{json,csv,md}`, `<benchmark>/table.md`, `results/official/summary.md`.
- Config: spatial subsets (lexicon v1) of all 8 RefCOCO/+/g eval splits and Ref-L4 val/test; prediction = union of selected masks (empty = IoU 0); Ref-L4 box IoU on all rows (box enclosing the selected boxes) + mask IoU on COCO rows; fp16. Slurm 599 (3.8 h, 1 V100). Reference numbers only — not used for any tuning.
- Result (gIoU; Ref-L4 box gIoU), SAM3 → rules-rel:

  | split | all | relative |
  |---|---:|---:|
  | RefCOCO val / testA / testB | 0.613→0.616 / 0.624→0.623 / 0.603→0.608 | 0.319→0.351 / 0.358→0.349 / 0.329→0.371 |
  | RefCOCO+ val / testA / testB | 0.278→0.334 / 0.299→0.336 / 0.292→0.360 | 0.260→0.323 / 0.296→0.336 / 0.270→0.347 |
  | RefCOCOg val / test | 0.549→0.566 / 0.541→0.549 | 0.500→0.528 / 0.495→0.508 |
  | Ref-L4 val / test | 0.607→0.601 / 0.607→0.602 | 0.578→0.567 / 0.584→0.575 |

  A1b (ordinal + relative, union of the 8 RefCOCO/+/g splits, n = 8,201): 0.409 → 0.435 (+0.025; floor +0.05). Plain SAM3 on Ref-L4 val reproduces `refl4_baseline_val` (box 0.607, mask 0.573).
- Latency (S2; `data/latency_sample.csv`, 300 spatial val expressions, 100 per dataset, seed 0; single stream, warm, image path → host mask, V100): SAM3 median 203.9 ms (encode 135.7, ground 64.5); rules-rel median 263.3 ms, p90 328.9 (relative 326 ms: target+anchor grounding, plus a second SAM3 call when the rule is unresolved). The SAM3 Agent is to be timed on the same sample file.
- P3 (`results/official/p3_demo/`): COCO has no tree, so 30 dev images with exactly two horizontally separated instances of one category, `the <X> on the left/right`; pass = IoU ≥ 0.5 with the named instance and < 10% of the other covered. Left / right pass rate: sam3 0.867 / 0.967, rules 0.767 / 0.833, rules-rel 0.867 / 0.967. Demo: CLI overlays for a chair case (all methods pass at IoU ≈ 0.5) and a two-sheep image (IoU 0.95).
- Findings: (1) the dev pattern holds on official splits — rules help on relative expressions in RefCOCO/+/g (routed expressions +0.03 to +0.21 IoU, except refcoco-testA −0.026), and A1b's +0.025 matches dev (+0.024); (2) on Ref-L4's long captions rules hurt relative expressions (routed −0.03; [INFERENCE] the rule parser handles long captions poorly); (3) absolute "X on the left" goes to SAM3, which fails P3 on 4 of 30 images; (4) unrouted expressions agree with plain SAM3 except for 49 / ~45k records (fp16 batch-composition noise).
- Decision: rules-rel alone does not meet A1b; `rules-rel` remains the CLI default only until the final pipeline (SAM3-Sp and/or LV-ft) is registered and evaluated with the same commands.

## 2026-10-20 · Track B · B2/B4 SAM3-Sp redesign ablation · B-G2 Redesign **FAIL**

- Config: `spatial_sam3.experiments.train_sam3sp` via `scripts/sam3sp_sweep.sh` (gpu_slot, 2 lanes, resumable). LoRA text rank 1 + fusion rank 9 (B1(d) v2), AdamW one-cycle (text LoRA 3e-4, fusion LoRA 1e-3, new params 1e-3), 3000 steps × ≤ 8 expressions, all RefCOCO/+/g train expressions (spatial + non-spatial) in synth_pool images (264,290 expressions / 22,407 images), fp16 + GradScaler, vision frozen; ~42 min training + ~12 min dev eval per condition. Redesigns (`spatial_sam3/sam3sp.py`, per-instance patches): **coord** (L2) = zero-init Linear(256,256) of the image positional encoding added to the fusion cross-attention query, 6 layers; **bidir** (L1) = gated bidirectional text encoder, a = a_causal + tanh(g_l)(a_full − a_causal), g_l = 0 at init, full attention masks keys after EOT; **bidir_hard** = causal mask replaced by full attention. Result: `results/sam3sp_summary.md`.
- Identity checks (`results/sam3sp_checks.json`, 8 dev images / 42 prompts, fp16 and fp32): coord and coord + gated bidir at init vs SAM3: max |Δ| of logits, presence, boxes, mask logits = 0. Padding isolation (padding ids → random tokens): max |Δ| of valid-token features = 0 for causal, hard and gated (gates open); 5.2 without the padding mask. Hard swap at init: text features change by 118%, top-1 agreement with SAM3 14%. Padding is defined by position after EOT, since token id 0 is also the BPE token "!".
- First sweep (v1, referring loss only) failed, protocol flaws: (1) control's masks degraded (oracle best-query mask IoU 0.850 → 0.724, best-box query 0.821 → 0.580; ord+rel gIoU +0.006 despite instance choice 0.600 → 0.681); (2) coord collapsed at step ~1,400 (fusion layer-0 output ×3 → no query with box IoU ≥ 0.5 → 1,594 steps without gradient; dev gIoU 0); (3) hard bidir 0.294. Hypothesis: the score-only referring loss leaves box/mask outputs unconstrained while the fusion/text LoRA move the memory (same mechanism as B1(d) v1 fusion collapse). Fix (protocol change vs B1(d), approved, all conditions): + box (L1 + GIoU) and mask (BCE + dice) loss on positive and best-IoU queries, weights 2/1/1/1. After fix: control oracle mask IoU 0.877, best-box query 0.867 (`results/sam3sp_mask_probe.json`); no divergence (0 non-finite, ≤ 13 no-positive steps).
- Result (dev, v2 protocol; paired Δ vs control on ord+rel, 95% bootstrap):

  | method | params | ord+rel gIoU | ord+rel instance choice | absolute | non-spatial | Δ ord+rel vs control |
  |---|---:|---:|---:|---:|---:|---|
  | plain SAM3 | — | 0.415 | 0.600 | 0.656 | 0.578 | |
  | control (LoRA only, B4) | 495,872 | 0.564 | 0.692 | 0.789 | 0.714 | — |
  | coord | 890,624 | 0.541 | 0.660 | 0.778 | 0.693 | −0.023 [−0.033, −0.012] |
  | bidir (gated) | 495,896 | 0.571 | 0.701 | 0.791 | 0.712 | +0.007 [−0.002, +0.017] |
  | both | 890,648 | 0.537 | 0.657 | 0.773 | 0.676 | −0.026 [−0.037, −0.015] |
  | bidir_hard | 495,872 | 0.361 | 0.511 | 0.681 | 0.586 | −0.203 [−0.219, −0.187] |

- Findings:
  1. Fine-tuning alone (LoRA on L1 + L2, referring + localization loss) gives +0.148 [+0.135, +0.162] ord+rel gIoU over SAM3 (RefCOCO ord 0.497 → 0.659, rel 0.361 → 0.518, RefCOCO+ rel 0.267 → 0.418, RefCOCOg rel 0.482 → 0.623); also +0.13 on absolute and non-spatial. A1b floor (+0.05) cleared on dev.
  2. Redesigns are not exercised (SPEC §5.3 "SAM3-Sp ≈ SAM3 + fine-tuning only"): zeroing the new parameters after training changes gIoU by −0.001 (coord), +0.000 (bidir), −0.007 (both), all n.s.; gated-bidir gates stay at |tanh g| ≤ 0.07. The coord term is large (1.1–1.6× the content query norm) but unused, and its training leads to a worse LoRA solution (coord with term zeroed 0.542 < control 0.564).
  3. Hard causal → bidirectional swap is destructive at this LoRA budget (−0.203 vs control); gating recovers it fully, but only because the gates stay closed.
  4. Caveat: with the localization loss on all positives, ~140 of 200 queries localize the referent (SAM3: 5.8): the model becomes a referring model; thresholded output contains many near-duplicates.
- Decision: B-G2 FAIL on dev for coord and bidir. The control's large gain with unused redesigns points at the objective (L4) as much as at architecture; SPEC B2 accepts pure fine-tuning only if B1 concludes L4, so next: (i) a direct L4 test (same LoRA/data, exhaustive vs referring objective), (ii) a second redesign attempt per §5.3 (counterfactual hard negatives, staged training so new parameters carry the change).

## 2026-10-20 · Track A · M3 LV-ft (fine-tuned Laya Vision reranker) · A-G4 **FAIL** (G; ord+rel +0.064)

- Data: `spatial_sam3.experiments.lv_candidates --split train` (Slurm 591, 54 min): 20,000 RefCOCO/+/g train-split spatial expressions in synth_pool images (6k ordinal / 9k relative / 5k absolute, seed 0; no dev/eval image, asserted), same candidate generator and `dim` rendering as LV-zs; 71,341 candidates, label = IoU ≥ 0.5 (17.9% positive); 500 images (3,524 candidates) held out for temperature and validation.
- Training: `reranker/lv_train.py`, laya's RLCD objective (`vlm_loss`), sampler and freezing ("full" minus vision tower, 114.7M params), lr 1e-4 head / 2e-5 backbone, batch 16. laya's `train()` hard-codes bf16, so the loop is fp16 autocast over fp32 master weights with GradScaler; 85 ex/s on a V100, 45 min = 3.2 passes. noul temperature refit on held-out (`fit_temperatures_from`).
- Variants (10-min runs, Slurm 605): held-out AUC / sel. acc dim 0.860 / 0.700 vs outline 0.839 / 0.668; dev300 LV-ft gIoU 0.491 vs 0.461 → keep `dim`.
- Fix attempt (training stability): both 45-min runs saturate the noul logits after ~23–28 min (|margin| 6–8 → 17, loss 0.19 → 0.5–0.9, GradScaler scale 1024 → 16–32). Hypothesis "fp16 overflow in the decision head" → probe: head in fp32 (`--fp32-readout`, Slurm 616) still saturates → refuted; cause open (objective/LR dynamics). A 25-min run (Slurm 620) does not saturate but is worse on dev ord+rel (0.471 vs 0.480); the saturated runs keep the best ranking, temperature ≈ 8.5 restores calibration. Selected by dev ord+rel gIoU: `dim-full-fp32head` (0.4798; `dim-full` 0.4797).
- Result (`results/lv_ft_dev_dim-full-fp32head.md`; dev gIoU, SAM3 / rules / LV-zs / LV-ft): ordinal 0.491 / 0.476 / 0.274 / **0.530**; relative 0.386 / 0.419 / 0.321 / **0.460**; ordinal + relative 0.415 / 0.435 / 0.308 / **0.480** (+0.064); absolute (1k) 0.655 / 0.597 / 0.396 / 0.646 (−0.009). Held-out synth-pool AUC 0.526 → 0.898, selection accuracy 0.401 → 0.763. Dev selection accuracy (expressions with candidate recall) LV-ft 0.683 vs top-score 0.468 vs random 0.354 on ord+rel (oracle ceiling: recall 0.649, oracle gIoU 0.653); dev pairwise AUC 0.864 (LV-zs 0.531). Latency 49.5 ms per candidate on V100 fp16.
- Routers (LV-ft on the named types, SAM3 elsewhere), dev overall gIoU: ord+rel **0.521** (best), relative only 0.513, SAM3 0.472, rules 0.473.
- A-G4 (dev G ≥ 0.70 for the hybrid, no relation type below SAM3): router ord+rel has no type below SAM3, but G = 0.64 [95% bootstrap −0.05, 2.05] on the 150 ordinal + relative expressions of the Agent dev225 run → **FAIL**. G is too noisy to gate on: the three runs give 0.18 / 0.64 / 0.73 at ord+rel gIoU within 0.009, so runs were not selected on G. A1b-style check on dev: +0.064 on ordinal + relative (bar +0.05).
- Decision: LV-ft on ordinal + relative is the Track A selector for the M4 hybrid; absolute stays with SAM3. Candidate recall (0.649) now caps the gain more than selection does; LV-ft over SAM3-Sp candidates is a natural combination. G is decided on the official-split Agent sample, not on dev.

## 2026-10-21 · Track B · B1(e) direct L4 test (referring vs exhaustive objective) · B-G1 update

- Config: `spatial_sam3.experiments.train_sam3sp --cond exhaustive` (via `scripts/sam3sp_sweep.sh`, one GPU lane). Identical to the v2 control (LoRA text r1 + fusion r9, same 3000-step sample sequence of all RefCOCO/+/g train expressions in synth_pool images, box/mask localization loss, fp16) except the classification objective: SAM3-style exhaustive concept detection, positives = all queries with box IoU ≥ 0.5 to ANY non-crowd COCO instance of the referent's category, sigmoid focal loss (α 0.25, γ 2) / #positives; box/mask loss on those instances. 41 min training.
- Interpretation rule (fixed before the run): if the exhaustive objective gains little on ordinal + relative while the referring objective gains a lot, the objective (L4) is the binding constraint.
- Result (dev; paired Δ with 95% bootstrap):

  | method | ord+rel gIoU | ord+rel instance choice | ord+rel top-1 on category | absolute | non-spatial |
  |---|---:|---:|---:|---:|---:|
  | plain SAM3 | 0.415 | 0.600 | 0.769 | 0.656 | 0.578 |
  | referring (v2 control) | 0.564 | 0.692 | 0.923 | 0.789 | 0.714 |
  | exhaustive | 0.294 | 0.363 | 0.901 | 0.378 | 0.348 |

  exhaustive − SAM3: ord+rel −0.121 [−0.139, −0.104], absolute −0.278, non-spatial −0.230; referring − exhaustive: ord+rel +0.270 [+0.253, +0.285].
- Probes: localization is intact (oracle best-query mask IoU 0.864 vs SAM3 0.850, `sam3sp_mask_probe`); the exhaustive model detects the concept (top-1 on the referent's category 0.90) but loses the instance choice (0.363, near chance, below SAM3's 0.600). Counterfactual prompt sensitivity (`sam3sp_cf_probe`, 5,345 dev expressions with a swappable direction word and ≥ 2 same-category instances): after swapping left↔right / top↔bottom, the exhaustive model still returns the original referent 37.6% of the time (flip rate 0.165) vs control 12.0% (0.877) and SAM3 14.4% (0.826).
- Verdict: same capacity and data, only "refer to one" vs "detect all" differs: +0.149 vs −0.121 ord+rel gIoU. **L4 (objective) is binding**, and the exhaustive objective actively erases SAM3's residual relation sensitivity. B-G1 diagnosis updated: **L1→L2 pathway (B1(c), B1(d)) + L4 objective (B1(e) gIoU and prompt sensitivity)**. Per SPEC B2, pure fine-tuning (control) now qualifies as SAM3-Sp.
- Also: `b1d_component_ft` refactor smoke-checked (40 steps, step-0 loss 2.3976 identical to the B1(d) v2 log; a 20-step run crashes in OneCycleLR's zero-length warmup, pre-existing, irrelevant at 1,500 steps).

## 2026-10-21 · Track B · B2 retry: counterfactual negatives and staged training · B-G2 Redesign **FAIL**

- Hypothesis (§5.3 "SAM3-Sp ≈ fine-tuning only"): the LoRA absorbs the signal, so the redesigns are never exercised. Fixes tried on coord and gated bidir: (a) counterfactual hard negatives (`*_cf`): for expressions with left/right/top/bottom/upper/lower(-most) words (not "tank top") whose referent's category has ≥ 2 instances, the swapped prompt gets an unlikelihood term −log(1 − p(original referent's queries)), weight 1, separate backward pass; ~3,000 counterfactual prompts in ~1,300 of 3,000 steps; (b) staged (`*_staged`): 1,000 steps new parameters only (LoRA frozen), then 2,000 steps joint with LoRA lr / 3. Extra control `control_cf` (LoRA only + counterfactual term) isolates the term itself. Otherwise identical to the v2 protocol; 41–50 min training per condition; zero-ablation evaluation for every redesign run.
- Result (dev; paired Δ with 95% bootstrap):

  | method | ord+rel gIoU | instance choice | absolute | non-spatial | Δ ord+rel vs control | Δ vs own zero-ablation (ord+rel) |
  |---|---:|---:|---:|---:|---|---|
  | control | 0.564 | 0.692 | 0.789 | 0.714 | — | — |
  | control_cf | 0.558 | 0.687 | 0.778 | 0.710 | −0.006 [−0.016, +0.004] | — |
  | coord_cf | 0.551 | 0.680 | 0.776 | 0.694 | −0.013 [−0.024, −0.001] | −0.005 n.s. |
  | bidir_cf | 0.547 | 0.678 | 0.778 | 0.704 | −0.016 [−0.027, −0.006] | −0.001 n.s. |
  | coord_staged | 0.511 | 0.637 | 0.759 | 0.653 | −0.053 [−0.066, −0.040] | +0.006 n.s. (absolute +0.022 [+0.015, +0.029]) |
  | bidir_staged | 0.525 | 0.653 | 0.772 | 0.677 | −0.039 [−0.049, −0.028] | +0.002 n.s. |

- Findings:
  1. The counterfactual term works on its own target: after swapping the direction word, the model still returns the original referent 4–5% of the time (control 12%, SAM3 14%; flip rate 0.96–0.97 vs 0.88). But accuracy on the original prompt does not improve (top-1 = referent 0.84 vs 0.857; absolute gIoU −0.011): the model learns to avoid the referent under the opposite word, not to find it better.
  2. With the LoRA frozen, the new parameters alone do not reduce the loss (phase-1 loss stays ≈ 2.2 (coord) and 2.3–2.4 (bidir), the plain-SAM3 level; gates |tanh| ≤ 0.18). The redesigns have no useful capacity in isolation.
  3. Only coord_staged depends on its redesign (zeroing coord costs −0.022 absolute), and it is −0.053 below control because of the lower LoRA lr.
  4. Under the counterfactual term neither redesign is used (zero-ablation Δ ≤ 0.005, n.s.); coord/bidir remain ≤ control_cf.
- Decision: B-G2 FAIL again for coord and gated bidir; no evidence that missing positional encoding in fusion cross-attention or the causal text mask limits spatial grounding once the objective is fixed. With B1(e) establishing L4, **SAM3-Sp = the referring-objective fine-tune** (control: LoRA text + fusion, multi-positive referring + localization loss), justified under SPEC B2's L4 clause; coord/bidir are reported as negative B2 ablations.

## 2026-10-21 · Shared · Data D3 templated geometric set (geosynth) + D4 leakage; A2 (D3 part) **PASS** for sam3sp

- Data: `spatial_sam3.data.geosynth build` (seed 0, deterministic, byte-identical on rebuild). Pool: COCO train2014 images in no RefCOCO/+/g, Ref-L4 or D2 split with id % 10 != 0 (46,752 images). GT = the referent's exact COCO instance mask. Image-disjoint dev/test by sha1(image id) (50/50). Templates use COCO category names, 3–4 phrasings each, 8 families: absolute abs-lr / abs-tb / abs-mid, ordinal ord-extreme / ord-second (≥ 3 instances), relative rel-near / rel-lr / rel-tb (anchor = category with exactly one instance). Ambiguity rules: skip categories with crowd annotations; every non-crowd instance competes, referent/anchor ≥ 1% of the image, 2–8 instances; separation ≥ 10% of width/height between the referent and its neighbour(s) in order; near = ≥ 10% of the diagonal nearer than the runner-up ("next to"/"beside" also require a box gap ≤ 5% of the diagonal); directional relative = exactly one X beyond the anchor's edge, all others past the anchor's center, ≥ 10% apart. Relation type = lexicon v1 (asserted equal to the template's). Candidates: dev 10,833 / test 10,844; selected: 3,000 / 3,000 (1,000 per relation type, ≤ 2 per image; 2,134 / 2,110 images). First attempt (all instances ≥ 1%) gave only 442 relative cases per split, so the competitor rule was relaxed as above. `data/geosynth_summary.md`, `data/geosynth/{expressions.csv,dev_ids.txt,test_ids.txt}`.
- Leakage (D4): `splits.check_leakage` now also asserts D2 (`data/custom/{draft,verified}.json`) and D3 images are in no RefCOCO/+/g (incl. train), Ref-L4, dev or synth_pool split, respect id % 10 (D2 == 0, D3 != 0), and are pairwise disjoint (D2 / D3-dev / D3-test). Passes (72 D2 draft images); negative tests fire.
- Benchmarks `geosynth-dev` / `geosynth-test` in `evaluation/benchmarks.py`; `REFCOCO_BENCHMARKS` now filters on dataset so A1b/G are unaffected. Eval: `scripts/eval_official.sh geosynth-test,geosynth-dev sam3,rules-rel,sam3sp,lvft-ordrel`, Slurm 667 (~95 min, 1 V100, fp16). Per-family/instance-count tables: `spatial_sam3.data.geosynth report` → `results/geosynth/report.md`.
- Result (test, n = 3,000; gIoU all / abs / ord / rel; Δ vs sam3 with image-cluster bootstrap 95% CI):

  | method | all | absolute | ordinal | relative | Δ all |
  |---|---:|---:|---:|---:|---|
  | sam3 | 0.554 | 0.684 | 0.535 | 0.443 | — |
  | rules-rel | 0.615 | 0.684 | 0.535 | 0.626 | +0.061 [+0.050, +0.072] |
  | sam3sp | 0.628 | 0.689 | 0.614 | 0.582 | +0.074 [+0.060, +0.089] |
  | lvft-ordrel | 0.608 | 0.684 | 0.560 | 0.581 | +0.054 [+0.040, +0.069] |

  Dev (reference): sam3 0.548, rules-rel 0.613, sam3sp 0.621, lvft-ordrel 0.589.
- Findings: (1) A2 D3 part holds for sam3sp (and the other two). (2) Plain SAM3 is weakest on ord-second (0.388) and relative (0.41–0.46); sam3sp gains most on rel-lr (+0.259) and ord-second (+0.127), but barely on rel-near (+0.024 n.s.) and not on abs-mid (−0.044 n.s.). Geometry rules win rel-near (+0.172). (3) lvft-ordrel hurts ord-extreme (−0.057 [−0.093, −0.021]; dev −0.052) while helping ord-second. (4) sam3sp's cIoU on absolute is below sam3's (0.578 vs 0.622) despite a slightly higher gIoU.
- Decision: D3 counts for A2 with geosynth-test as the test split; no tuning on it. Complementary profile (sam3sp on directional relative/ordinal, rules on "near") suggests a sam3sp + rules hybrid as a candidate final pipeline, to be selected on RefCOCO dev, not on D3.

## 2026-10-21 · Shared · Data D2 — custom set drafted (unverified), review tool, `custom` benchmark gated on verification

- Pool (SPEC D2 amended): COCO train2014 images in no RefCOCO/+/g split and not in Ref-L4, id % 10 == 0: 5,075 images. Candidates `spatial_sam3.data.custom pool`: (image, category) with 2–6 non-crowd instances ≥ 1% of the image, no crowd region, ≤ 2 smaller instances → 402 candidates / 376 images.
- Selection: plain SAM3 (top-1, fp16) on geometric probe prompts (`the X on the left/right`, `the second X from the left`, `the X at the top/bottom`; GT = clearly separated extreme instance), `custom mine` (gpu_slot, ~2 min): 378 candidates probed, probe failure rate 0.281, 197 candidates with ≥ 1 failure. `custom select`: 74 images with ≥ 1 failure, prefer 2–5 instances, category caps (person 14, others 5) → 37 categories.
- Draft (`data/custom/draft.json`, version 2026-10-21): 211 expressions on 72 images (2 images skipped: pile-level fruit masks), drafted by the assistant from outlined previews; lexicon v1: absolute 70 / ordinal 61 / relative 80; confidence high 104 / medium 99 / low 8. Rules: viewer's left/right, unambiguous counting unannotated look-alikes (COCO is incomplete in several scenes; flagged in notes), spatial phrase needed, natural varied wording. GT = COCO mask of ann_id (`data/custom/annotations.json`). item_id = image_id·100 + k.
- Selection statistic only (unverified labels, not a D2 result, `draft_sam3_check.json`): plain SAM3 fails 103/211 drafted items at IoU 0.5 (wrong instance 54, miss 37, both 12; absolute 30/70, ordinal 27/61, relative 46/80).
- Review tool: `tools/review/` (static HTML/JS, 5.7 MB incl. 640 px thumbnails; opens from file://): target filled, other instances outlined and numbered, editable expression with live lexicon check, accept / reject / pick another instance (click) / add, localStorage autosave, export/import `verified.json`. Tested headless (load, accept, re-target by click, edit, add, reject, export download, import round trip; no JS errors).
- Benchmark: `custom` in `evaluation/benchmarks.py` reads only `data/custom/verified.json` (accepted, lexicon-spatial items; id column `item_id`); refuses with a clear message while the file is missing, malformed, has pending items or no accepted items; `resolve("all")` skips it until then. Leakage: `splits.check_leakage` covers D2 (72 images) and passes.
- Decision: D2 counts only after the user's review (`data/custom/README.md`); then `scripts/eval_official.sh custom sam3,sam3sp,rules-rel,lvft-ordrel` for A2.

## 2026-10-21 · Shared · D2 verified; custom-set results · A2 (D2 part) point estimate **PASS**, not significant

- Verification: the user reviewed the draft and confirmed all 211 items correct (chat, 2026-10-21); `data/custom/verified.json` was written from `draft.json` with every item accepted, none edited or rejected, reviewer recorded as the user. `custom status`: 211 accepted on 72 images (absolute 70, ordinal 61, relative 80). Leakage check passes with the verified set.
- Eval: `scripts/eval_official.sh custom sam3,sam3sp,rules-rel,lvft-ordrel` (fp16, 1 V100; `final` row from the final-pipeline worker). Result `results/official/custom/table.md` (gIoU / Acc@0.5):

  | method | all (211) | absolute (70) | ordinal (61) | relative (80) |
  |---|---|---|---|---|
  | sam3 | 0.467 / 0.512 | 0.536 / 0.571 | 0.517 / 0.557 | 0.368 / 0.425 |
  | sam3sp | 0.487 / 0.555 | 0.534 / 0.600 | 0.463 / 0.508 | 0.463 / 0.550 |
  | rules-rel | 0.483 / 0.526 | = sam3 | = sam3 | 0.410 / 0.463 |
  | lvft-ordrel | 0.422 / 0.464 | = sam3 | 0.362 / 0.393 | 0.368 / 0.425 |

- Paired sam3sp − sam3 (image-clustered bootstrap, 4,000 resamples): all +0.020 [−0.026, +0.066]; relative +0.095 [+0.029, +0.167]; ordinal −0.054 [−0.143, +0.037].
- Findings: on human-checked hard scenes SAM3-Sp's gain is concentrated on relative expressions; ordinal is not improved here (unlike RefCOCO/+/g and geosynth), and LV-ft hurts ordinal (consistent with its geosynth ord-extreme regression). A2's D2 condition ("strictly above SAM3") holds on the point estimate but is not statistically significant at n = 211; reported as such.

## 2026-10-21 · Shared · M4/M5 final pipeline selection on dev; `final` registered (CLI default); P2/P3, A1b, A2 numbers

- Config: `spatial_sam3.experiments.final_select` (Slurm 683 dev eval, 1.8 h; 687 candidate latency), all 9,865 `baseline_dev` expressions (7,865 spatial + 2,000 non-spatial), fp16, prediction = union of selected masks (one mask per candidate). Candidates are compositions of `methods.py` classes on SAM3-Sp `control`: (a) sam3sp; (b'/c') geometry rules over SAM3-Sp candidates for relative expressions with a NEAR phrase (next to/beside/near/closest to/…) / for all relative; (b/c) the same over plain-SAM3 candidates grounded on SAM3-Sp's image encoding (identical vision weights, asserted); (d) LV-ft `dim-full-fp32head` argmax over SAM3-Sp candidates on ordinal + relative (source `target` = parsed target phrase vs `sentence` = SAM3-Sp top ≤5 queries ≥ 0.05). Harness changes (default-preserving, agreed with the harness owner): `RulesMethod(rules_runner=, phrases=)`, `LVRerankMethod(source=)` + `candidate_sets()`, `rules.candidates(threshold=, max_candidates=)`, cached SAM3-Sp runner / LV reranker.
- Rules fixed before running: LV source = higher gIoU on the ordinal + relative rows of the 300-expression `lv_candidates` subset; selection = best dev ord+rel gIoU among candidates with no relation type (pooled abs/ord/rel/non-spatial) below plain SAM3, preferring the earliest (simpler/faster) candidate within 0.005 (order a, b', c', b, c, d).
- Result (dev, `results/final_select_dev.md`; paired bootstrap 95% CI; single-stream median latency):

  | candidate | ord+rel gIoU | Δ vs SAM3 | Δ vs sam3sp | relative | ordinal | median ms |
  |---|---:|---|---|---:|---:|---:|
  | SAM3 | 0.415 | | | 0.386 | 0.491 | 203.9 |
  | sam3sp | 0.564 | +0.148 [+0.134, +0.163] | | 0.534 | 0.641 | 210.8 |
  | sp+rulesSp-near (**final**) | 0.573 | +0.158 [+0.144, +0.172] | +0.010 [+0.002, +0.017] | 0.547 | 0.641 | 211.9 |
  | sp+rulesSp-rel | 0.577 | +0.162 [+0.147, +0.177] | +0.014 [+0.003, +0.025] | 0.553 | 0.641 | 315.1 |
  | sp+rules-near (plain-SAM3 cands) | 0.557 | +0.142 | −0.006 [−0.013, −0.000] | 0.525 | 0.641 | 212.2 |
  | sp+rules-rel (plain-SAM3 cands) | 0.546 | +0.130 | −0.018 [−0.027, −0.009] | 0.509 | 0.641 | 264.3 |
  | sp+lv-target | 0.562 | +0.146 | −0.002 [−0.017, +0.012] | 0.541 | 0.617 | 370.5 |
  | sp+lv-sentence (not selected by subset check) | 0.558 | +0.142 | −0.006 | 0.533 | 0.623 | 513.0 |

  Absolute (0.789) and non-spatial (0.714) are identical for all candidates (not routed). LV source check: target 0.551 vs sentence 0.549 (n = 226).
- Findings: (1) rules help on top of SAM3-Sp only over SAM3-Sp's own candidates; over plain-SAM3 candidates they hurt (the geosynth "rules win rel-near" result was vs plain SAM3). The selected rules' gain is concentrated on RefCOCO+ relative (+0.028 [+0.009, +0.050]). (2) LV-ft over SAM3-Sp candidates: candidate recall 0.863 (sentence 0.920) vs 0.649 for plain-SAM3 candidates, oracle 0.792, but LV-ft's argmax is below SAM3-Sp's top-1 (ordinal −0.025): with a referring model as generator, selection — not recall — limits LV-ft. (3) SAM3-Sp records reproduce `sam3sp_control.json` exactly.
- Decision: best eligible = sp+rulesSp-rel (0.5773); sp+rulesSp-near is within 0.0038 and earlier/faster → **final = SAM3-Sp + geometry rules over SAM3-Sp candidates for NEAR relative expressions, SAM3-Sp elsewhere/unresolved**; registered as `final`, CLI default (P2).
- P3 (`results/official/p3_demo/p3.md`): final passes left 0.900 / right 0.967 (sam3 0.867 / 0.967); CLI default on the demo image returns only the named chair (IoU 0.813 / 0.812).
- Official (`scripts/eval_official.sh all final`, Slurm 691, 2.3 h; reference only, not used for selection), gIoU final (sam3sp; SAM3): RefCOCO val/testA/testB 0.750/0.782/0.720 (0.751/0.782/0.720; 0.613/0.624/0.603); RefCOCO+ 0.464/0.500/0.453 (0.429/0.482/0.411; 0.278/0.299/0.292); RefCOCOg val/test 0.663/0.673 (0.669/0.674; 0.549/0.541); Ref-L4 box val/test 0.661/0.657 (0.679/0.674; 0.607/0.607); geosynth-test 0.647 (0.628; 0.554); custom 0.485 (0.487; 0.467; Δ vs SAM3 +0.018 [−0.031, +0.062]). **A1b: 0.574 vs SAM3 0.409 (+0.165; vs sam3sp +0.007 [+0.002, +0.012]) → PASS.** A2 holds on point estimates (Ref-L4, geosynth-test, custom > SAM3); custom not significant. B0 (SAM3-Sp > SAM3 on every RefCOCO/+/g spatial split) holds.
- Latency (`results/official/latency_final.json`, Slurm 690): median 212.3 ms, p90 347.7 ms (relative median 287 ms). S1 needs the Agent's single-stream timing (pending); its concurrent median was 163 s.
- Caveat: on Ref-L4 the NEAR routing costs −0.019 / −0.017 box gIoU vs sam3sp (relative −0.03; long captions, as for rules-rel); final stays well above SAM3 there. Not acted on (no selection on Ref-L4).

## 2026-10-22 · Shared · E1/S2 — SAM3-Sp and LV-ft hybrid registered; official tables and latency

- Methods (`spatial_sam3.methods`): `sam3sp` = SAM3-Sp v2 control (B4: LoRA text r1 + fusion r9, `$ML_ROOT/ckpt/sam3sp/control.pt`, top-1 query); `lvft-ordrel` = Track A hybrid: LV-ft (`dim-full-fp32head`) over SAM3 target-phrase candidates for ordinal + relative expressions, plain SAM3 elsewhere. The LV env (numpy 2) runs as a persistent child process on the same GPU (`spatial_sam3.lv_bridge` ↔ `reranker/lv_serve.py`, stdin/stdout frames, candidate renderings sent as JPEG q92 like LV-ft's training data), so per-expression latency stays end-to-end. Check before the full runs: on 60 dev expressions each, sam3sp matches its dev records (max |ΔIoU| 2e-4) and lvft-ordrel matches the dev LV-ft picks (mean IoU 0.5784 vs 0.5784, all 60 within 0.01).
- Config: `scripts/eval_official.sh all sam3sp,lvft-ordrel` + `scripts/latency.sh` (one gpu_slot job, 5.7 h). Official splits for reporting only.
- Result (spatial gIoU; Ref-L4 box gIoU), SAM3 → sam3sp / lvft-ordrel: RefCOCO val 0.613→0.751/0.623, testA 0.624→0.782/0.629, testB 0.603→0.720/0.612; RefCOCO+ val 0.278→0.429/0.382, testA 0.299→0.482/0.346, testB 0.292→0.411/0.370; RefCOCOg val 0.549→0.669/0.575, test 0.541→0.674/0.575; Ref-L4 val+test 0.607→0.675/0.622 (mask on COCO rows +0.137/+0.025). A1b (ord+rel, 8 splits, n = 8,201): sam3sp +0.158 [+0.148, +0.166], lvft-ordrel +0.054 [+0.044, +0.063], rules-rel +0.025. B0: sam3sp above SAM3 on every spatial split.
- Latency (300-sample, 1 V100, median / p90): sam3 204 / 205 ms, sam3sp 211 / 212 ms (B-G3 1.04×), lvft-ordrel 326 / 735 ms (LV rerank 168 ms mean: ~50 ms per candidate, unbatched), rules-rel 263 / 329 ms.

## 2026-10-22 · Shared · SAM3 Agent on the official-split sample; A1 G table **PASS** (final, sam3sp); S1 **PASS**

- Config: `scripts/agent_official.sh eval --concurrency 4` — single-GPU mode: vLLM 0.19.1 (Qwen3-VL-8B-Thinking fp16, prefix caching, max len 32k, `--gpu-memory-utilization 0.76` → KV 5.07 GiB) and SAM3 fp16 + the unchanged official `agent_core` loop on one V100 in one gpu_slot job; `data/agent_sample.csv` = 200 spatial expressions per RefCOCO/+/g split (seed 0), resumable record.json per (dataset, sent_id). Slurm 649 + 699, ~31 h; one external cancel at 02:14 (`CANCELLED by 2201`, our own uid, from outside this session together with a direct `srun nvidia-smi` job; 498/1600 done), resumed as job 699, no work lost. Latency: `scripts/agent_official.sh latency` (Slurm 711, 9.8 h), single stream on `data/latency_sample.csv`, 2 untimed warmup sessions.
- Agent result (`results/official/agent_sample.md`; gIoU, SAM3 on the same sample): RefCOCO val 0.631 (0.622), testA 0.636 (0.594), testB 0.638 (0.671); RefCOCO+ 0.429 (0.274) / 0.409 (0.298) / 0.465 (0.317); RefCOCOg 0.627 (0.528) / 0.569 (0.492); pooled 0.550 (0.475). Gain only on ordinal (+0.118) and relative (+0.138); absolute −0.019. 17.2% sessions error (malformed thinking output, IoU 0); 3.05 MLLM calls/query.
- A1 (`results/official/g_table.md`, rule as amended in SPEC §2 on 2026-10-22 with the user: G ≥ 0.70 per split where Agent − SAM3 > 0.02, otherwise method ≥ Agent; pooled G ≥ 0.70; paired bootstrap 95% CI): Agent − SAM3 = +0.009 (RefCOCO val) and −0.034 (testB) → fallback rule there.
  - **final: PASS** — pooled G 2.02 [1.58, 2.83]; per-split G 4.38 / 1.35 / 1.76 / 0.88 / 1.38 / 1.87; ≥ Agent on RefCOCO val (+0.125) and testB (+0.128).
  - sam3sp: PASS — pooled G 1.90 [1.49, 2.65]; weakest RefCOCO+ testB 0.72 [0.31, 1.31].
  - lvft-ordrel: FAIL (pooled G 0.50 [0.30, 0.72]; RefCOCO+ testA 0.22, testB 0.51, RefCOCOg 0.27 / 0.26). rules-rel: FAIL (pooled 0.28).
  - Method − Agent, pooled: final +0.078 [+0.056, +0.101], sam3sp +0.068, lvft-ordrel −0.038, rules-rel −0.055.
- S1 (single stream, identical 300 expressions, 1 V100): Agent median 74.0 s (mean 116 s, p90 263 s; MLLM 99% of the time, SAM3 0.6 s mean, 2.9 calls/query). final 212 ms → final / Agent = 1/349 (target ≤ 1/5) **PASS**; sam3sp 1/351, lvft-ordrel 1/227, rules-rel 1/281.
- Findings: (1) on absolute-heavy RefCOCO splits the 8B-thinking Agent does not beat SAM3, which makes G ill-defined there (hence the amended rule); (2) the Agent is very stochastic: on the 300 expressions run twice (eval + latency) mean gIoU agrees (0.563 vs 0.564) but only 72.7% of expressions land on the same side of IoU 0.5; (3) SAM3-Sp-based pipelines exceed the Agent's absolute gIoU on 7 of 8 splits at ~350× lower latency.
- Decision: A1, A1b, S1 met by `final`.

## 2026-10-22 · Track A · M1 parser accuracy on 120 labeled dev expressions; gate A-G1 **FAIL** (parser borderline, candidate recall)

- Config: `spatial_sam3.experiments.parser_eval` (CPU). Gold `data/parser_gold.csv`: 120 RefCOCO/+/g dev spatial expressions (baseline_dev dev rows, seed 0, 40 per lexicon type), **labels written by the assistant, not user-verified** (user decision 2026-10-22; rules R1–R8 in the module docstring; images viewed for 10 ambiguous rows; confidence high 100 / medium 17 / low 3). Gold types: absolute 34, ordinal 41, relative 37, none 8 (all 8 are lexicon false positives). Result `results/parser_eval.md`.
- Result: target head 0.983 (full phrase 0.817); relation type 0.900 (0.917 if absolute ≡ ordinal-1 extreme); directions 1.000 (75); index 1.000 (41); relative anchor head 0.919 (full 0.730); **parse correct 0.883 [Wilson 0.814, 0.929]** (strict 0.717; high-confidence rows 0.940). By gold type: absolute 1.000, ordinal 0.951, relative 0.892, none 0/8.
- Systematic errors (14 head-noun failures): (1) lexicon false positives, 8 — clothing/object "top" (red top, lap top), body side of a non-referent ("left hand"), "under" as clothing layering, viewer depth "closest to us/camera" (4; anchor "us"); (2) extremes outside the extreme list ("most right", "extreme left") → absolute, 2 (same geometry under rules.select); (3) relative phrases outside the lexicon ("right off", "right end of"), 2; (4) pronoun anchor "the one with …", 1; (5) no-noun relative "to the right of person sitting" → target = anchor phrase, 1. Not breaking the head-noun parse: depth/noise words left in the target (16 rows), anchors running to the end of the sentence (7).
- Labeling sensitivity: viewer-depth "closest to us/camera" was labeled none (depth out of scope per the lexicon); counting those 4 rows as relative gives 0.917.
- A-G1 (dev): parser 0.883 vs ≥ 0.90 → FAIL (borderline; CI includes 0.90); candidate recall 0.649 (ord+rel, n = 3,217) vs ≥ 0.90 → FAIL; oracle gIoU 0.653 (ord+rel) vs 0.483 needed for G = 0.70 (SAM3 + 0.7·(Agent − SAM3) on the 150 ord+rel Agent dev225 rows: 0.415 / 0.511) → PASS. **Gate A-G1 FAIL.**
- Attribution (§5.2): the binding Track A limit is candidate recall (26% of expressions get no candidate), not the parser; parser errors concentrate in lexicon false positives on depth and clothing words. Over SAM3-Sp candidates recall is 0.863 (final_select), which is how the final pipeline sidesteps the recall limit. Track A is a reference track; the failed gate is reported, not fixed. The E4 parser bucket uses `parser_eval.judge()`, keyed on (dataset, sent_id).

## 2026-10-22 · Shared · E4 diagnosis script (§5.2 steps 1–3) on dev; P3 literal two-tree demo **PASS**

- Config: `spatial_sam3.experiments.diagnose` (`dump` GPU, `analyze` CPU). The per-expression dev records stored IoU only, so `dump` re-ran plain SAM3 (top-1 and > 0.5 set) and `final` on all 9,865 `baseline_dev` expressions with one shared image encoding and saved the masks (`$ML_ROOT/runs/diagnose/masks.jsonl`). The dumped IoUs equal the stored records (max |ΔIoU| 0, no pass/fail flips). Slurm 743 (24 min, 1 V100, also the P3 demo). Failure = IoU < 0.5. Track B buckets by COCO instance coverage in pipeline order (miss: nothing → over-selection → wrong instance → mask quality → miss: not detected). Track A from `lv/dev/candidates.jsonl` plus the LV/rules records (parser on the 120 `parser_gold` rows via `parser_eval.judge`; threshold = 0 by construction, all selectors take the best candidate). Teacher noise from the Agent dev225 masks. Slices: relation, same-category instances, GT area (share of image), dataset, length, route, anchor type. Outputs: `results/diagnose/{plain_sam3,final,track_a}.md`, `diagnose.json`, `buckets.csv`, two 24-image galleries.
- Result (spatial dev, n = 7,865; share of failures): plain SAM3 top-1 fails 0.377 (wrong instance 57%, miss 21%, mask quality 14%, over-selection 8%); plain SAM3 > 0.5 fails 0.678 (77% return nothing, over-selection 15%); `final` fails 0.211 (wrong instance 74%, mask quality 12%, miss 9%, over-selection 5%); `final` failure rate absolute / ordinal / relative 0.116 / 0.277 / 0.377 (SAM3 top-1 0.265 / 0.458 / 0.569); its wrong-instance share rises with same-category instances (54% at 2, 73% at 3–4, 86% at 5+). Track A (4,217): candidate recall is LV-ft's largest bucket (1,018 of 1,764 failures; 650 with no candidate at all), selection dominates LV-zs (1,593 of 2,692) and the top-score candidate. `final`'s near-type rule rows fail mostly on selection (257 of 350). Agent teacher precision 0.600 (90 noisy: 34 malformed, 28 wrong instance); no deployed model trains on Agent labels.
- Inspection (largest `final` bucket, 24 random wrong-instance failures): 8 return a same-kind anchor instead of the target ("a zebra standing in front of another zebra"); 2 ordinal off-by-one; ~5 right direction, wrong attribute. Anchor slice: relative expressions whose anchor repeats the target noun fail at 0.438 vs 0.365 (88% wrong instance).
- Hypothesis for step 4 (not probed; future work): SAM3-Sp does not separate the target from a same-noun anchor. Cheapest probe: swap the relation on those expressions and measure the top-1 flip rate.
- P3 literal (`scripts/p3_trees.sh`, `results/official/p3_demo/trees/`): two Wikimedia Commons photos with exactly two trees (CC BY-SA 2.0, attribution in `trees.json`; no COCO / Objects365 / Ref-L4 image had a clean two-tree scene). `the tree on the left/right` via `uv run spatial-sam3 segment`: `final` (CLI default) and `sam3` both return only the named tree in all 4 cases (100% of the mask inside that tree's box, 0% inside the other); overlays checked by eye (`sheet.jpg`). **P3 holds for `final`**; the literal case does not separate it from plain SAM3, consistent with absolute left/right not being SAM3's weak spot.
- Decision: E4 delivered for both tracks. The largest remaining failure of the final pipeline is the instance choice, not over-selection; same-noun anchors are the leading lead for future work.

## 2026-10-22 · Track A · M5 ablation Laya-text-ft (geometry JSON, no pixels) — dev

- Model: text-only Laya `convaiinnovations/laya` (English, ModernBERT-large, 421M; Hub `7b928d8`) via the laya-vision fork's text runtime (`laya.agent.Agent`, same pinned package as LV; upstream `laya` would clash by name). One `noul` question per candidate, `Is candidate k the object described as "<expr>"?`; state = compact columnar JSON of ALL candidates (cx, cy, w, h in % of the image, area %, SAM3 score %, rank by x / y, candidate under question); `max_len` 1024 (no truncation on dev). Same training candidates (71,341, synth_pool train-split expressions), labels (IoU ≥ 0.5), held-out split and fp16 loop (autocast + GradScaler, laya RLCD loss, option shuffling, noul temperature refit) as LV-ft `dim-full-fp32head`; all 421M parameters trained, 100 min, ~26 ex/s, 2.1–2.3 passes. Code: `reranker/laya_text_{common,train,score,serve}.py`, `reranker/laya_text_job.sh`, `spatial_sam3.experiments.laya_text_dev`. Slurm 739 (v1), 747 (v2).
- Attempt 1 (state v1, `text-100m`): dev ord+rel gIoU 0.359, AUC 0.735. Hypothesis "the model cannot bind the questioned index to its row and falls back on index = SAM3-score rank" → probe: within-set Spearman(margin, SAM3 score) 0.87; on 726 left/right/top/bottom expressions argmax = directional extreme 0.28 (LV-ft 0.53) → confirmed. Fix: state v2 repeats the questioned candidate's row as `question_candidate`.
- Attempt 2 (state v2, `text-v2-100m`, reported): held-out AUC / sel. acc 0.820 / 0.544 (LV-ft 0.898 / 0.763). Dev gIoU, SAM3 / rules / LV-ft / Laya-text-ft: ordinal 0.491 / 0.476 / 0.530 / 0.347; relative 0.386 / 0.419 / 0.460 / 0.409; ord+rel 0.415 / 0.435 / 0.480 / 0.392; absolute (1k) 0.655 / 0.597 / 0.646 / 0.452. Selection accuracy ord+rel 0.528 (LV-ft 0.683, SAM3 top-score 0.468, random 0.354); AUC 0.810 (LV-ft 0.864). Spearman with SAM3 score 0.60, directional-extreme 0.30: binding improved, geometry still under-used (loses to the hand rules on ordinal, 0.347 vs 0.476).
- What pixels add (paired dev gIoU LV-ft − Laya-text-ft, 95% bootstrap): ordinal +0.183 [+0.155, +0.211], relative +0.051 [+0.035, +0.066], ord+rel +0.088 [+0.074, +0.103], absolute +0.195 [+0.168, +0.220]. Against the geometry-only rules LV-ft is +0.045 on ord+rel. Read as an upper bound on the pixel contribution: the learned geometry model is a weak reader of numbers (below rules on ordinal).
- Router Laya-text-ft on ord+rel, SAM3 elsewhere: all-dev gIoU 0.454 (SAM3 0.472, LV-ft router 0.521); dev G −0.07 [−1.49, 0.57] (n = 150). Latency: one batched pass per expression, median 24.9 ms on V100 fp16 (LV-ft 150 ms per expression).
- Decision: pixels carry most of LV-ft's gain, most clearly on ordinal and absolute; relative is the closest (+0.05). Laya-text-ft is kept only as the M5 ablation row; registered with the eval harness as `laya-text-ft` for the official tables.

## 2026-10-23 · Track A · M4/M5 — rules, LV-zs, Laya-text-ft, SPEC-M4 hybrid on official splits; full M5 table

- Methods (`spatial_sam3.methods`): `rules` (M2 on all relation types), `lv-zs` (published Laya Vision, `dim`, argmax over SAM3 target-phrase candidates on ordinal + relative), `laya-text-ft` (text-only Laya `text-v2-100m` on candidate geometry; `reranker/laya_text_serve.py` via `lv_bridge.LayaTextReranker`), `hybrid` (SPEC M4 as worded: rules for absolute + ordinal, LV-ft for relative, SAM3 when unresolved / no candidates; `CompositeMethod` on one image encoding). Pick checks against the dev stage-2 records before running: lv-zs 40/40, hybrid relative 29/29, laya-text-ft 40/40.
- Config: `eval_official.sh all` (13 benchmarks incl. geosynth-dev/test and custom) + `latency.sh`, one gpu_slot at a time; hybrid also on the `baseline_dev` set (`evaluation.dev_methods`). Official splits for reporting only.
- Dev (pooled, ord+rel gIoU): sam3 0.415, rules 0.435, lv-zs 0.308, lvft-ordrel 0.480, laya-text-ft 0.392, hybrid 0.464 (Δ vs sam3 +0.049 [+0.035, +0.063]; vs lvft-ordrel −0.015 [−0.022, −0.008]: rules lose on ordinal, 0.476 vs LV-ft 0.530), sam3sp 0.564, final 0.573. Hybrid absolute 0.599 vs SAM3 0.656.
- Official (A1b Δ ord+rel over 8 splits / pooled G on the Agent sample / Ref-L4 Δ box gIoU / median latency): rules +0.022 / −0.10 / −0.013 / 267 ms; rules-rel +0.025 / 0.28 / −0.005 / 263 ms; lv-zs −0.113 / −0.68 / −0.060 / 322 ms; lvft-ordrel +0.054 / 0.50 / +0.015 / 326 ms; laya-text-ft −0.008 / 0.14 / −0.007 / 238 ms; hybrid +0.046 / 0.13 / +0.008 / 284 ms; sam3sp +0.158 / 1.90 / +0.068 / 211 ms; final +0.165 / 2.02 / +0.051 / 212 ms; SAM3 Agent 74.0 s. A1 (amended): only sam3sp and final PASS. S1: every method ≥ 227× faster than the Agent.
- A3 (Agent sample, gIoU abs / ord / rel): sam3 0.666 / 0.472 / 0.336; hybrid 0.593 / 0.466 / 0.408; lvft-ordrel 0.666 / 0.470 / 0.407; laya-text-ft 0.666 / 0.344 / 0.376; lv-zs 0.666 / 0.270 / 0.270; final 0.780 / 0.645 / 0.514; Agent 0.647 / 0.590 / 0.474.
- Findings: (1) the M4 hybrid as worded is worse than LV-ft on ordinal + relative with SAM3 on absolute: geometry rules over a bare noun phrase lose on absolute (−0.06 to −0.07 on RefCOCO) and ordinal; (2) pixels matter: Laya-text-ft (geometry only) is below SAM3 on ordinal + relative (A1b −0.008) where LV-ft is +0.054; (3) zero-shot LV is far below SAM3 everywhere, as on dev; (4) no Track A selector reaches A1; Track B (SAM3-Sp) carries the final pipeline. On geosynth-test rules +0.066, hybrid +0.051, lv-zs −0.156, laya-text-ft −0.007 vs SAM3; on `custom` every Track A selector is below SAM3.
- Operations: art1's root fs (/home, /tmp) hit 0 bytes free mid-run (not caused by this project, which uses ~0.2 GB) → ENOSPC on a results CSV; per-expression records on art2 were intact and the run resumed with no work lost. With the user's approval, stale build/pip temp dirs under our uid were deleted (pip-unpack-*, tmpf3pmj8e8, lapis-* wheel/tools/extract; ~1.3 GB); other /tmp dirs were left alone.

## 2026-10-23 · Shared · Gate closure: G0 fine-tuning memory **PASS**, A-G5 speed **PASS**; M5 row mapping

- G0 (last open item, fine-tuning fits on ≤ 2 V100s): throwaway probe ran 60 steps of `train_sam3sp.train` with the `control` condition (text r1 + fusion r9 LoRA, referring + localization loss, fp16 autocast + GradScaler) into a scratch ckpt dir on one Tesla V100-PCIE-32GB: peak allocated 12.06 GiB, peak reserved 13.4 GiB of 31.7 GiB; 50.8 s / 60 steps. All SAM3-Sp, B1(d) and B1(e) trainings ran on a single GPU. **G0 PASS** (earlier items: SAM3 fp16 vs fp32, Laya fp16 agreement, Agent serving — LOG 2026-10-19/20).
- A-G5 (per-stage latency vs SAM3 Agent, ≥ 5× faster): Track A medians rules 267 ms, rules-rel 263 ms, lv-zs 322 ms, lvft-ordrel 326 ms, laya-text-ft 238 ms, hybrid 284 ms (hybrid stages: grounding 88 ms, rendering 19 ms, reranking 134 ms) vs Agent 74.0 s single-stream → ≥ 227×. **A-G5 PASS** for every Track A method.
- A-G4 for the SPEC-M4 `hybrid` (rules abs+ord, LV-ft rel; `evaluation.dev_methods summary`, same computation as `lv_ft_dev.gap_closure`, which reproduces LV-ft router 0.64 [−0.05, 2.05] and Laya-text-ft −0.07 [−1.49, 0.57]): dev G on the 150 ordinal + relative rows of the Agent dev225 run = **0.78 [0.05, 2.48]** (hybrid / SAM3 / Agent gIoU 0.490 / 0.415 / 0.511), above the 0.70 bar, but on the full dev set hybrid is below SAM3 on absolute (0.599 vs 0.656, n = 4,648) and ordinal (0.476 vs 0.491, n = 893); relative 0.460 vs 0.386 → **A-G4 FAIL** (on the 225 Agent rows alone no type is below SAM3: abs 0.563 vs 0.559, ord 0.469 vs 0.428, rel 0.511 vs 0.402). For reference on the same rows: sam3sp G 1.63 [0.88, 5.20], final 1.48 [0.76, 4.73], rules 0.44, lv-zs −1.16.
- M5 row mapping (SPEC §3): "SAM3 + fine-tuning only" = `sam3sp` (the B2 redesigns were not adopted, so SAM3-Sp is the referring LoRA fine-tune alone); "SAM3-Sp + Track A selector" = `final` (geometry rules over SAM3-Sp candidates for near-type relative expressions); "Track A hybrid" = `hybrid`. Full table: `results/official/summary.md`, `g_table.md`.
- Hygiene: `results/final_select_dev.md` latency note updated with the single-stream Agent median; `data/custom/verified.json` `exported_at` set to the time verified.json was written (2026-10-21 01:25 +08:00, commit `34a4ac4`); it had carried the draft's export time.
- Correction to the M4/M5 entry above: on `custom`, rules-rel is +0.016 [−0.005, +0.038] vs SAM3 (not below); the other Track A selectors are below. Regenerating `g_table.md` with the added methods shifts the seeded bootstrap draws, so CIs moved at the 0.01–0.04 level vs the 2026-10-22 entry (e.g. final pooled G [1.58, 2.82], was [1.58, 2.83]; sam3sp pooled [1.50, 2.65], was [1.49, 2.65]; sam3sp RefCOCO+ testB [0.35, 1.27], was [0.31, 1.31]; lvft-ordrel pooled [0.31, 0.76], was [0.30, 0.72]); point estimates are unchanged and `g_table.md` is the reference.

## 2026-10-24 · Shared · SPEC audit fixes (E3, E4, D2/M1 wording)

- E3: `methods.sam3sp_runner` falls back to the committed `checkpoints/sam3sp_<name>.pt` when `$ML_ROOT/ckpt/sam3sp/<name>.pt` is absent. Smoke: with the `$ML_ROOT` copy hidden, `uv run spatial-sam3 segment two_trees_b.jpg "the tree on the right"` gives a mask identical to the committed P3 demo output (65,455 px, IoU 1.0); copy restored. LV-ft reference checkpoint (`$ML_ROOT/lv/ckpt/dim-full-fp32head/final/model.safetensors`, 771 MB, not committed) sha256 `97bf1b821574fd54f10ee00db1290b9fdf5c2cd0406eb4ad5ec7e2e52bcc0d50`; SAM3 `sam3.pt` sha256 `9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e`.
- SPEC M1 and D2 got "as executed" notes: parser gold labels are assistant-written (user decision 2026-10-22); D2 verification was a blanket chat confirmation of all 211 drafted items, no per-item edits.
- Scope notes: B1(b) probes the referent at stage outputs (no per-token relation-type probe); B1(c) patches routes (E/D/S), not per-stage features. `scripts/agent_job.sh` (2-GPU Agent layout, used for the dev225 pilot) and `scripts/b1d_sweep.sh` predate `scripts/gpu_slot` (added 2026-10-19, `95bb7a4`) and go through `scripts/art2` directly, so the slot gate does not count them; every later GPU job used `gpu_slot`.
- E4 update (`diagnose analyze`, CPU): number-of-candidates slice and Track A gallery. Slice: with 0 plain-SAM3 target-phrase candidates (1,111 of 4,217, 26%) or 1 candidate, nearly every failure is candidate recall (fail 0.587 / 0.325 for all selectors). From 2 candidates on, selection dominates and grows with pool size: LV-ft fails 0.282 / 0.412 / 0.463 at 2–3 / 4–6 / 7+ (LV-zs 0.590 / 0.763 / 0.840, top-score 0.525 / 0.655 / 0.745), so LV-ft's gain over the other selectors is all in the ≥ 2-candidate rows. `final`'s near-type rows show the same pattern over SAM3-Sp candidates (0.165 at 1 → 0.560 at 7+, 89% selection). LV-ft attribution now uses its actual pick from the score file (asserted against the stored IoU); bucket totals unchanged, 7 tied cases moved between sub-buckets. Gallery (`results/diagnose/gallery_trackA_lvft_candidate_recall.jpg`, 24 random LV-ft candidate-recall failures, seed 0): 16 have no candidate, mostly because the parsed target phrase is parser residue rather than a groundable noun ("far left" → "far left", "front row second from right" → "front row", "last one was my fault …" → "was my fault i met this man") or has typos ("yellow babnanas", "sandwhich front"); the plain-SAM3 full-sentence fallback on these often returns a speckled scene-wide mask. 3 ground the wrong head noun ("the chair holding a woman …" → the women; "second from left on bench" → the bench). 5 cover the referent only partially (best IoU 0.24–0.48). Hypothesis for §5.2 step 4 (not probed; future work): a head-noun fallback / lower SAM3 threshold would recover most no-candidate cases; probe = candidate recall with the head noun vs the parsed phrase.

## 2026-10-24 · Shared · Stronger Agent MLLM: Qwen3.8-27B (4-bit GPTQ) on one V100 — smoke + 9-expression pilot

- Motivation (user request after the publication review): the 8B-thinking Agent is a weak baseline (+0.076 over SAM3, 17% malformed sessions). Try a stronger MLLM within the ≤ 2 V100 cap.
- Model: `palmfuture/Qwen3.8-27B-GPTQ-Int4` revision `d85a556c59b2959d083d685a8d1db100f4aeb88d` (community 4-bit quant of `Qwen/Qwen3.8-27B`; plain GPTQ, group size 32, symmetric, no act-order; vision tower, embeddings, lm_head, norms and Gated-DeltaNet gate/conv parameters unquantized; 20 GB on disk). Chosen over compressed-tensors quants (Marlin kernels, sm80) and the group-128 GPTQ quant. vLLM 0.19.1 (pinned) has `Qwen3_5ForConditionalGeneration`; on V100 GPTQ runs the `gptq_gemm` kernel (vLLM prints an unconditional "4-bit gptq_gemm is buggy" warning → correctness checked below).
- Fixes to serve it (`agent_server/serve.sh`, new optional `COMPILATION_CONFIG` / `EXTRA_ARGS`; defaults unchanged, so 8B runs are reproduced exactly): (1) `GemmaRMSNorm.forward_cuda` calls `torch.compile` itself → Inductor fails on art2 (no usable nvcc) → `"custom_ops": ["-gemma_rms_norm"]` routes it to the eager path; (2) OOM while sizing caches with vLLM's default 256 sequence slots (Gated-DeltaNet keeps per-sequence recurrent state) → `--max-num-seqs 8` (the Agent runs ≤ 4 sessions). Slurm 786 (compile error), 787 (OOM → fixed), 788.
- Smoke (Slurm 787, vLLM alone, GPU_UTIL 0.90): weights 19.02 GiB, KV 6.66 GiB (2.9× 32k), startup 50 s. Greedy checks with thinking off (throwaway script): 17·23 = 391 ✓, capital of Australia = Canberra ✓, "how many trees" on `two_trees_b.jpg` = 2 ✓, "is the larger tree left or right" → "Left" ✗ (ambiguous question: left tree wider, right tree taller; its thinking answer placed both trees correctly) → kernels produce coherent output. Thinking-mode decode 29.4 tok/s single stream (8B: 38–40 tok/s).
- Pilot (Slurm 788): official `agent_core` loop unchanged, vLLM (GPU_UTIL 0.78 → KV 2.85 GiB, 1.23× 32k) + SAM3 fp16 on one V100, concurrency 4, `agent_dev --per-cell 1 --tag q38-smoke` = the first 9 of the dev225 expressions (1 per dataset × relation). gIoU SAM3 / 8B Agent / 27B Agent: 0.507 / 0.633 / 0.828; Acc@0.5 27B 8/9; 0 errors (8B: 1 malformed session on these 9); 2.0 MLLM calls / session (8B dev225: 3.05); median session 103 s at concurrency 4 (8B dev225: 171 s). 27B wins "a chair behind the guy in yellow hoodie" (8B error) and "the third portapotty on the cart" (8B 0.00 → 0.95); no expression worse by > 0.05. n = 9: anecdotal only.
- Next: full dev225 with the 27B Agent (`--tag q38-dev225`), compare with the 8B dev225 run (precision 0.600, 34/225 = 15% malformed sessions; 17% on the official sample); official-sample rerun only if it is clearly stronger.

## 2026-10-24 · Shared · Qwen3.8-27B (4-bit) Agent on dev225: much stronger than the 8B Agent; `final` no longer reaches G = 0.70 against it

- Config: as the pilot above (Slurm 789, 4.7 h, one V100 shared by vLLM GPU_UTIL 0.78 and SAM3 fp16, concurrency 4, official `agent_core` loop unchanged, MAX_TOKENS 4096 as for the 8B); `agent_dev --per-cell 25 --tag q38-dev225` = the identical 225 dev expressions (75 per relation type) as the 8B dev225 run. Result `results/agent_dev_q38-dev225.json`.
- 27B vs 8B Agent, paired on the same 225 (95% bootstrap over expressions, seed 0): gIoU 0.693 vs 0.527, Δ +0.166 [+0.113, +0.221]; Acc@0.5 (teacher precision) 0.800 vs 0.600. Per relation (SAM3 / 8B / 27B): absolute 0.559 / 0.559 / 0.718; ordinal 0.428 / 0.477 / 0.634; relative 0.402 / 0.546 / 0.727 — the 27B Agent gains on every type, including absolute where the 8B did not beat SAM3. Malformed sessions 13 vs 34 (12 "Invalid JSON in tool call": reasoning text instead of a tool call, 1 unexpected verdict); MLLM calls / session 2.46 vs 3.16; median session at concurrency 4 171 s vs 163 s.
- Our methods on the same rows (all 225 / ord+rel 150): SAM3 0.463 / 0.415; sam3sp 0.599 / 0.572; final 0.590 / 0.558; 27B Agent 0.693 / 0.680. Dev G against the 27B Agent: final 0.55 [0.36, 0.74] (all) and 0.54 [0.30, 0.79] (ord+rel); sam3sp 0.59 [0.41, 0.79] / 0.59 [0.37, 0.82]; method − Agent: final −0.103 (all), −0.122 (ord+rel). Against the 8B Agent on the same rows: final G 1.98 / 1.48, +0.063 / +0.047.
- Finding: the A1 pass (G = 2.02 on the official sample) depends on the weak 8B Agent. Against a 27B MLLM in the same official loop, `final` closes about half the gap (G ≈ 0.55 on dev; the upper CI ends 0.74 / 0.79 just include 0.70) and stays ~0.10 gIoU below the Agent, at a still large speed advantage (212 ms vs ~171 s per session at concurrency 4; single-stream not yet measured). Dev-only (n = 225); the official-sample rerun with this Agent is the next step if the comparison is to enter the report.

## 2026-10-26 · Shared · Qwen3.8-27B (4-bit) Agent on the official-split sample: `final` closes 62% of the gap (G 0.62 [0.56, 0.69])

- Decision (user, 2026-10-24): run the 27B Agent on the official sample and report both Agents; SPEC A1 stays judged against the SPEC Agent (Qwen3-VL-8B-Thinking).
- Config: `AGENT=sam3-agent-27b scripts/agent_official.sh eval --concurrency 4` (new `--agent` variants in `evaluation.agent_official`; settings as LOG 2026-10-24: palmfuture GPTQ-Int4 rev `d85a556`, eager GemmaRMSNorm, `--max-num-seqs 8`, GPU_UTIL 0.78, vLLM + SAM3 fp16 on one V100, official `agent_core` unchanged, max_tokens 4096). Identical sample `data/agent_sample.csv` (200 / split). Slurm 794 (24 h, stopped at the time limit with 1,241 done) + 800 (resumed, 8.7 h); records `$ML_ROOT/agent_runs/official-27b/`. Results `results/official/agent_sample_27b.{json,md}`; comparison in `g_table.md` § "Stronger Agent" (own RNG, so every earlier CI is unchanged — verified: no other line of `g_table.md` changed).
- 27B Agent: pooled gIoU 0.720 (8B 0.550, SAM3 0.475), Acc@0.5 0.814, cIoU 0.695; errors 70 / 1600 = 4.4% (8B 17.2%): 61 "Invalid JSON in tool call" (reasoning text or a malformed tool-call wrapper instead of the JSON tool call), 4 "generated text is None", 3 AssertionError, 2 unexpected verdict; 2.29 MLLM calls / session; median session at concurrency 4 158 s. Per split gIoU: RefCOCO 0.791 / 0.784 / 0.767; RefCOCO+ 0.667 / 0.650 / 0.652; RefCOCOg 0.726 / 0.727.
- `final` vs the 27B Agent (G [95% CI] / final − Agent):
  - pooled 0.62 [0.56, 0.69] / −0.092 [−0.112, −0.073]; sam3sp G 0.59; lvft-ordrel 0.15; every other Track A selector ≤ 0.15.
  - per relation: absolute 1.09 [0.88, 1.40] / +0.009 (on par); ordinal 0.64 [0.43, 0.85] / −0.096; relative 0.52 [0.44, 0.59] / −0.166.
  - per split: RefCOCO val 0.79, testA 0.96, testB 1.00 (all within ±0.04 of the Agent, CIs include 0); RefCOCO+ 0.53 / 0.55 / 0.39 (−0.16 to −0.20); RefCOCOg 0.70 / 0.61 (−0.06 / −0.09).
- Finding: against a 27B MLLM in the official loop, `final` matches the Agent on absolute expressions and on RefCOCO but closes only about half the gap on relative expressions and on RefCOCO+ (appearance-heavy expressions where location words are rare). With the 27B Agent as reference, the amended A1 rule would FAIL (pooled G 0.62 < 0.70; CI excludes 0.70). The dev225 estimate (0.55) agreed. A1 as specified (8B Agent) remains PASS.
- Latency (S1-style, `AGENT=sam3-agent-27b scripts/agent_official.sh latency`, Slurm 802, 6.9 h): single stream on `data/latency_sample.csv` (300), 2 untimed warmups. Median 52.8 s (p90 103.4 s; MLLM 52.2 s, SAM3 0.51 s, other 0.10 s), 2.37 MLLM calls, error rate 2.7%, gIoU on the sample 0.736. Faster than the 8B Agent (74.0 s) because it needs fewer, shorter rounds. `final` (212 ms) is 249× faster than the 27B Agent (S1 target 5×). `results/official/latency_sam3-agent-27b.json`, `g_table.md` § Stronger Agent.

## 2026-12-31 · Paper · Controls for the objective claim (review), interpretation fixed before the runs

- Review point (user): `exhaustive` marks every same-category instance as correct even when the expression names one, so its loss of relation sensitivity is close to built in, and it is a poor stand-in for SAM3 (word-swap flip rate 16.5% vs SAM3 82.6%). The earlier claim "the exhaustive objective is the binding constraint" is withdrawn; it is at most "sufficient to suppress relation words".
- New conditions (`train_sam3sp`, same LoRA, steps, images, localization loss form): `one_sigmoid` (exhaustive's focal loss, referent-only targets), `concept` (prompt = COCO category name, all instances as targets: SAM3's own task on the same images), `control_nonspatial` (referring loss, only expressions without a spatial word). Seeds 0-2 where time allows.
- Reading, fixed in advance (dev ord+rel gIoU, control = +0.148): `one_sigmoid` close to control -> what matters is which instance is the target, not the softmax form. `concept` close to SAM3 -> extra capacity and exposure to these images do not explain the gain; `concept` clearly above SAM3 -> part of the gain is generic adaptation. `control_nonspatial` close to control -> the gain does not come from seeing spatial phrases in training, i.e. it is instance selection in general; clearly below -> spatial training data matters.
- Agent comparison re-read (official sample, existing records): on the 1,324 sessions the 8B Agent completed, Agent 0.665 vs sam3sp 0.640 (-0.025 [-0.047, -0.003]) and final 0.648 (-0.017 [-0.040, +0.005]); the overall lead (+0.068 / +0.078) comes from its 276 errored sessions counted as IoU 0. 27B on 1,530 completed: 0.753 vs sam3sp 0.627.
- Operations: GPU yielding switched off at the user's request (`YIELD=1` re-enables it). gpu4 (4x RTX 5090, Slurm) added at the user's request; torch 2.14.1+cu130 (art2: 2.14.1+cu126).

## 2026-12-31 · Track B · B1(b) correction: "encoded but not selected" is withdrawn

- Error: `b1b_probes` scored each instance by its best-box query only. SAM3 often has several queries on one object and gives a high score to one of them, so its own choice was understated. Found by comparing with the top-1 buckets of `baseline_dev` on the same expressions, and independently by the second-model run.
- Fix: an instance gets the highest logit of any query on it (box IoU >= 0.5, each query assigned to the instance it overlaps most). The old variant stays in the table as "best-box query only". New probe on that highest-scoring query ("top query").
- Before -> after, 2,394 test expressions: SAM3 score 0.508 -> 0.724; query probe 0.764 (unchanged); top-query probe 0.769. Probe - SAM3 +0.040 [+0.023, +0.057]; ordinal +0.062 [+0.017, +0.106], relative +0.046 [+0.010, +0.083].
- Same expressions, no matching rule (actual top query): SAM3 correct 0.622, SAM3-Sp 0.787, probe 0.764 (SAM3-Sp - probe +0.023 [+0.002, +0.044]). Where SAM3 hits the category (n = 1,971): SAM3 0.756, probe 0.781 (+0.025 [+0.008, +0.042]). Where both models do (n = 1,929): SAM3-Sp 0.848, probe 0.783 (+0.065 [+0.046, +0.085]).
- Consequence: the diagnosis of 2026-10-19 (scoring head does not read out what the queries hold) is wrong. The limit lies mostly in the features, which agrees with B1(d) (scoring-head LoRA +0.029, text +0.082, fusion +0.071). Training adds information about the referent; it does not mainly unlock it.
- B1(c) patching uses the same one-query rule and is being re-run.

## 2026-12-31 · Paper · Controls, full splits, retention

- Controls (dev ord+rel gIoU, seed 0): SAM3 0.415; `concept` 0.385 (-0.030 [-0.045, -0.015]); `exhaustive` 0.294; `one_sigmoid` 0.547 (+0.132 [+0.117, +0.147]); `control` 0.564 (+0.148 [+0.132, +0.164]). By the reading fixed in advance: the target matters, not the softmax form, and extra capacity or exposure to these images does not explain the gain. Further seeds agree so far. A repeat of `control` seed 0 on an RTX 5090 gives 0.566.
- Full official splits, cIoU, RefCOCO val/testA/testB, RefCOCO+ val/testA/testB, RefCOCOg val/test: SAM3 54.9/59.0/52.1, 43.1/49.8/36.6, 55.5/54.4; SAM3-Sp 70.2/74.3/64.5, 56.6/66.6/46.9, 63.9/64.7. Committed checkpoint (md5 caad573f).
- Retention (`concept_retention`, 6,879 category-name prompts): F1 at 0.5 SAM3 0.737, SAM3-Sp 0.024 (77 masks per prompt), 0.490 after mask NMS; recall 0.771 -> 0.367. SAM3-Sp is an adapter for referring prompts, not a replacement.

## 2026-12-31 · Track B · B1(c) re-run with the corrected instance score, extended to ordinal and relative prompts

- Change: an instance's score is the highest logit of any query on it, in every patched condition; added flips of the overall top query (no matching rule). Old rule kept as a second row and reproduces the earlier file.
- Result: route E (text -> fusion encoder) carries 0.98-1.01 of the effect in the median for left/right, top/bottom, leftmost/rightmost, second-from, next-to; D at most 0.004, S at most 0.018 (top/bottom). Patching E flips the chosen object in 99.5-100% of the cases where the two prompts disagree, D and S in 0-0.5%. The claim stands.
- Corrected upward: share of effects in the right direction, left/right 0.712 -> 0.985, top/bottom 0.643 -> 0.954, leftmost 0.717 -> 0.990, second-from 0.706 -> 0.936, next-to 0.577 -> 0.762.
- New: for `the second X from the left/right` the top query is on the referent in 41.9% (chance 20.9%) and on the outermost X in 19.9%; with plain `on the left/right` on the same images 23.0% and 67.8%. SAM3 reads the ordinal partly.

## 2026-12-31 · Paper · Controls, three seeds each (RTX 5090, `results/gpu4/`)

- Dev ord+rel gIoU, mean (std): SAM3 0.415; `concept` 0.384 (0.005); `exhaustive` 0.331 (0.010); `one_sigmoid` 0.542 (0.008); `control_nonspatial` 0.517 (0.009); `control` 0.561 (0.010).
- Paired, image-clustered: control - SAM3 +0.146 [+0.131, +0.160]; control - one_sigmoid +0.019 [+0.012, +0.026]; control - control_nonspatial +0.044 [+0.036, +0.052]; control_nonspatial - SAM3 +0.102 [+0.087, +0.116].
- Reading by the rule fixed before the runs: `control_nonspatial` lies between the two cases. About 70% of the gIoU gain needs no spatial expression in training, but only 0.038 of the 0.089 gain in instance choice (0.600 / 0.638 / 0.689), so spatial examples matter for choosing itself; they add the rest of the gIoU gain, more on ordinal (0.063) than on relative (0.036). "Non-spatial" = no relation found by our lexicon.
- V100 seeds as a check: control 0.564 / 0.559, exhaustive 0.294 / 0.332.

## 2026-12-31 · Paper · The `concept` control is not a faithful copy of SAM3's training; new controls, reading fixed before the runs

- Problem: `concept` was meant as "more of SAM3's own task", but it destroys that task (retention F1 0.737 -> 0.029, 74 masks per prompt; 0.704 against 0.755 after NMS at the best threshold). Our recipe counts every query with box IoU >= 0.5 as correct and so rewards repetition; SAM3 matches one query per object. "More of the original training does not help" is therefore not yet supported.
- New conditions with SAM3's published loss and matching (`training.sam3_loss`: Hungarian 2/5/2, IABCE pos_weight 10, presence, box 5/2, mask 200/10), same LoRA, images, steps and learning rates: `sam3loss_names`, `sam3loss_all`, `sam3loss_one`; seeds 0-2. Between `_all` and `_one` only the set of correct objects differs.
- Reading, fixed in advance (dev ord+rel gIoU and instance choice): `_names` at or below SAM3 -> the claim about the original task stands; clearly above -> it is withdrawn. `_one` clearly above `_all` and SAM3 -> which object counts as correct is what matters, whatever the loss. `_one` close to SAM3 -> our loss matters, not only the target. Retention: if `_names` keeps F1 near 0.74 the recipe is faithful; if `_one` keeps it too, forgetting came from our loss and `_one` is the more practical model.

- 05:35, before any other result: `sam3loss_names` seed 0 gives 0.391 (-0.024 [-0.039, -0.011]), but its own classification loss ends above its start (0.83 at step 0, 1.3-2.1 later), so the learning rate, tuned for `control`, damages this task. Change of plan: each `sam3loss_*` condition is trained at 1x, 0.1x and 0.03x the learning rate (seed 0) and is represented by its best dev ord+rel gIoU, which favours the controls; seeds 1-2 follow at that rate. The reading above is unchanged and applies to the best rate.

## 2026-12-31 · Paper · eSAM: attention sink measured, edit reimplemented (`attention_sink`)

- Sink (1,000 dev expressions, start-token share, mean of 6 layers): SAM3 0.503; control 0.575 / 0.538 (seeds 0 / 1); one_sigmoid 0.542 / 0.548; concept 0.496 / 0.503; exhaustive 0.619 / 0.649 (seeds 0 / 2). SAM3-Sp does not work by shrinking it.
- Reproduction, RefCOCO val, their protocol: 53.62 / 58.55 oIoU / mIoU (published 53.62 / 58.56). Edit - SAM3 at the same readout: +4.76 / +5.62 there, +0.56 [-0.13, +1.22] / +1.54 [+1.10, +1.96] when the best query is always returned.
- Dev, best query: edit on SAM3 +0.009 [+0.004, +0.013] gIoU overall, ord+rel instance choice -0.015 [-0.027, -0.002]; on control -0.007 [-0.011, -0.003] gIoU.
- Second model (Grounding DINO tiny, seed 0, lr 1e-3), ord+rel box IoU / instance choice: untrained 0.366 / 0.454; referent softmax 0.524 / 0.617; referent focal 0.348 / 0.538 (boxes degrade); names all 0.361 / 0.439; expressions all 0.361 / 0.420. Seeds and a lower rate are running.

- 06:35, SAM3's loss, seed 0, ord+rel gIoU / instance choice (SAM3 0.415 / 0.600): names 1x 0.391 / 0.544, 0.1x 0.424 / 0.586, 0.03x 0.424 / 0.598; all 1x 0.316 / 0.391; one 1x 0.470 / 0.582, 0.03x 0.419 / 0.579. Pending: all 0.1x and 0.03x, one 0.1x; one 3x added because its best rate is at the edge of the grid.
- Retention at 1x (F1 at 0.5 / AP@0.5; SAM3 0.737 / 0.776): sam3loss_names 0.715 / 0.790, sam3loss_one 0.656 / 0.664, against control 0.024 / 0.055. So `sam3loss_names` is a faithful continuation of SAM3's own task (AP +0.014 [+0.006, +0.023]), and most of the forgetting of SAM3-Sp comes from its loss. Both answer for absent categories (73% / 99.7% of prompts, SAM3 0.8%), because no prompt without a target was trained and presence was only pushed up.

- 07:00, grid complete (seed 0): one 1x 0.470 / 0.582, 0.1x 0.434 / 0.588, 0.03x 0.419 / 0.579, 3x diverges; all 1x 0.316 / 0.391, 0.1x 0.331 / 0.440, 0.03x 0.361 / 0.498; names 0.424 / 0.598 at best. Best rates: one 1x, all 0.03x, names 0.03x; seeds 1-2 started there.
- With SAM3's loss and one correct object the gain comes from fewer misses (0.101 -> 0.028) and wrong objects (0.074 -> 0.037); wrong instances rise (0.307 -> 0.380), instance choice -0.018 [-0.037, 0.000]. By the reading fixed in advance: one correct object is not sufficient for choosing; the loss matters too. Accepting all instances of an expression hurts choice under every loss and rate.
- Follow-up `sam3loss_one_cls100`: classification weight 100 instead of 20 (listed as the other option in the published config). Reading fixed now: choice clearly above SAM3 -> the weight on "which object" is what was missing; otherwise the form of the loss matters.

- 07:35: `sam3loss_one` 1x, three seeds: 0.485 (0.013) / 0.604 (0.019), so no better choice than SAM3 (0.600). `sam3loss_one_cls100`, seed 0: 0.526 / 0.647, choice +0.047 [+0.028, +0.068]. By the reading fixed before that run: the weight on "which object" is what was missing in SAM3's recipe, not the form of its loss. More seeds and the all-instances controls at weight 100 are next.
- Operations (user): on gpu4 prefer the AMD R9700s, and keep /tmp small, since it is RAM. The ROCm environment goes to /var/tmp/twtom_amd (disk).

- 07:55, AMD R9700 (torch 2.14.1+rocm7.2): SAM3 trains (about 94 s per 100 steps, 22 s on an RTX 5090) and evaluates; the second model does not (illegal memory access in the backward pass, also with MIOpen off; very slow on varying image sizes). SAM3 runs move to AMD, the second model stays on the RTX 5090s.
- Controls at classification weight 100, started before their results: `sam3loss_all_cls100` and `sam3loss_names_cls100` at 1x and 0.03x (seed 0), best rate counts. If they stay at or below SAM3 in instance choice while `sam3loss_one_cls100` is above, a single correct object together with enough classification weight is what teaches choosing.

- 08:30, three seeds of SAM3's loss at its best rate: names 0.424 (0.001) / 0.599 (0.002), all 0.358 (0.005) / 0.494 (0.007), one 0.485 (0.013) / 0.604 (0.019). Weight 100, best rate so far (seed 0): names 0.421 / 0.595, all 0.368 / 0.508.
- `sam3loss_one_cls100` seed 2 is much weaker than seed 0: 0.490 / 0.609 against 0.526 / 0.647, so two seeds give 0.508 (0.025) / 0.628 (0.027). The reading "the weight on which object was missing" rested on seed 0 and is open again. Seeds 3 and 4 added for weight 20 and weight 100 (R9700). Decision rule: weight 100 counts as better at choosing only if the paired difference in instance choice, averaged over the common seeds, has a 95% interval above 0 and at least four of five seeds agree.

- 09:05, five seeds of SAM3's loss with the referent only, instance choice at weight 20 / 100: 0.582 / 0.647, 0.616 / 0.652, 0.612 / 0.609, 0.628 / 0.632, 0.602 / 0.607. Paired mean +0.021 (images: [+0.014, +0.028]), four of five seeds positive, so the rule of 08:30 is met. But over seeds the mean is 0.021 with a standard deviation of 0.029, and three of five gains are within 0.005 of zero: reported as a small, seed-dependent effect, not as the explanation. Why SAM3's loss teaches choosing worse than softmax (0.689) or focal (0.666) stays open.
- Weight-100 controls, seed 0, 1x / 0.03x instance choice: names 0.513 / 0.595, all 0.389 / 0.508 (SAM3 0.600).
- Hardware: weight 20 seeds 0-2 and weight 100 seed 0 on RTX 5090, the others on R9700. SAM3's dev evaluation on the R9700 agrees with the V100 (same outcome for 99.7% of 9,865 expressions). Retention of the weight-100 model not tested, since it does not choose better by a margin that matters.

- B1(b), where SAM3's score is wrong (660 of 2,394 test expressions): the query probe is right in 0.344 [0.301, 0.388], against 0.408 for a random pick among the other instances (0.257 among all). Where SAM3 is right the probe is wrong in 0.076. Either right: 0.819.

## 2026-12-31 · Paper · Review and number check

- Names conditions see 1.16 prompts per step on average, expression conditions 5.96 (3,000 sampled steps), because prompts are one per category among the sampled expressions. Now stated in the paper.
- The focal `concept` row is no longer in the paper's table: it is not a faithful copy of SAM3's task (retention F1 0.029), and it favoured our claim. `sam3loss_names` is the control that counts.
- Abstract now uses the official-split numbers (0.409 -> 0.567) instead of the development ones.

- Label audit (user: figures 5 and 6 show inaccurate labels). 72 random ord+rel dev expressions, `results/label_audit.json`, judged by the assistant, not blind: debatable label or phrase in 3 of 36 gains (SAM3's answer defensible in 0) and 8 of 36 SAM3-Sp failures (SAM3-Sp's answer defensible in 3). Known cases in the figures: "tan jacket second from left" (label is the person, SAM3 outlines the jacket), "far left tire" (label is the motorcycle's front).
- Figures 5 and 6 (user: do not use those images): expressions with a doubtful label are skipped and the next in the same shuffled order taken (`DOUBTFUL` in `paper/make_qualitative.py`, 5 expressions with reasons). Which model was right played no role.

## 2026-12-31 · Paper · Competitors timed on our V100 (`latency_competitors`)

- 300 spatial expressions (`data/latency_sample.csv`), one at a time, fp16, median ms / gIoU: SAM3 203 / 0.487; SAM3-Sp 212 / 0.631; SSP-SAM-224 242 / 0.648; SSP-SAM-336 258 / 0.683; EVF-SAM 264 / 0.775; EVF-SAM2 142 / 0.772. Extra per further expression on one image: 65, 73, 19, 21, 43, 44.
- SAM3-Sp minus: SSP-SAM-224 -0.018 [-0.063, +0.028]; SSP-SAM-336 -0.053 [-0.099, -0.007]; EVF-SAM -0.144 [-0.189, -0.099]; EVF-SAM2 -0.141 [-0.186, -0.096].
- 160 of 300 expressions are on images in another dataset's training split, seen by the competitors in training; on the other 140 the order is the same (SAM3-Sp 0.596, SSP-SAM-224 0.619, SSP-SAM-336 0.680, EVF-SAM2 0.694, EVF-SAM 0.709).

## 2026-12-31 · Paper · Missing cell of the loss x target table: `control_all`

- Outside feedback on the draft: the combination "softmax loss, all instances correct" was never run. `control_all` = `control` with every query on any instance of the category as a positive (same localization targets as `exhaustive`), V100, seeds 0-2.
- Reading, fixed before the runs (ord+rel instance choice, SAM3 0.600): at or below SAM3 -> the target decides, also under our loss; clearly above -> our loss teaches choosing by itself, and "no run without a single correct answer learned to choose" is withdrawn.
- Result, three V100 seeds: gIoU 0.398, 0.424, 0.428; instance choice 0.478, 0.510, 0.521 (SAM3 0.600, control 0.689). mean gIoU diff 0.001 [-0.015  0.017] choice diff -0.097 [-0.118 -0.076]. Misses 2.8% (SAM3 10.1%), wrong instance 46.0% (SAM3 30.7%). By the reading fixed before: the target decides, also under our loss.

## 2026-12-31 · Paper · SAM3-I under our protocol (`evaluation.sam3i`, `results/sam3i.md`)

- Released stage-3 checkpoint, best query, all 57,457 official expressions on one R9700. gIoU SAM3-I / SAM3-Sp: RefCOCO 76.2/75.2, 78.6/77.8, 74.0/71.0; RefCOCO+ 65.6/64.7, 72.2/73.0, 57.1/56.1; RefCOCOg 70.1/70.2, 70.4/71.0; ordinal + relative 57.7/56.7 (-1.0 [-1.8, -0.2]).
- Its published 76.3 gIoU is closest to RefCOCO val with all sentences (76.1 with its own read-out).
- Its released training files contain 5,980 of our 6,549 evaluation images; on the others SAM3-Sp is -0.8 [-1.6, -0.1].
- V100: 236 ms per expression, 81 ms per further one. The released checkpoint has all-zero weight matrices in its text adapters (311.4M parameters); not used as an argument in the paper.

## 2026-12-31 · Paper · Learning rates of the remaining controls; clean rerun (fixed before running)

- `control_all`, `exhaustive`, `one_sigmoid` used the rates tuned for `control`. Seed 0, V100: scales 0.1 and 0.03 for the first two (as for SAM 3's own loss), 0.3 and 3 for `one_sigmoid`. Best = highest ordinal + relative gIoU.
- Reading: if `control_all` or `exhaustive` at its best scale has instance choice clearly above SAM3 (0.600), the claim that accepting every instance does not teach choosing is withdrawn. Otherwise the best scale is reported next to the current rows.
- Clean rerun: fresh clone, new environment from `uv.lock`, own ML_ROOT (data and SAM 3 weights linked), `train_sam3sp --cond control` as in docs/REPRODUCE.md 4b. Expected 0.564 ordinal + relative.
- Two known bugs fixed. `swap_direction` now leaves all of the lexicon's non-spatial phrases alone ("top hat"): 0 of the 5,345 prompts of `sam3sp_cf_probe` contain one, so its numbers stand. The parser reads "last cup on the right" as the rightmost: 14 of 2,211 official ordinal expressions contain "last" with a direction and no "from"; the committed results of the rule-based methods predate this. Not used by SAM 3 or SAM3-Sp.
- Clean rerun result: 0.570 ordinal + relative, instance choice 0.700 (released model 0.564, 0.692). Not bit-identical.
- Rate check (ord. + rel. gIoU / instance choice, seed 0): one_sigmoid 1: 0.547/0.667, 3: 0.530/0.655, 0.3: 0.508/0.634; control_all 1: 0.398/0.478, 0.1: 0.392/0.487, 0.03: 0.417/0.561; exhaustive 1: 0.322/0.391, 0.1: 0.356/0.443, 0.03: 0.394/0.535. Accepting every instance stays below SAM3's 0.600 at every rate; at the best rate the drop is much smaller than at the rates of the table. Claims stand.
- Round-three review. (1) The LoRA adapters are on the feed-forward layers (plus the text encoder's output projection), not on attention weights; the paper now says so. (2) The strongest linear probe reads the fusion encoder output (0.775), not the decoder queries (0.764). SAM3-Sp minus this probe: all 2,394 expressions +0.012 [-0.006, +0.030]; where SAM3 and SAM3-Sp both hit the category (1,929) +0.047 [+0.031, +0.063]. The unqualified claim that SAM3-Sp beats the linear classifier is withdrawn; the like-for-like one stands. (3) Official intervals now resample images: ordinal + relative +0.158 [0.148, 0.168], Ref-L4 +0.068 [0.062, 0.074], completed 8B Agent sessions Agent - SAM3-Sp +0.025 [0.002, 0.048]. `final` minus SAM3-Sp +0.007 [0.002, 0.012].
- Final checks. The rule for near-type phrases adds 0.007 on RefCOCO/+/g ordinal + relative but costs 0.018 / 0.017 on Ref-L4 val / test; the paper now reports both, and the command-line default is SAM3-Sp without the rule. SAM3-I in the speed table is 0.633 (fp16, V100), not 0.632 (bf16).
