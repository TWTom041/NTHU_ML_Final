# Spatial SAM3

Where does SAM3 lose "left" — and how do we get it back, fast?

## Problem

SAM3's promptable concept segmentation grounds the *noun phrase* well but struggles with spatial qualifiers: the motivating case is `the tree on the left` on an image with two trees. Measured on RefCOCO/+/g, absolute words ("left", "top") are mostly fine; **ordinal** (`second from the left`) and **relative** (`the cup next to the laptop`) expressions are the weak spot, where SAM3 picks the wrong instance or, at its 0.5 threshold, returns nothing.

The official fix, [**SAM3 Agent**](https://github.com/facebookresearch/sam3/blob/main/sam3/agent/agent_core.py), wraps SAM3 in a tool-calling loop driven by an MLLM. We run it with two MLLMs on our V100: Qwen3-VL-8B-Thinking (the SPEC baseline; ~74 s per query, 17% malformed sessions) and Qwen3.8-27B in 4-bit (much stronger; ~53 s per query, 4% malformed).

Goal (SPEC): recover the Agent's accuracy on spatial expressions at ≥ 5× lower latency, and explain *where* inside SAM3 the failure sits.

## Results

**Diagnosis.** Instance discrimination by relation words flows entirely through the text → fusion-encoder path (activation patching), and capacity there helps most (component-isolated LoRA). The binding cause is SAM3's training objective: with identical capacity and data, a "refer to one" objective gains +0.148 dev gIoU on ordinal + relative expressions, while SAM3's own "detect every instance" objective loses 0.121. Two architectural redesigns (coordinate-aware fusion, gated bidirectional text encoder) were not used by the trained model and are reported as negative results.

**Final pipeline** (`final`, CLI default): **SAM3-Sp** — SAM3 with LoRA on its text and fusion encoders, trained with a referring objective plus localization loss — and geometry rules over SAM3-Sp's own candidates for "near"-type relative expressions. Selected on dev only.

| spatial gIoU | plain SAM3 | final |
|---|---:|---:|
| RefCOCO val / testA / testB | 0.613 / 0.624 / 0.603 | 0.750 / 0.782 / 0.720 |
| RefCOCO+ val / testA / testB | 0.278 / 0.299 / 0.292 | 0.464 / 0.500 / 0.453 |
| RefCOCOg val / test | 0.549 / 0.541 | 0.663 / 0.673 |
| Ref-L4 val / test (box) | 0.607 / 0.607 | 0.661 / 0.657 |
| templated geometric test (D3) | 0.554 | 0.647 |
| custom set (D2, n = 211) | 0.467 | 0.485 (not significant) |

Ordinal + relative over the 8 RefCOCO/+/g splits: 0.409 → 0.574. Median latency 212 ms vs 204 ms for plain SAM3 on one V100.

**Against SAM3 Agent** (identical 200 spatial expressions per RefCOCO/+/g split, official agent loop, one V100):

| on the Agent sample | SAM3 | `final` | Agent 8B (SPEC) | Agent 27B (4-bit) |
|---|---:|---:|---:|---:|
| pooled gIoU | 0.475 | 0.628 | 0.550 | 0.720 |
| gap closure $G$ of `final` [95% CI] | — | — | 2.02 [1.58, 2.82] | 0.62 [0.56, 0.69] |
| `final` − Agent | — | — | +0.078 | −0.092 |
| single-stream median latency | 204 ms | 212 ms | 74.0 s | 52.8 s |

- Against the SPEC Agent (8B), `final` exceeds the Agent itself, at 349× lower latency; SPEC A1 passes.
- Against the 27B Agent, `final` closes about 60% of the gap at 249× lower latency. It matches that Agent on absolute expressions (G 1.09) and on the RefCOCO splits (G 0.79–1.00). The remaining gap is on relative expressions (G 0.52) and on RefCOCO+ (G 0.39–0.55), whose expressions rely on appearance rather than location words.

Per-split $G$, the rule for splits where the 8B Agent does not beat SAM3, and the 27B comparison: `results/official/g_table.md`.

Full tables: `results/official/summary.md`; every experiment, gate, and fix: [experiments/LOG.md](experiments/LOG.md); completion criteria: [SPEC.md](SPEC.md); report: `report/main.pdf`.

## What was built

### Track B — Model (SAM3-Sp): diagnosis and repair

SAM3's text path, with the four candidate failure locations:

```mermaid
flowchart LR
    T[Prompt tokens] --> TE["L1 Text encoder<br/>CLIP-style, causal, 32 tokens"]
    TE --> F["L2 Fusion encoder<br/>6 layers: image tokens<br/>cross-attend to text tokens"]
    I[Image] --> VE[Vision encoder] --> F
    F --> D["L3 DETR decoder<br/>200 queries + presence token<br/>score = query · mean-pooled text"]
    D --> M[Mask head]
```

L4 is the training objective (return every instance of a concept). Diagnosis experiments (`src/spatial_sam3/experiments/`): B1(a) prompt sensitivity, B1(b) linear probes, B1(c) 2×2×2 activation patching over the encoder/decoder/scoring routes, B1(d) component-isolated LoRA with matched budgets, B1(e) referring vs exhaustive objective. Verdict: L1→L2 pathway + L4 objective. Repair: the referring-objective fine-tune (`train_sam3sp.py`); ablations of the two redesigns (`sam3sp.py`) with zero-ablation checks.

### Track A — Selector references (SAM3 frozen)

| method | what it does |
|---|---|
| `rules` / `rules-rel` | rule parser (target / relation / anchor) + geometry rules over SAM3 candidates (all relations / relative only) |
| `lv-zs` / `lvft-ordrel` | [Laya Vision](https://github.com/r33drichards/laya-vision) reranker (one `noul` question per candidate, argmax) zero-shot / fine-tuned on RefCOCO train GT, on ordinal + relative |
| `hybrid` | SPEC M4: rules for absolute + ordinal, LV-ft for relative |
| `laya-text-ft` | text-only Laya on candidate geometry as JSON — what pixels add over geometry (ablation) |

Not used: Jev (hosted paid API, text-only, not fine-tunable).

### Tooling

- Official evaluation harness (`spatial_sam3.evaluation`, `scripts/eval_official.sh`), latency harness (`scripts/latency.sh`), SAM3 Agent runner on vLLM (`agent_server/`, `scripts/agent_official.sh`), G table (`spatial_sam3.evaluation.g_table`).
- CLI: `uv run spatial-sam3 segment IMG "PROMPT" -o mask.png [--overlay ov.png] [--method …]`.
- Development workflow with gates and a symptom → probe → fix catalog (SPEC §5); every iteration in `experiments/LOG.md`.

## Datasets

| Set | Use |
|---|---|
| RefCOCO / RefCOCO+ / RefCOCOg — spatial subsets of the 8 official val/test splits | Main benchmark (reporting only) |
| Ref-L4 val/test — spatial subsets | Long, complex expressions (box GT; masks on COCO rows) |
| Custom set (D2): 211 expressions on 72 COCO images, assistant-drafted, user-verified | Curated multi-instance scenes where SAM3 fails |
| Templated geometric set (D3, `geosynth`): 3,000 dev + 3,000 test expressions with exact COCO masks | Controlled absolute / ordinal / relative cases |
| RefCOCO / RefCOCO+ / RefCOCOg train in synthetic-pool images (eval-image-disjoint) | Training SAM3-Sp and LV-ft (ground truth) |
| Dev split (2,000 held-out RefCOCO-family train images) | All tuning, diagnosis, selection, and gate checks |

Spatial lexicon: `data/spatial_lexicon.txt`; splits and leakage check: `spatial_sam3.data.splits`.

## Hardware and environment

- Slurm partition `gpu`, node `art2`, **at most 2 V100s**; V100 (sm70): no bf16, no FlashAttention 2/3 → fp16 autocast (SAM3's bf16-only fused ViT MLP is replaced by the identical unfused computation, `sam3_runner.py`).
- Python 3.12 with `uv`; PyTorch **cu126** wheels (cu128 drops Volta from PyTorch 2.11). Three uv projects: the main package (repo root), `agent_server/` (vLLM 0.19.1, the last wheel that runs on Volta), and `reranker/` (Laya / transformers 5, needs numpy 2).

## Running

`/home` is NFS-shared and nearly full, so venvs, caches, datasets, and checkpoints live on art2's local disk (`/var/tmp/twtom/ml_final`, `scripts/env.sh`). Every command goes through `scripts/art2` (CPU) or `scripts/gpu_slot` (1 GPU, through a shared 2-slot gate); jobs **yield to other users** (`scripts/yield_watch.sh`) and long runs resume where they stopped.

```bash
CPUS=8 MEM=16G scripts/art2 uv sync --locked                                  # main environment
CPUS=8 MEM=16G scripts/art2 bash -c 'cd reranker && UV_PROJECT_ENVIRONMENT=$ML_ROOT/lv-venv uv sync --locked'
CPUS=8 MEM=16G scripts/art2 bash -c 'cd agent_server && UV_PROJECT_ENVIRONMENT=$AGENT_VENV uv sync --locked'
scripts/art2 uv run python -m spatial_sam3.data.prepare                       # subsets, splits, leakage check
scripts/gpu_slot uv run spatial-sam3 segment IMG "the dog on the left" -o mask.png --overlay ov.png
scripts/eval_official.sh all final                                           # official benchmarks (resumable)
scripts/latency.sh final                                                     # single-stream latency
scripts/agent_official.sh eval --concurrency 4                               # SAM3 Agent on the 200/split sample
scripts/agent_official.sh latency                                            # Agent single-stream latency
AGENT=sam3-agent-27b scripts/agent_official.sh eval --concurrency 4          # same with Qwen3.8-27B (4-bit)
AGENT=sam3-agent-27b scripts/agent_official.sh latency
scripts/art2 uv run python -m spatial_sam3.evaluation.g_table                 # A1 G table
```

## Checkpoints

| weights | where | sha256 |
|---|---|---|
| SAM3 `sam3.pt` | ModelScope mirror of `facebook/sam3` (identical to the gated Hugging Face file) → `$ML_ROOT/ckpt/sam3/sam3.pt` | `9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e` |
| SAM3-Sp LoRA (`control`) | **committed**: `checkpoints/sam3sp_control.pt` (2 MB); used automatically when `$ML_ROOT/ckpt/sam3sp/control.pt` (the training output) is absent | `683a7790d2e8c0dcc37baa2da08db03d6e53d1f0d73643632205e97707ef9af1` |
| LV-ft (`dim-full-fp32head`) | not committed (771 MB); regenerate with `lv_candidates --split train`, `--split dev`, then `scripts/gpu_slot reranker/lv_ft_job.sh` → `$ML_ROOT/lv/ckpt/dim-full-fp32head/final` | reference `model.safetensors`: `97bf1b821574fd54f10ee00db1290b9fdf5c2cd0406eb4ad5ec7e2e52bcc0d50` |
| Qwen3-VL-8B-Thinking | Hugging Face, revision `92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b` (pinned in `agent_server/serve.sh`) | — |
| Qwen3.8-27B, 4-bit GPTQ (community quant) | Hugging Face `palmfuture/Qwen3.8-27B-GPTQ-Int4`, revision `d85a556c59b2959d083d685a8d1db100f4aeb88d` (pinned in `scripts/agent_official.sh`) | — |
| Laya Vision | `thaitea/laya-vision` revision `f2fe3c1`, laya git `9e1e241` (pinned in `reranker/`) | — |

Regeneration is not bit-exact (fp16 kernels); expected dev ordinal + relative gIoU: SAM3-Sp 0.564 (`scripts/sam3sp_sweep.sh control`), LV-ft 0.480. All seeds are 0 and fixed in code.

## Scope

| In scope | Out of scope |
|---|---|
| Still images | Video / tracking |
| Absolute position (left/right/top/bottom/center) | Size comparisons (`the bigger tree`) |
| Ordinal (`second from left`, `rightmost`) | Depth (`the closest car`) |
| Relative to another object (`next to`, `behind`, `above`) | Non-spatial attribute reasoning beyond what SAM3 captures |
