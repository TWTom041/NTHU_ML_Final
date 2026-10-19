# Spatial SAM3

Make SAM3 respect spatial language in text prompts — fast.

## Problem

SAM3's promptable concept segmentation grounds the *noun phrase* well but largely ignores spatial qualifiers. Prompting `the tree on the left` on an image with two trees returns **both** trees.

The official fix, [**SAM3 Agent**](https://github.com/facebookresearch/sam3/blob/main/sam3/agent/agent_core.py), wraps SAM3 in a tool-calling loop driven by an MLLM (default: Qwen3-VL-8B-Thinking). The MLLM rewrites the query into a simple noun phrase, calls SAM3, inspects numbered mask overlays (optionally one extra MLLM call per mask), and selects the referent. All spatial reasoning happens in the MLLM; SAM3 never sees the spatial words. It works, but costs several long generations per query.

## Goal

Recover most of SAM3 Agent's accuracy on spatial referring expressions at **≥ 5× lower latency**. Two tracks attack this from opposite ends:

- **Track A — Selector**: keep SAM3 frozen; replace the MLLM loop with a parser, geometry rules, and a small **decision model** that picks masks in one forward pass.
- **Track B — Model**: find *where* inside SAM3 the spatial words get lost, redesign that component, and fine-tune a new model (**SAM3-Sp**) that understands them natively.

The headline targets can be met by either track or a combination (e.g. SAM3-Sp as the candidate generator for Track A).

## Track A — Selector

```mermaid
flowchart LR
    P[Prompt] --> Parse[Expression parser]
    Parse -->|target + anchor phrases| SAM3[SAM3]
    SAM3 --> C[Candidate masks]
    Parse -->|relation| Route{Router}
    C --> Route
    Route -->|absolute / ordinal| Rules[Geometry rules]
    Route -->|relative / unresolved| LV[Laya Vision reranker]
    Rules --> Out[Selected mask set]
    LV --> Out
```

| SAM3 Agent (MLLM) step | Our replacement |
|---|---|
| Rewrite query → noun phrase for SAM3 | **Parser**: target phrase, relation type, optional anchor phrase |
| `examine_each_mask` + `select_masks_and_return` | **Geometry rules** (absolute, ordinal) and **[Laya Vision](https://github.com/r33drichards/laya-vision)** reranker (relative-to-object, unresolved cases) |
| Retry with a new phrase | Fixed fallback (e.g. bare head noun) |

### The reranker: Laya Vision

Laya Vision is a ~201M-parameter non-autoregressive decision model (SmolVLM-256M backbone) that takes an image plus text and returns calibrated typed answers (`choice` / `noul` / `score`) in one forward pass. We ask one `noul` question per candidate — "is mask *i* the referent of the query?" — and keep candidates above a tuned threshold. This mirrors the agent's per-mask accept/reject step and handles one, several, or zero referents.

Variants evaluated:

| Variant | Description |
|---|---|
| **LV-zs** | Off-the-shelf `thaitea/laya-vision`, zero-shot |
| **LV-ft** | Laya Vision fine-tuned on SAM3 Agent pseudo-labels (synthetic train split) |
| **Laya-text-ft** (ablation) | Text-only [Laya](https://huggingface.co/convaiinnovations/laya) fine-tuned on candidate geometry serialized as JSON — measures what pixels add over geometry |

Not used: **Jev** (TypeSafe) — hosted paid API, text-only input, not fine-tunable, ~250 ms per call.

## Track B — Model (SAM3-Sp)

SAM3 has no LM head. Its text path is:

```mermaid
flowchart LR
    T[Prompt tokens] --> TE["L1 Text encoder<br/>CLIP-style, causal, 32 tokens"]
    TE --> F["L2 Fusion encoder<br/>6 layers: image tokens<br/>cross-attend to text tokens"]
    I[Image] --> VE[Vision encoder] --> F
    F --> D["L3 DETR decoder<br/>200 queries + presence token<br/>score = query · mean-pooled text"]
    D --> M[Mask head]
```

Spatial information could be lost at the text encoder (L1), ignored by the fusion encoder's image→text cross-attention (L2), or reach the decoder but be lost when each query is scored independently against a single mean-pooled text vector (L3) — or the architecture is fine and SAM3's training objective, which rewards returning *every* instance of a concept (L4), is the cause.

1. **Diagnose** with four independent experiments at every stage boundary: prompt sensitivity (`X` vs `X on the left` vs `X on the right`), counterfactual feature similarity + linear probes, activation patching, and component-isolated LoRA fine-tuning with matched parameter budgets. A location is accepted when ≥ 2 experiments agree.
2. **Redesign** the diagnosed component — e.g. bidirectional text attention or a stronger language encoder (L1), coordinate-aware fusion (L2), token-level scoring plus a relational query module with box-geometry encodings and a referring head (L3), or referring/counterfactual losses (L4).
3. **Fine-tune** SAM3-Sp on RefCOCO-family train GT plus synthetic data, and compare against SAM3 fine-tuned on the same data *without* the redesign, to separate the architecture's contribution from the data's.

Bar: SAM3-Sp beats plain SAM3 on every RefCOCO/+/g spatial split.

## Development workflow

Both tracks develop through a sequence of **gates**, each with a measurable expectation on a dev split. When a gate fails, we don't guess: every failure is attributed to a pipeline stage, the largest bucket is inspected, a cheap probe tests the suspected cause, and only then a fix is applied and the gate re-run. Every iteration is recorded in `experiments/LOG.md`.

```mermaid
flowchart LR
    G[Run gate on dev] -->|pass| N[Next gate]
    G -->|fail| A[Attribute failures to stages]
    A --> I[Inspect largest bucket]
    I --> H[Hypothesis + cheap probe]
    H -->|confirmed| F[Fix]
    H -->|refuted| I
    F --> L[Log entry] --> G
```

Gates, failure buckets, and the symptom → probe → fix catalog are defined in [SPEC.md §5](SPEC.md#5-development-workflow).

## Scope

| In scope | Out of scope |
|---|---|
| Still images | Video / tracking |
| Absolute position (left/right/top/bottom/center) | Size comparisons (`the bigger tree`) |
| Ordinal (`second from left`, `rightmost`) | Depth (`the closest car`) |
| Relative to another object (`next to`, `behind`, `above`) | Non-spatial attribute reasoning beyond what SAM3 + the selectors capture |
| Redesigning/fine-tuning SAM3's text, fusion, decoder parts | Fine-tuning SAM3's vision encoder (not required) |

## What you get

- **Python package + CLI** — segment an image from a spatial prompt, writing the selected mask; `--method` picks the pipeline.
- **SAM3-Sp checkpoint** and the diagnosis study (scripts, figures) behind its design.
- **Evaluation scripts** — reproducible results tables (accuracy and latency, every method) on RefCOCO/+/g and Ref-L4 spatial subsets, a hand-labeled failure set, and a SAM3 Agent–generated synthetic test split.
- **Diagnosis tooling** — failure attribution by pipeline stage, sliced metrics, failure galleries.
- **Experiment log** — every gate run, hypothesis, probe, and fix.
- **Report** — conference-style LaTeX PDF (both tracks, diagnosis findings, experiments, ablations, latency, failure analysis).

## Datasets

| Set | Use |
|---|---|
| RefCOCO / RefCOCO+ / RefCOCOg — spatial subset (official val/test) | Main benchmark |
| Ref-L4 — spatial subset | Long, complex expressions |
| Custom hand-labeled set | Curated cases where SAM3 visibly fails |
| Synthetic (SAM3 Agent pseudo-labels) | Image-disjoint train / dev / test splits |
| RefCOCO / RefCOCO+ / RefCOCOg train (eval-image-disjoint) | Track B fine-tuning (GT) |
| Dev split (held-out RefCOCO-family train images, with GT) | All tuning, diagnosis, and gate checks |

## Hardware and environment

- Slurm partition `gpu`, node `art2`, **at most 2 V100s**.
- V100 (sm70): no bf16, no FlashAttention 2/3 → fp16/fp32 only.
- SAM3 is 848M parameters; Track B fine-tuning fits ≤ 2 V100s via frozen vision encoder, LoRA, and activation checkpointing as needed.
- Python 3.12 (SAM3 requirement), managed with `uv`; PyTorch **cu126** wheels (cu128 wheels drop Volta from PyTorch 2.11).
- SAM3 Agent's MLLM (Qwen3-VL-8B-Thinking) is served by vLLM 0.19.1 from the separate `agent_server/` uv project — the last vLLM wheel that runs on Volta.

## Running

`/home` is NFS-shared and nearly full, so the venvs, caches, datasets, and checkpoints live on art2's local disk (`/var/tmp/twtom/ml_final`, configured in `scripts/env.sh`). Every command goes through `scripts/art2`, which runs it on art2 inside the project environment. Jobs **yield to other users**: `scripts/yield_watch.sh` runs inside every job and cancels it as soon as another user's job is pending on the `gpu` partition; long experiments are resumable, so re-running the same command continues where it stopped.

```bash
CPUS=8 MEM=16G scripts/art2 uv sync                                          # environment
scripts/art2 uv run python -m spatial_sam3.data.prepare                       # subsets, splits, leakage check
GPUS=1 MEM=48G scripts/art2 uv run python -m spatial_sam3.experiments.g0_precision
GPUS=1 MEM=48G scripts/art2 uv run python -m spatial_sam3.experiments.baseline_dev
TIME=240 scripts/agent_job.sh --per-cell 3 --concurrency 4 --tag pilot      # SAM3 Agent (2 GPUs)
```

SAM3 weights: `sam3.pt` from the ModelScope mirror of `facebook/sam3` (sha256 identical to Hugging Face); the Hugging Face repo is gated.

## Status

Week 1 in progress: environment, data, plain-SAM3 baseline, and diagnosis experiment B1(a) done. Running log and findings: [experiments/LOG.md](experiments/LOG.md). Completion criteria: [SPEC.md](SPEC.md).
