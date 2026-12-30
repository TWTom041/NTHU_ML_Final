# Reproducing the results

All commands run from the repository root. Each step says what it needs, how long it took us, and what to expect. Runtimes are for one Tesla V100 (32 GB) and come from [experiments/LOG.md](../experiments/LOG.md).

| Goal | Steps | GPU time |
|---|---|---|
| Rebuild the tables from committed results | 1, 3 | none |
| Segment your own image | 1, 2a | seconds |
| Re-evaluate SAM 3 and SAM 3-Sp on the benchmarks | 1, 2, 5 | hours |
| Retrain SAM 3-Sp | 1, 2, 4b | about 1 h |
| Everything, including SAM 3 Agent | all | several days |

## What we checked

On 31 December 2026, in a fresh copy of the repository with an empty `ML_ROOT` on a machine without a visible GPU:

- `uv sync --locked` and `uv run pytest` succeed (packages came from a local cache).
- `scripts/download_data.sh --check` finds all three files at the expected sizes on servers that support resuming. On our existing files, the script verifies checksums and image count and downloads nothing. We resumed a small partial file, but did not repeat the full downloads.
- Step 2b, run on already downloaded raw files, recreates the committed splits, expression lists and summaries exactly.
- The commands in step 3 recreate the committed tables exactly.
- The CLI example in step 1 (default method) gives the committed mask (IoU 0.9999). No GPU was free, so we ran the same code on the CPU in fp32 through a temporary patch; the released CLI needs a CUDA GPU.

The GPU commands in steps 4 to 7 are the ones behind the committed results, run then through our cluster wrappers. We did not rerun them in this form.

## Our cluster wrappers, and what to use instead

`scripts/art2` and `scripts/gpu_slot` start a job on our Slurm node `art2`; `gpu_slot` also limits the project to two GPUs. Other files under `scripts/` call them, and `experiments/LOG.md` and the docstrings show commands in that form. **Outside our cluster, drop the wrapper and its variables:**

| In the log and docstrings | Elsewhere |
|---|---|
| `CPUS=8 MEM=48G scripts/gpu_slot uv run python -m X` | `uv run python -m X` |
| `GPUS=1 scripts/art2 uv run python -m X` | `uv run python -m X` |
| `scripts/eval_official.sh B M` | `uv run python -m spatial_sam3.evaluation.official B M` |
| `scripts/latency.sh M` | `uv run python -m spatial_sam3.evaluation.latency M` |
| `scripts/sam3sp_sweep.sh C` | `uv run python -m spatial_sam3.experiments.train_sam3sp --cond C` |
| `scripts/agent_official.sh ...` | see step 6 |

## 1. Install

You need Linux x86-64, an NVIDIA GPU, [`uv`](https://docs.astral.sh/uv/), `curl` and `unzip`. We used V100s, and the pinned PyTorch build (CUDA 12.6) is the newest that supports them. It does not support RTX 50-series GPUs, which need a newer build.

```bash
export ML_ROOT=$HOME/sam3sp     # set this in every shell
uv sync --locked                # 7 GB, in .venv
uv run pytest                   # 10 s, CPU
```

`ML_ROOT` holds weights, datasets, checkpoints and run files. Everything else is derived from it: `DATA_ROOT` defaults to `$ML_ROOT/data` and `SAM3_CKPT` to `$ML_ROOT/ckpt/sam3/sam3.pt`. **Do not source `scripts/env.sh`** unless you first edit it, because it sets the paths of our cluster.

| Disk space | |
|---|---:|
| Main environment | 7 GB |
| SAM 3 weights | 3.5 GB |
| COCO train2014 (twice that while unpacking) | 14 GB |
| Ref-L4 | 7 GB |
| Environment and two LLMs for SAM 3 Agent (step 6 only) | 45 GB |

After step 2a you can segment an image:

```bash
uv run spatial-sam3 segment results/official/p3_demo/trees/two_trees_a.jpg \
    "the tree on the left" -o mask.png --overlay overlay.png
```

Expected: `route=sam3 masks=1 scores=[0.854] area=9341px`, and a mask equal to `results/official/p3_demo/trees/two_trees_a_left_final_mask.png` up to a few pixels.

## 2. Download weights and data

### a. SAM 3 weights and COCO

```bash
scripts/download_data.sh --check    # optional: are the servers up, are the sizes right?
scripts/download_data.sh sam3       # weights only
scripts/download_data.sh coco       # images and annotations
```

An interrupted download continues when you rerun the command.

| File | Source | Check |
|---|---|---|
| `sam3.pt` | ModelScope mirror of `facebook/sam3` (the Hugging Face original needs an access request) | sha256 `9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e` |
| COCO train2014 images | cocodataset.org | size, zip checksums, 82,783 images |
| COCO train/val 2014 annotations | cocodataset.org | size, sha256 of `instances_train2014.json` |

If you have access on Hugging Face, you can put its `sam3.pt` at `$ML_ROOT/ckpt/sam3/sam3.pt` instead; it is the same file.

### b. RefCOCO, RefCOCO+, RefCOCOg, Ref-L4 and the splits

```bash
uv run python -m spatial_sam3.data.prepare           # needs the COCO annotations; downloads the rest
uv run python -m spatial_sam3.data.geosynth build    # template expressions; needs the COCO images
```

`prepare` downloads the four datasets from Hugging Face (Ref-L4 includes 3.5 GB of images), labels every expression with the word list `data/spatial_lexicon.txt`, builds the image-disjoint splits, and stops if any training or development image is also an evaluation image. Without downloads the two commands take 50 s and 16 s.

Expected: `Images: eval 6549, dev 2000, synthetic pool 22407. Leakage check passed.` ("synthetic pool" is our name for the training images.) Afterwards `git status data/` shows no change.

The code downloads the latest revision of each dataset. These are the ones we used, still the latest on 31 December 2026:

| Dataset | Revision |
|---|---|
| `jxu124/refcoco` | `9fba8200c5326e996f789191f095bd464ef1d09e` |
| `jxu124/refcocoplus` | `12e20b0b6039fbf656e89e2f26597e84c1037847` |
| `jxu124/refcocog` | `55319436ad54b9480cefda6b9d64397de92456dd` |
| `JierunChen/Ref-L4` | `d62c4f4e5f3a639b34adab34e5c8ffeb39f168c1` |

Our 211 hard expressions, with their COCO masks, are committed in [data/custom/](../data/custom/README.md).

## 3. Rebuild the tables without a GPU

These commands read only committed files, so they also work without step 2. They take about two minutes in total.

```bash
uv run python -m spatial_sam3.evaluation.summary            # results/official/summary.md
uv run python -m spatial_sam3.evaluation.g_table            # results/official/g_table.md (1 min)
uv run python -m spatial_sam3.experiments.sam3sp_summary    # results/sam3sp_summary.md
uv run python -m spatial_sam3.experiments.b1d_summary       # results/b1d_summary.md
uv run python -m spatial_sam3.data.geosynth report          # results/geosynth/report.md
uv run python paper/make_assets.py                          # figures and numbers of the paper
```

The comparison restricted to sessions that SAM 3 Agent completed has no module of its own. This recomputes it:

```bash
uv run python - <<'EOF'
import json
from statistics import mean
R = "results/official"
ours = {}
for b in ("refcoco-val", "refcoco-testA", "refcoco-testB", "refcoco+-val", "refcoco+-testA", "refcoco+-testB", "refcocog-val", "refcocog-test"):
    r = json.load(open(f"{R}/{b}/sam3sp.json"))["records"]
    ours |= {(b.rsplit("-", 1)[0], s): i for s, i in zip(r["sent_id"], r["iou"])}
for f in ("agent_sample", "agent_sample_27b"):
    r = json.load(open(f"{R}/{f}.json"))["records"]
    rows = [(a, ours[d, s], st) for d, s, a, st in zip(r["dataset"], r["sent_id"], r["iou"], r["status"])]
    for name, x in (("all", rows), ("completed", [t for t in rows if t[2] == "ok"])):
        print(f"{f:17s} {name:10s} n={len(x)}  Agent {mean(t[0] for t in x):.3f}  SAM 3-Sp {mean(t[1] for t in x):.3f}")
EOF
```

Expected:

| Agent | Sessions | n | Agent | SAM 3-Sp |
|---|---|---:|---:|---:|
| 8B | all (crashed = 0) | 1,600 | 0.550 | 0.618 |
| 8B | completed | 1,324 | 0.665 | 0.640 |
| 27B | all (crashed = 0) | 1,600 | 0.720 | 0.618 |
| 27B | completed | 1,530 | 0.753 | 0.627 |

## 4. Development experiments

These need step 2. They overwrite the committed files in `results/`; use `git diff` to compare and `git restore results` to undo. fp16 GPU kernels are not bit-exact, so expect small differences. Seeds are fixed (0).

"Ord. + rel." below is gIoU on the 3,217 ordinal and relative development expressions.

### a. What SAM 3 encodes

```bash
uv run python -m spatial_sam3.experiments.baseline_dev
uv run python -m spatial_sam3.experiments.b1b_probes extract
uv run python -m spatial_sam3.experiments.b1b_probes probe
uv run python -m spatial_sam3.experiments.b1c_patching
```

| Result | Expected |
|---|---|
| Plain SAM 3, ord. + rel. | 0.415 |
| Referent picked by the probe / SAM 3's score / chance | 0.764 / 0.724 / 0.316 |
| Median share of the direction effect through the fusion encoder | 0.97 to 1.00 |

One component at a time (12 runs, 2.5 h on two GPUs):

```bash
for c in text fusion decoder scoring; do for lr in 0.0001 0.0003 0.001; do
  uv run python -W ignore -m spatial_sam3.experiments.b1d_component_ft --component $c --loss multi --lr $lr
done; done
uv run python -m spatial_sam3.experiments.b1d_summary
```

Expected ord. + rel. at the best learning rate: text 0.497, fusion 0.486, decoder 0.447, scoring 0.444.

### b. Train SAM 3-Sp and its controls

One condition takes about 42 min of training and 12 min of evaluation, and training needs about 12 GB of GPU memory. SAM 3-Sp is the condition `control`.

`train_sam3sp` **does nothing if its result file exists**, and only evaluates if its checkpoint exists. To retrain, remove the committed result first:

```bash
rm results/sam3sp_control.json
uv run python -W ignore -m spatial_sam3.experiments.train_sam3sp --cond control
uv run python -m spatial_sam3.experiments.sam3sp_summary
```

The checkpoint goes to `$ML_ROOT/ckpt/sam3sp/control.pt`. From then on the CLI and the benchmarks use it instead of the committed `checkpoints/sam3sp_control.pt` (sha256 `683a7790d2e8c0dcc37baa2da08db03d6e53d1f0d73643632205e97707ef9af1`). An interrupted run resumes when restarted. `--seed N` trains another seed and writes `results/sam3sp_<condition>_sN.json`.

| `--cond` | Meaning | Ord. + rel. |
|---|---|---:|
| `control` | SAM 3-Sp: expressions as prompts, only the referent is correct, softmax loss | 0.564 |
| `exhaustive` | expressions, every instance of the category is correct, focal loss | 0.294 |
| `coord` | SAM 3-Sp plus positions in the fusion attention | 0.541 |
| `bidir` | SAM 3-Sp plus gated bidirectional text attention | 0.571 |
| `one_sigmoid` | expressions, only the referent is correct, focal loss | running |
| `concept` | category names, every instance is correct, focal loss | running |
| `control_nonspatial` | SAM 3-Sp trained without spatial expressions | running |

`--cond coord --ablate` and `--cond bidir --ablate` evaluate a trained condition with its added parameters set to zero. Expected: the same gIoU within 0.001.

### c. Swapped direction words and concept retention

These read checkpoints only from `$ML_ROOT/ckpt/sam3sp/`. If you did not retrain, copy the committed one there. `exhaustive` has to be trained first (step 4b).

```bash
mkdir -p $ML_ROOT/ckpt/sam3sp && cp -n checkpoints/sam3sp_control.pt $ML_ROOT/ckpt/sam3sp/control.pt
uv run python -m spatial_sam3.experiments.sam3sp_cf_probe plain sam3sp:control sam3sp:exhaustive
uv run python -m spatial_sam3.experiments.concept_retention plain control exhaustive
uv run python -m spatial_sam3.experiments.concept_retention --summarize
```

Expected share of correct answers that change when "left" and "right" (or "top" and "bottom") are swapped: SAM 3 83%, SAM 3-Sp 88%, `exhaustive` 17%. The concept retention result was not finished at the time of writing.

## 5. Benchmarks and latency

```bash
uv run python -W ignore -m spatial_sam3.evaluation.official all sam3,sam3sp,final
uv run python -W ignore -m spatial_sam3.evaluation.official full sam3,sam3sp
for m in sam3 sam3sp final; do uv run python -W ignore -m spatial_sam3.evaluation.latency $m; done
uv run python -m spatial_sam3.evaluation.g_table
uv run python -m spatial_sam3.data.geosynth report
```

- `all` is the spatial subset of every benchmark. It took 2.3 h for `final`; the RefCOCO/+/g and Ref-L4 part took 3.8 h for `sam3`. Expected numbers: the table in the [README](../README.md#results), and [results/official/summary.md](../results/official/summary.md) for `final`.
- `full` is the whole RefCOCO/+/g splits, for comparison with published numbers, and writes `results/official_full/`. It was still running at the time of writing.
- Both resume from `$ML_ROOT/runs/official/`. Delete that directory to start over.
- Expected median latency on a V100: 204 ms (`sam3`), 211 ms (`sam3sp`), 212 ms (`final`).

For a quick check, run one small benchmark, such as our 211 hard expressions: `... evaluation.official custom sam3,sam3sp` should give 0.467 and 0.487.

## 6. SAM 3 Agent

This runs the official agent loop on the 1,600 expressions of `data/agent_sample.csv`. An LLM server and SAM 3 share one GPU. The server script always sources `scripts/env.sh`, so **first set `ML_ROOT` and `UV_CACHE_DIR` in that file to your own paths**.

Terminal 1, the server for the 8B model. The first start installs vLLM and downloads the model:

```bash
GPU_UTIL=0.76 agent_server/serve.sh
```

For the 27B model instead:

```bash
export MODEL=palmfuture/Qwen3.8-27B-GPTQ-Int4 MODEL_REVISION=d85a556c59b2959d083d685a8d1db100f4aeb88d
export COMPILATION_CONFIG='{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY", "custom_ops": ["-gemma_rms_norm"]}'
GPU_UTIL=0.78 EXTRA_ARGS="--max-num-seqs 8" agent_server/serve.sh
```

Terminal 2, once `curl -sf localhost:8001/health` succeeds. Add `--agent sam3-agent-27b` to both `agent_official` commands for the 27B model:

```bash
uv run python -W ignore -m spatial_sam3.evaluation.agent_official eval --concurrency 4
uv run python -W ignore -m spatial_sam3.evaluation.agent_official latency
uv run python -m spatial_sam3.evaluation.g_table
```

| Agent | `eval` | `latency` | Expected gIoU | Crashed sessions | Median latency |
|---|---:|---:|---:|---:|---:|
| Qwen3-VL-8B-Thinking | 31 h | 9.8 h | 0.550 | 276 (17%) | 74.0 s |
| Qwen3.8-27B, 4-bit | 33 h | 6.9 h | 0.720 | 70 (4%) | 52.8 s |

Both commands resume from `$ML_ROOT/agent_runs/`.

## 7. Earlier approach: rules and rerankers on a frozen SAM 3

The paper does not use these methods, but [results/official/summary.md](../results/official/summary.md) lists them. `rules` and `rules-rel` need nothing extra: pass them to `evaluation.official`. The rerankers use a second environment:

```bash
(cd reranker && UV_PROJECT_ENVIRONMENT=$ML_ROOT/lv-venv uv sync --locked)
uv run python -W ignore -m spatial_sam3.experiments.lv_candidates --split dev      # 9 min
uv run python -W ignore -m spatial_sam3.experiments.lv_candidates --split train    # 54 min
reranker/lv_zs_job.sh        # zero-shot reranker
reranker/lv_ft_job.sh        # fine-tuned reranker, 45 min for the main run plus short trial runs
reranker/laya_text_job.sh    # text-only reranker, 100 min of training
```

Then evaluate `lv-zs`, `lvft-ordrel`, `laya-text-ft` and `hybrid` with `evaluation.official`. Expected development ord. + rel.: rules 0.435, zero-shot 0.308, fine-tuned 0.480, text-only 0.392. The fine-tuned reranker weights (771 MB) are not in the repository.

The rules that `final` adds to SAM 3-Sp were chosen on development data with `spatial_sam3.experiments.final_select eval` (1.8 h, needs the fine-tuned reranker): [results/final_select_dev.md](../results/final_select_dev.md).

## 8. Failure analysis and figures

```bash
uv run python -W ignore -m spatial_sam3.experiments.diagnose dump    # GPU, 24 min: saves all development masks
uv run python paper/make_qualitative.py                              # qualitative figures, from those masks
uv run python paper/make_assets.py                                   # all other figures
```

`uv run python -m spatial_sam3.experiments.diagnose analyze` rewrites `results/diagnose/`. It covers the rerankers and the Agent too, so it also needs step 7 and the Agent's development run (`scripts/agent_job.sh`, written for our cluster).
