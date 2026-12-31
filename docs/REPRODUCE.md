# Reproducing the results

All commands run from the repository root. Each step says what it needs, how long it took us, and what to expect. Unless a step says otherwise, runtimes are for one Tesla V100 (32 GB). They come from [experiments/LOG.md](../experiments/LOG.md), the result files and our job logs.

| Goal | Steps | GPU time |
|---|---|---|
| Rebuild the tables from committed results | 1, 3 | none |
| Segment your own image | 1, 2a | seconds, or under a minute on a CPU |
| Re-evaluate SAM 3 and SAM 3-Sp on the benchmarks | 1, 2, 5 | hours |
| Retrain SAM 3-Sp | 1, 2, 4b | about 1 h |
| Everything, including SAM 3 Agent | all | several days |

## What we checked

On 31 December 2026, in a fresh copy of the repository with an empty `ML_ROOT` on a machine without a visible GPU:

- `uv sync --locked` and `uv run pytest` succeed (packages came from a local cache).
- `scripts/download_data.sh --check` finds all three files at the expected sizes on servers that support resuming. On our existing files, the script verifies checksums and image count and downloads nothing. We resumed a small partial file, but did not repeat the full downloads.
- Step 2b, run on already downloaded raw files, recreates the committed splits, expression lists and summaries exactly.
- The commands in step 3 recreate the committed tables exactly.

On the same day, in our working copy with the weights in place, also without a GPU:

- The CLI example in step 1 with `--device cpu` gives the committed mask up to one pixel (IoU 0.9999), with `--method sam3sp` and with the default method.
- The three files in `requirements/` install (with the CPU build of PyTorch), and the modules that use them start in their environments. The code of SSP-SAM and EVF-SAM imports at the commits given in step 5c.

Also on that day, in another fresh copy with a new environment from `uv.lock`, on a V100:

- The main training run (`train_sam3sp --cond control`, step 4b) from scratch, with the raw data and SAM 3 weights linked in. It took 50 min including evaluation and gave 0.570 on ordinal and relative expressions and an instance choice of 0.700. The released model has 0.564 and 0.692 (result files: `results/reruns/sam3sp_control_fresh_copy.json` and `results/sam3sp_control.json`); the standard deviation between seeds is 0.010 and 0.012. Training is therefore repeatable but not bit-identical.

The other GPU commands in steps 4 to 8 are the ones behind the committed results, run then through our cluster wrappers. We did not rerun them in this form, but we checked that every command is accepted by its program. The downloads and the weight conversion in step 5c are also rewritten from what we ran and not rerun.

## Which GPU produced which result

| GPU | Results |
|---|---|
| Tesla V100 (PyTorch 2.14.1, CUDA 12.6) | Everything not listed below, including the released model, the spatial benchmarks and all timings; the three seeds of `control_all` (`results/sam3sp_control_all*.json`) |
| RTX 5090 (PyTorch 2.14.1, CUDA 13.0) | The comparison of training variants in `results/gpu4/` except the runs in the next row, the second detector (4c), and the full official splits (5b) |
| Radeon R9700 (PyTorch 2.14.1, ROCm 7.2) | In `results/gpu4/`: seeds 3 and 4 of `sam3loss_one`, and seeds 1 to 4 of `sam3loss_one_cls100` |

The GPU type makes little difference. The same training run (SAM 3-Sp, seed 0) gives 0.564 on a V100 and 0.566 on an RTX 5090. Plain SAM 3 evaluated on the R9700 has the same outcome as on the V100 for 99.7% of the 9,865 development expressions. The second detector did not train on the R9700: it crashed in the backward pass.

## Our cluster wrappers, and what to use instead

`scripts/art2` and `scripts/gpu_slot` start a job on our Slurm node `art2`; `gpu_slot` also limits the project to two GPUs. Other files under `scripts/` call them, and `experiments/LOG.md` and the docstrings show commands in that form. The log also uses older names for some modules and result files; see [below](#older-names-in-the-log). **Outside our cluster, drop the wrapper and its variables:**

| In the log and docstrings | Elsewhere |
|---|---|
| `CPUS=8 MEM=48G scripts/gpu_slot uv run python -m X` | `uv run python -m X` |
| `GPUS=1 scripts/art2 uv run python -m X` | `uv run python -m X` |
| `scripts/eval_official.sh B M` | `uv run python -m spatial_sam3.evaluation.official B M` |
| `scripts/latency.sh M` | `uv run python -m spatial_sam3.evaluation.latency M` |
| `scripts/sam3sp_sweep.sh C` | `uv run python -m spatial_sam3.experiments.train_sam3sp --cond C` |
| `scripts/agent_official.sh ...` | see step 6 |

### Older names in the log

We renamed these on 31 December 2026. The log keeps the old names. Result files were renamed in the same way; cached files under `$ML_ROOT` were not.

| Name in the log | Name now |
|---|---|
| `b1a_prompt_sensitivity` | `prompt_sensitivity` |
| `b1b_probes` | `linear_probes` |
| `b1c_patching`, `b1c_ordinal` | `activation_patching`, `activation_patching_ordinal` |
| `b1d_component_ft`, `b1d_summary` | `component_ft`, `component_ft_summary` |
| `results/b1d_<component>_...json` | `results/component_ft_<component>_...json` |
| `g0_precision` | `precision_check` |
| `p3_demo`, `p3_trees` | `demo_two_instances`, `demo_trees` (results in `results/official/demo/`) |
| `results/diagnose/track_a.md` | `results/diagnose/selectors.md` |

## 1. Install

You need Linux x86-64, [`uv`](https://docs.astral.sh/uv/), `curl` and `unzip`, and an NVIDIA GPU for everything except steps 1 to 3. The pinned PyTorch build (CUDA 12.6) is the newest that supports our V100s. It does not support RTX 50-series GPUs; see [newer GPUs](#newer-gpus) below.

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
| Each further environment (steps 4c, 4d, 5c) | about 7 GB |

After step 2a you can segment an image:

```bash
uv run spatial-sam3 segment results/official/demo/trees/two_trees_a.jpg \
    "the tree on the left" -o mask.png --overlay overlay.png
```

Expected: `route=sam3 masks=1 scores=[0.854] area=9341px`, and a mask equal to `results/official/demo/trees/two_trees_a_left_final_mask.png` up to a few pixels.

Without a GPU, add `--device cpu`. It runs in fp32, took us about 45 s on four CPU cores, most of it loading and encoding the image, and needs about 8 GB of memory. The methods with a reranker (step 7) and all experiments need a GPU.

### Newer GPUs

For an RTX 50-series or a recent AMD GPU, build a second environment from the same locked versions with another PyTorch build. This is how we ran the RTX 5090 and R9700 jobs:

```bash
uv venv --python 3.12 $ML_ROOT/venv-new
source $ML_ROOT/venv-new/bin/activate
uv pip install --torch-backend cu130 torch==2.14.1 torchvision==0.29.1    # AMD: --torch-backend rocm7.2
uv export --locked --no-dev --no-emit-project --no-hashes --no-annotate --no-header \
    | grep -vE '^(torch|nvidia|cuda|triton)' > $ML_ROOT/requirements-new.txt
uv pip install -r $ML_ROOT/requirements-new.txt
export PYTHONPATH=$PWD/src
```

In this environment, write `python -m ...` wherever this guide says `uv run python -m ...`; `uv run` would switch back to the CUDA 12.6 environment.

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

The code downloads exactly the dataset revisions we used:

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
uv run python -m spatial_sam3.evaluation.image_intervals    # results/official/image_intervals.md; needs the datasets of step 2b
uv run python -m spatial_sam3.experiments.sam3sp_summary    # results/sam3sp_summary.md
uv run python -m spatial_sam3.experiments.component_ft_summary       # results/component_ft_summary.md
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

These need step 2. They overwrite the committed files in `results/`; use `git diff` to compare and `git restore results` to undo. fp16 GPU kernels are not bit-exact, so expect small differences. The seed is 0 unless a command sets another.

"Ord. + rel." below is gIoU on the 3,217 ordinal and relative development expressions. "Instance choice" is measured on the same expressions: when the answer is an object of the right category, how often it is the right one.

### a. What SAM 3 encodes

```bash
uv run python -m spatial_sam3.experiments.baseline_dev
uv run python -m spatial_sam3.experiments.linear_probes extract
uv run python -m spatial_sam3.experiments.linear_probes probe
uv run python -m spatial_sam3.experiments.activation_patching    # left/right, top/bottom
uv run python -m spatial_sam3.experiments.activation_patching_ordinal     # leftmost, second from the left, next to
```

The two patching runs take a few minutes each. Their network outputs are cached in `$ML_ROOT/features/`; delete that directory to compute them again.

| Result | Expected |
|---|---|
| Plain SAM 3, ord. + rel. | 0.415 |
| Referent picked by the probe / SAM 3's score / chance | 0.764 / 0.724 / 0.316 |
| Median share of the effect of a direction word that passes through the fusion encoder | 0.98 to 1.01 |
| The same for the decoder and for the scoring head | at most 0.02 each |
| Exchanging the words in the fusion encoder alone switches the choice | in 99.4 to 100% of the cases where the two prompts disagree |
| "The second X from the left/right": right object / outermost object / chance | 0.419 / 0.199 / 0.209 |

Result files: `results/baseline_dev.*`, `results/linear_probes.*`, `results/activation_patching.*`, `results/activation_patching_ordinal.*`.

One component at a time (12 runs, 2.5 h on two GPUs):

```bash
for c in text fusion decoder scoring; do for lr in 0.0001 0.0003 0.001; do
  uv run python -W ignore -m spatial_sam3.experiments.component_ft --component $c --loss multi --lr $lr
done; done
uv run python -m spatial_sam3.experiments.component_ft_summary
```

Expected ord. + rel. at the best learning rate: text 0.497, fusion 0.486, decoder 0.447, scoring 0.444.

### b. Ways of fine-tuning

This is the paper's comparison of training variants. SAM 3-Sp is the condition `control`. Every condition trains the same number of steps on the same images; training needs about 12 GB of GPU memory.

| | V100 | R9700 | RTX 5090 |
|---|---:|---:|---:|
| Training, one run | 42 min | 25 to 30 min | 11 min |

Evaluation comes on top (12 min on a V100).

`train_sam3sp` **stops with an error if its result file exists**, and only evaluates if its checkpoint exists. To retrain SAM 3-Sp, remove the committed result first:

```bash
rm results/sam3sp_control.json
uv run python -W ignore -m spatial_sam3.experiments.train_sam3sp --cond control
uv run python -m spatial_sam3.experiments.sam3sp_summary
```

The checkpoint goes to `$ML_ROOT/ckpt/sam3sp/control.pt`. From then on the CLI and the benchmarks use it instead of the committed `checkpoints/sam3sp_control.pt` (sha256 `683a7790d2e8c0dcc37baa2da08db03d6e53d1f0d73643632205e97707ef9af1`). An interrupted run resumes when restarted.

- `--seed N` sets the initial weights and the order of the training samples.
- `--lr-scale X` multiplies every learning rate by X.
- The result file is `results/sam3sp_<condition>[_lr<X>][_s<N>].json`. The parts for scale 1 and seed 0 are left out.

The runs in the paper's table are in `results/gpu4/`, because we trained them on another machine and copied them there. `paper/make_assets.py` reads them from that directory. This trains all of them. `--skip-existing` passes over runs whose result file is already in `results/`; that includes a few committed V100 runs, such as `control` seeds 0 and 1, so move `results/sam3sp_*.json` away first to train everything:

```bash
train="uv run python -W ignore -m spatial_sam3.experiments.train_sam3sp --skip-existing"
for s in 0 1 2; do
  for c in control one_sigmoid control_nonspatial control_all exhaustive; do $train --cond $c --seed $s; done
  for c in sam3loss_names sam3loss_all; do $train --cond $c --lr-scale 0.03 --seed $s; done
done
for s in 0 1 2 3 4; do
  for c in sam3loss_one sam3loss_one_cls100; do $train --cond $c --seed $s; done
done
```

Expected, as mean ± standard deviation over the seeds (SAM 3 without fine-tuning: 0.415 and 0.600):

| `--cond` | Prompts | Correct answer | Loss | Rate scale | Seeds | Ord. + rel. | Instance choice |
|---|---|---|---|---:|---:|---:|---:|
| `control` | expressions | the referent | softmax (ours) | 1 | 3 | 0.561 ± 0.010 | 0.689 ± 0.012 |
| `one_sigmoid` | expressions | the referent | focal | 1 | 3 | 0.542 ± 0.008 | 0.666 ± 0.009 |
| `control_nonspatial` | expressions without spatial words | the referent | softmax (ours) | 1 | 3 | 0.517 ± 0.009 | 0.638 ± 0.005 |
| `control_all` | expressions | every instance | softmax, as `control` | 1 | 3 | 0.416 ± 0.016 | 0.503 ± 0.022 |
| `exhaustive` | expressions | every instance | focal | 1 | 3 | 0.331 ± 0.010 | 0.402 ± 0.014 |
| `sam3loss_one_cls100` | expressions | the referent | SAM 3's, score weight 100 | 1 | 5 | 0.506 ± 0.020 | 0.629 ± 0.021 |
| `sam3loss_one` | expressions | the referent | SAM 3's, score weight 20 | 1 | 5 | 0.489 ± 0.013 | 0.608 ± 0.017 |
| `sam3loss_names` | category names | every instance | SAM 3's, score weight 20 | 0.03 | 3 | 0.424 ± 0.001 | 0.599 ± 0.002 |
| `sam3loss_all` | expressions | every instance | SAM 3's, score weight 20 | 0.03 | 3 | 0.358 ± 0.005 | 0.494 ± 0.007 |

**Learning rates.** The rates were tuned for `control`. To be fair to the runs with SAM 3's own loss, we tried several scales with seed 0, kept the one with the best ord. + rel. gIoU, and trained the other seeds with it:

| `--cond` | Scale 1 | 0.1 | 0.03 | Best |
|---|---:|---:|---:|---:|
| `sam3loss_one` | 0.470 | 0.434 | 0.419 | 1 (scale 3 diverges) |
| `sam3loss_names` | 0.391 | 0.424 | 0.424 | 0.03 |
| `sam3loss_all` | 0.316 | 0.331 | 0.361 | 0.03 |
| `sam3loss_names_cls100` | 0.364 | not run | 0.421 | 0.03 |
| `sam3loss_all_cls100` | 0.313 | not run | 0.368 | 0.03 |

The last two rows raise the score weight to 100 for the runs that accept every instance (one seed). The condition `concept` trains on category names with the focal loss (0.384 ± 0.005, three seeds). The paper leaves it out, because it is not a faithful copy of SAM 3's own training; `sam3loss_names` is.

The other conditions with several rates, also with seed 0 (ord. + rel. gIoU / instance choice). The table above uses scale 1 for them. The runs at other scales were trained on V100s; result files `results/sam3sp_<cond>_lr<scale>.json`:

| `--cond` | Scale 3 | 1 | 0.3 | 0.1 | 0.03 |
|---|---:|---:|---:|---:|---:|
| `one_sigmoid` | 0.530 / 0.655 | 0.547 / 0.667 | 0.508 / 0.634 | not run | not run |
| `control_all` | not run | 0.398 / 0.478 | not run | 0.392 / 0.487 | 0.417 / 0.561 |
| `exhaustive` | not run | 0.322 / 0.391 | not run | 0.356 / 0.443 | 0.394 / 0.535 |

With every instance accepted, instance choice stays below that of SAM 3 (0.600) at every rate.

**Architectural additions.** One seed each, on a V100, where `control` reaches 0.564:

| `--cond` | Meaning | Ord. + rel. | Instance choice |
|---|---|---:|---:|
| `coord` | SAM 3-Sp plus positions in the fusion attention | 0.541 | 0.660 |
| `bidir` | SAM 3-Sp plus gated bidirectional text attention | 0.571 | 0.701 |

`--cond coord --ablate` and `--cond bidir --ablate` evaluate a trained condition with its added parameters set to zero. Expected: 0.542 and 0.571. Tables: [results/sam3sp_summary.md](../results/sam3sp_summary.md).

### c. Second detector

This repeats the comparison on Grounding DINO (tiny). It needs step 2 and its own environment, because it uses a newer `transformers`. We used one RTX 5090 per run, about 31 min of training for each run on expressions and 11 min for each on category names.

```bash
uv venv --python 3.12 $ML_ROOT/venv-second
uv pip install -p $ML_ROOT/venv-second --torch-backend cu130 -r requirements/second_detector.txt    # RTX 5090; not tried on a V100
export PYTHONPATH=$PWD/src
$ML_ROOT/venv-second/bin/hf download IDEA-Research/grounding-dino-tiny \
    --revision a2bb814dd30d776dcf7e30523b00659f4f141c71 --local-dir $ML_ROOT/m

second="$ML_ROOT/venv-second/bin/python -W ignore -m spatial_sam3.experiments.second_model"
$second baseline
$second probe
for lr in 1e-4 3e-4 1e-3 3e-3; do                              # learning-rate check, 500 steps each
  $second train --cond control --lr $lr --steps 500 --eval-images 300 --name lr_$lr
done
for c in control one_sigmoid concept exhaustive; do
  for s in 0 1 2; do $second train --cond $c --lr 1e-3 --seed $s --name ${c}_lr1e-3_s$s; done
  $second train --cond $c --lr 3e-4 --seed 0 --name ${c}_lr3e-4_s0
done
$second train --cond one_sigmoid --lr 3e-4 --seed 1 --name one_sigmoid_lr3e-4_s1
$second report
```

The names passed with `--name` are ours; the report reads the settings from the files in `$ML_ROOT/runs/`. A run is skipped if its file exists.

Expected at rate 1e-3, three seeds, box IoU:

| `--cond` | Prompts and correct answer | Ord. + rel. | Instance choice |
|---|---|---:|---:|
| not fine-tuned | | 0.366 | 0.454 |
| `control` | expressions, the referent, softmax loss | 0.521 | 0.610 |
| `one_sigmoid` | expressions, the referent, focal loss | 0.415 | 0.549 |
| `concept` | category names, every instance, focal loss | 0.370 | 0.454 |
| `exhaustive` | expressions, every instance, focal loss | 0.359 | 0.421 |

The linear probe picks the referent in 0.594 of its test cases, the untrained model's own score in 0.489. Result file: [results/second_model.md](../results/second_model.md).

### d. Attention sink and the eSAM edit

This measures how much attention SAM 3 pays to the start-of-text token, and compares SAM 3 with and without the attention edit of eSAM under several read-out rules. The edit is our own reimplementation. One V100.

The edit needs heatmaps from CLIPSeg and the head noun of each expression from spaCy. Only the first command below uses the extra environment:

```bash
uv venv --python 3.12 $ML_ROOT/venv-clipseg
uv pip install -p $ML_ROOT/venv-clipseg --torch-backend cu126 -r requirements/clipseg.txt
PYTHONPATH=$PWD/src $ML_ROOT/venv-clipseg/bin/python -m spatial_sam3.experiments.attention_sink prepare dev val

sink="uv run python -W ignore -m spatial_sam3.experiments.attention_sink"
$sink measure plain plain@names plain+clipseg control control_s1 exhaustive exhaustive_s2    # 35 min for 11 models
$sink measure plain plain+clipseg --split val
$sink val plain plain+uniform plain+clipseg plain+boost_only plain+start_only                # 54 min
$sink dev plain plain+uniform plain+clipseg plain+boost_only plain+start_only \
          control control+uniform control+clipseg control+boost_only control+start_only
$sink report                                                                                 # CPU
```

`control`, `exhaustive` and their seeds (`control_s1`, `exhaustive_s2`) are checkpoints in `$ML_ROOT/ckpt/sam3sp/`: train them with step 4b, or leave them out of `measure`. Step 4e shows how to use the committed checkpoint as `control`. Per-expression output goes to `$ML_ROOT/attention_sink/`; `val` and `dev` resume from there. We ran an older setup with the same `transformers`, `spacy` and spaCy model versions, installed next to the main environment.

| Result | Expected |
|---|---|
| Share of attention on the start token: SAM 3 | 0.503 |
| The same: SAM 3-Sp, two seeds | 0.575, 0.538 |
| The same: every instance correct, two seeds | 0.619, 0.649 |

cIoU / gIoU on all 10,834 expressions of RefCOCO val, in %:

| Read-out | SAM 3 | SAM 3 + edit |
|---|---:|---:|
| Best mask above 0.5 | 40.0 / 37.1 | 49.1 / 49.0 |
| Best mask above 0.15 | 47.4 / 46.8 | 53.4 / 55.7 |
| Best mask above 0.15, then retry with the head noun (as published) | 48.9 / 52.9 | 53.6 / 58.6 |
| Best query, always | 54.9 / 61.0 | 55.4 / 62.5 |

On ord. + rel. development expressions the edit changes instance choice from 0.600 to 0.586. Result file: [results/attention_sink.md](../results/attention_sink.md). `report` overwrites it and drops its last section, which we wrote by hand.

### e. Swapped words, finding every instance, adapter switched off

These read checkpoints only from `$ML_ROOT/ckpt/sam3sp/`. If you did not retrain, copy the committed one there. The other conditions have to be trained first (step 4b); leave out those you do not have. One V100.

```bash
mkdir -p $ML_ROOT/ckpt/sam3sp && cp -n checkpoints/sam3sp_control.pt $ML_ROOT/ckpt/sam3sp/control.pt
uv run python -m spatial_sam3.experiments.sam3sp_cf_probe plain sam3sp:control sam3sp:exhaustive
uv run python -m spatial_sam3.experiments.concept_retention plain control exhaustive             # 26 min
uv run python -m spatial_sam3.experiments.concept_retention sam3loss_names sam3loss_one          # 19 min
uv run python -m spatial_sam3.experiments.concept_retention --summarize                          # CPU
uv run python -m spatial_sam3.experiments.lora_off_switch control
```

**Swapped words.** Expected share of correct answers that change when "left" and "right" (or "top" and "bottom") are swapped: SAM 3 83%, SAM 3-Sp 88%, `exhaustive` 17%. Result file: `results/sam3sp_cf_probe.json`.

**Finding every instance.** 6,879 prompts with a plain category name, at SAM 3's threshold of 0.5. The two `sam3loss` checkpoints are those trained at rate scale 1. Result file: [results/concept_retention.md](../results/concept_retention.md).

| Model | Precision | Recall | F1 | AP at IoU 0.5 | Masks per prompt |
|---|---:|---:|---:|---:|---:|
| SAM 3 | 0.705 | 0.771 | 0.737 | 0.776 | 3.1 |
| SAM 3-Sp | 0.013 | 0.367 | 0.024 | 0.055 | 77.4 |
| `sam3loss_names` | 0.633 | 0.821 | 0.715 | 0.790 | 3.6 |
| `sam3loss_one` | 0.655 | 0.656 | 0.656 | 0.664 | 2.7 |

After removing repeated masks, SAM 3-Sp reaches a precision of 0.756 and an F1 of 0.490.

**Adapter switched off.** The check sets the trained adapter to zero and compares all outputs with those of plain SAM 3 on 20 images and 113 prompts. Expected: `"bit_identical": true` for `lora_zeroed`, with a largest difference of 0. Result file: [results/lora_off_switch.json](../results/lora_off_switch.json). `tests/test_lora.py` checks the same property on a small network without a GPU.

## 5. Benchmarks and latency

### a. Spatial expressions and latency

```bash
uv run python -W ignore -m spatial_sam3.evaluation.official all sam3,sam3sp,final
for m in sam3 sam3sp final; do uv run python -W ignore -m spatial_sam3.evaluation.latency $m; done
uv run python -m spatial_sam3.evaluation.g_table
uv run python -m spatial_sam3.data.geosynth report
```

- `all` is the spatial subset of every benchmark. It took 2.3 h for `final`; the RefCOCO/+/g and Ref-L4 part took 3.8 h for `sam3`. Expected numbers: the table in the [README](../README.md#results), and [results/official/summary.md](../results/official/summary.md) for `final`.
- It resumes from `$ML_ROOT/runs/official/`. Delete that directory to start over.
- Expected median latency on a V100: 204 ms (`sam3`), 211 ms (`sam3sp`), 212 ms (`final`).

For a quick check, run one small benchmark, such as our 211 hard expressions: `... evaluation.official custom sam3,sam3sp` should give 0.467 and 0.487.

### b. Full official splits

All expressions of the RefCOCO/+/g splits, for comparison with published numbers. We ran this on an RTX 5090, about 18 min per method.

```bash
uv run python -W ignore -m spatial_sam3.evaluation.official full sam3,sam3sp
```

Expected cIoU in %; result files in `results/official_full/`:

| | RefCOCO val / testA / testB | RefCOCO+ val / testA / testB | RefCOCOg val / test |
|---|---:|---:|---:|
| SAM 3 | 54.9 / 59.0 / 52.1 | 43.1 / 49.8 / 36.6 | 55.5 / 54.4 |
| SAM 3-Sp | 70.2 / 74.3 / 64.5 | 56.6 / 66.6 / 46.9 | 63.9 / 64.7 |

### c. Speed against published models

This times SAM 3, SAM 3-Sp, SSP-SAM and EVF-SAM on the same 300 expressions (`data/latency_sample.csv`), one at a time, on one V100 with nothing else running on it. Each run takes a few minutes. The published models need their own environment, code and weights (more than 24 GB for SSP-SAM alone):

```bash
C=$ML_ROOT/competitors && mkdir -p $C
uv venv --python 3.12 $C/venv
uv pip install -p $C/venv --torch-backend cu126 -r requirements/competitors.txt
uv pip install -p $C/venv --no-deps torchscale==0.2.0 fairscale==0.4.13

git clone https://github.com/WayneTomas/SSP-SAM $C/SSP-SAM
git -C $C/SSP-SAM checkout 7d69aaf6f56b7659efaa638b8c3f429b080ddf8c
git clone https://github.com/hustvl/EVF-SAM $C/EVF-SAM
git -C $C/EVF-SAM checkout 9935dc52571678b806830821b3ddeacb30e7af07
$C/venv/bin/hf download YxZhang/evf-sam --revision f88263c8c7acf4f5eff2ab301e6ba07618180fab --local-dir $C/evf-sam
$C/venv/bin/hf download YxZhang/evf-sam2 --revision ca262a5ccf95aca1f0ecb6148804781262af9937 --local-dir $C/evf-sam2
$C/venv/bin/hf download wayneicloud/SSP-SAM --revision b490d8e84a68b902df5d9f115d5057d89778a111 --local-dir $C/ssp-download \
    --include "pretrained_checkpoints/CS/*" "output/refcoco*/checkpoint_best_miou.pth"
```

The six SSP-SAM checkpoints share one image encoder. The timing code expects it in a file of its own:

```bash
$C/venv/bin/python - <<'EOF'
import os, shutil, torch
root = os.environ["ML_ROOT"] + "/competitors"
src, out = f"{root}/ssp-download", f"{root}/ssp"
os.makedirs(out, exist_ok=True)
for name in ("CS-ViT-L-14-336px.pt", "CS-ViT-B-16.pt"):
    shutil.copy(f"{src}/pretrained_checkpoints/CS/{name}", out)
for size in ("336", "224"):
    for dataset in ("refcoco", "refcoco+", "refcocog_umd"):
        state = torch.load(f"{src}/output/{dataset}/{size}/checkpoint_best_miou.pth", map_location="cpu", weights_only=False)["model"]
        encoder = {k: v.clone() for k, v in state.items() if k.startswith("sam.image_encoder.")}
        rest = {k: v.clone() for k, v in state.items() if not k.startswith(("sam.image_encoder.", "encoder"))}
        torch.save(encoder, f"{out}/sam_image_encoder.pt")
        torch.save(rest, f"{out}/{dataset}_{size}.pt")
EOF
```

Then time all models and write the table:

```bash
for m in sam3 sam3sp; do uv run python -W ignore -m spatial_sam3.evaluation.latency_competitors run $m; done
for m in ssp-sam-224 ssp-sam-336 evf-sam evf-sam2; do
  PYTHONPATH=$PWD/src $C/venv/bin/python -W ignore -m spatial_sam3.evaluation.latency_competitors run $m
done
uv run python -m spatial_sam3.evaluation.latency_competitors report
```

`--precision fp32` and `--sample val` give the additional rows of the result file: fp32 timings, and a check of each setup against its published accuracy.

| Model | gIoU | cIoU | Median time | Each further expression on the image |
|---|---:|---:|---:|---:|
| SAM 3 | 0.487 | 0.355 | 203 ms | 65 ms |
| SAM 3-Sp | 0.631 | 0.533 | 212 ms | 73 ms |
| SAM3-I | 0.632 | 0.538 | 236 ms | 81 ms |
| SSP-SAM-224 | 0.648 | 0.571 | 242 ms | 19 ms |
| SSP-SAM-336 | 0.683 | 0.611 | 258 ms | 21 ms |
| EVF-SAM | 0.775 | 0.761 | 264 ms | 43 ms |
| EVF-SAM2 | 0.772 | 0.757 | 142 ms | 44 ms |

Result file, with caveats: [results/latency_competitors.md](../results/latency_competitors.md).

**SAM3-I.** The authors' code has no licence, so it is not included here. Clone https://github.com/debby-0527/SAM3-I (we used commit `5656d47`) to `$ML_ROOT/SAM3-I`, and download the Stage 3 checkpoint and the annotation JSONs from the Google Drive folder linked in its README. Save the checkpoint's `model` entry as `$ML_ROOT/checkpoint_model.pt` and the JSONs in `$ML_ROOT/sam3i_datasets/`. We ran it on one R9700 and did not repeat these steps from a clean machine.

```bash
uv run python -m spatial_sam3.evaluation.sam3i run --out records.jsonl      # 57,457 expressions, resumable
uv run python -m spatial_sam3.evaluation.sam3i overlap --out overlap.json   # which evaluation images it was trained on
uv run python -m spatial_sam3.evaluation.sam3i report records.jsonl overlap.json
```

Expected gIoU on ordinal and relative expressions: 57.7 for SAM3-I, 56.7 for SAM 3-Sp. Result file: [results/sam3i.md](../results/sam3i.md).

## 6. SAM 3 Agent

This runs the official agent loop on the 1,600 expressions of `data/agent_sample.csv`. An LLM server and SAM 3 share one GPU. Set `ML_ROOT` in both terminals, as in step 1: the server keeps its environment and the LLMs under it.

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

### Label audit

There is no command for this one. We drew 72 random ordinal and relative development expressions: 36 that only SAM 3-Sp gets right, and 36 that it gets wrong. An AI assistant judged the labels by looking at the images with both answers and the label shown. It was not blind, and no second person checked it. Every judgement, with a reason, is in [results/label_audit.json](../results/label_audit.json).

| Sample | Label or phrase debatable | The other answer defensible |
|---|---:|---:|
| Only SAM 3-Sp right | 3 of 36 | 0 (SAM 3's answer) |
| SAM 3-Sp wrong | 8 of 36 | 3 (SAM 3-Sp's answer) |
