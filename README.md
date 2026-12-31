# SAM 3-Sp: teaching SAM 3 to select a single instance

Course project, Introduction to Machine Learning, National Tsing Hua University.

[SAM 3](https://github.com/facebookresearch/sam3) segments *every* instance of a concept given as a short noun phrase. Users often mean *one*: "the second cup from the left", "the dog next to the chair". SAM 3 handles such prompts poorly. We ask what is missing and what kind of training supplies it.

**What we find**

- **The answer is not hidden inside the model.** Among objects of the right category, SAM 3's own score ranks the intended one first in 72% of cases (chance: 32%). The best linear probe on its frozen features reaches 78%, so better scoring alone would gain little; the features themselves have to improve.
- **Relation words act through the fusion encoder.** Exchanging "left" and "right", or "second from the left" and "second from the right", in the text seen by the fusion encoder switches SAM 3's choice in at least 99% of the cases where the two prompts disagree. The decoder and the scoring head do so in at most 1%.
- **A single correct answer teaches choosing.** SAM 3-Sp adds a LoRA with 0.5M parameters to the text and fusion encoders and is trained to pick the one object an expression refers to. On ordinal and relative expressions (development set, three seeds), gIoU rises from 0.415 to 0.561. More training on SAM 3's own task has almost no effect, and accepting every instance as correct makes the choice worse. The same pattern appears in Grounding DINO.
- **It costs something.** SAM 3-Sp no longer finds *all* instances of a concept, so use it for referring expressions only; without the adapter you get SAM 3 back exactly. Relations that need a second object ("the cup near the laptop") remain hard, and models built for the task are more accurate.

## Results

Spatial expressions only, on images used neither for training nor for model selection. The metric is gIoU, the mean mask IoU per expression (Ref-L4: box IoU).

| Benchmark | SAM 3 | SAM 3-Sp |
|---|---:|---:|
| RefCOCO val / testA / testB | 0.613 / 0.624 / 0.603 | **0.751 / 0.782 / 0.720** |
| RefCOCO+ val / testA / testB | 0.278 / 0.299 / 0.292 | **0.429 / 0.482 / 0.411** |
| RefCOCOg val / test | 0.549 / 0.541 | **0.669 / 0.674** |
| Ref-L4 val / test (long captions) | 0.607 / 0.607 | **0.679 / 0.674** |
| Template expressions, test (n = 3,000) | 0.554 | **0.628** |
| Our 211 hard expressions | 0.467 | 0.487 (not significant) |
| Ordinal and relative expressions, all 8 RefCOCO/+/g splits (n = 8,201) | 0.409 | **0.567** |
| Median time per query, one V100 | 204 ms | 211 ms |

On the full official splits, all expressions, SAM 3-Sp raises cIoU over SAM 3 by 8 to 17 points (table in the paper).

**Compared with SAM 3 Agent**, the official workaround that puts a multimodal LLM in a loop around SAM 3, on 1,600 spatial expressions:

- *8B LLM.* In 276 of the 1,600 sessions the Agent crashes because the LLM's output is malformed. Counting those as wrong, SAM 3-Sp is ahead by 0.068 (0.618 vs 0.550). On the 1,324 sessions the Agent completed, the Agent is ahead, 0.665 vs 0.640.
- *27B LLM (4-bit).* The Agent is better either way: 0.720 vs 0.618 on all sessions.
- The Agents need 74 s and 53 s per query (median, same GPU).

All tables: [results/official/summary.md](results/official/summary.md) and [results/official/g_table.md](results/official/g_table.md).

## Quickstart

You need Linux x86-64, [`uv`](https://docs.astral.sh/uv/), `curl`, and about 11 GB of disk. An NVIDIA GPU is best, but a CPU works too. No dataset is needed to segment an image.

```bash
export ML_ROOT=$HOME/sam3sp        # weights, datasets and run files go here
uv sync --locked                   # Python 3.12 environment in .venv
scripts/download_data.sh sam3      # SAM 3 weights, 3.5 GB, checked against their sha256

uv run spatial-sam3 segment results/official/demo/trees/two_trees_a.jpg \
    "the tree on the left" -o mask.png --overlay overlay.png
```

The SAM 3-Sp weights (2 MB) are in this repository, in `checkpoints/`. `overlay.png` should look like [this committed example](results/official/demo/trees/two_trees_a_left_final_overlay.jpg).

- The default is SAM 3-Sp, the model of the paper. `--method sam3` is plain SAM 3. `--method final` adds geometry rules for "near"-type phrases ("next to", "beside", "closest to", ...), which help on RefCOCO/+/g (+0.007 gIoU on ordinal and relative expressions) but hurt on Ref-L4 (-0.017).
- Without a GPU, add `--device cpu`. One image takes under a minute on four CPU cores and needs about 8 GB of memory.
- RTX 50-series GPUs need a newer PyTorch build than the pinned one: see [newer GPUs](docs/REPRODUCE.md#newer-gpus).

Run the unit tests, which need no GPU, weights or datasets, with `uv run pytest`.

**To reproduce the results**, follow [docs/REPRODUCE.md](docs/REPRODUCE.md). It has every command from a clean machine, with expected numbers and runtimes. The tables can also be rebuilt from the committed per-expression results in a few minutes without a GPU.

## Repository map

| Path | Purpose |
|---|---|
| `src/spatial_sam3/` | The Python package: CLI, model wrapper, LoRA, training losses, parser, geometry rules |
| `src/spatial_sam3/data/` | Builds the datasets, the image-disjoint splits and the leakage check |
| `src/spatial_sam3/experiments/` | One module per experiment: baseline, probes, patching, training, failure analysis |
| `src/spatial_sam3/evaluation/` | Benchmarks, latency, SAM 3 Agent comparison, summary tables |
| `scripts/` | Data download, plus job wrappers for our Slurm cluster |
| `tests/` | Unit tests |
| `data/` | Word list, image splits, our two evaluation sets, evaluation samples (no COCO images) |
| `checkpoints/` | SAM 3-Sp LoRA weights |
| `results/` | Outputs of every experiment: `.json` with per-expression records, `.md` with tables |
| `requirements/` | Pinned packages for three experiments that need their own environment: second detector, eSAM's heatmaps, published models |
| `agent_server/` | Separate environment that serves the LLM for SAM 3 Agent (vLLM) |
| `reranker/` | Separate environment for an earlier approach: a vision-language reranker over SAM 3's candidates |
| `tools/review/` | Browser page used to review our 211 expressions |
| `paper/` | Paper source, and the scripts that draw its figures |
| `proposal/` | Project proposal |
| `docs/REPRODUCE.md` | Step-by-step reproduction |
| `experiments/LOG.md`, `SPEC.md` | Our working documents: a dated log of every experiment, including failed ones, and the original requirements. They use internal code names |

## Where each result in the paper comes from

Modules are under `spatial_sam3.`; run them with `uv run python -m spatial_sam3.<module>`. [docs/REPRODUCE.md](docs/REPRODUCE.md) has the exact commands, the GPU we used and the expected numbers. "Figures" means [paper/make_assets.py](paper/make_assets.py), which reads the result files.

| Paper table or figure | Produced by | Result file |
|---|---|---|
| Table: SAM 3 on development expressions | `experiments.baseline_dev` | [results/baseline_dev.md](results/baseline_dev.md) |
| Figure: linear probe | `experiments.linear_probes`, figures | [results/linear_probes.md](results/linear_probes.md) |
| Figure and text: text routes | `experiments.activation_patching`, `experiments.activation_patching_ordinal`, figures | [results/activation_patching.md](results/activation_patching.md), [results/activation_patching_ordinal.md](results/activation_patching_ordinal.md) |
| Table: one component at a time | `experiments.component_ft`, `experiments.component_ft_summary` | [results/component_ft_summary.md](results/component_ft_summary.md) |
| Table: ways of fine-tuning | `experiments.train_sam3sp`, figures | [results/gpu4/](results/gpu4), one file per run: `sam3sp_<condition>[_lr<scale>][_s<seed>].json` |
| Table: second detector | `experiments.second_model` | [results/second_model.md](results/second_model.md) |
| Text and table: eSAM's edit, read-out rules, attention sink | `experiments.attention_sink` | [results/attention_sink.md](results/attention_sink.md) |
| Text: finding all instances | `experiments.concept_retention` | [results/concept_retention.md](results/concept_retention.md) |
| Text: adapter switched off | `experiments.lora_off_switch` | [results/lora_off_switch.json](results/lora_off_switch.json) |
| Text: swapping "left" and "right" | `experiments.sam3sp_cf_probe` | [results/sam3sp_cf_probe.json](results/sam3sp_cf_probe.json) |
| Table: architectural additions | `experiments.train_sam3sp`, `experiments.sam3sp_summary` | [results/sam3sp_summary.md](results/sam3sp_summary.md) |
| Table and figure: official splits, by relation type | `evaluation.official`, `evaluation.summary`, figures | [results/official/summary.md](results/official/summary.md) |
| Table: templates by relation family | `data.geosynth report` | [results/geosynth/report.md](results/geosynth/report.md) |
| Table: SAM 3 Agent | `evaluation.agent_official`, `evaluation.g_table`, `evaluation.image_intervals`, `evaluation.latency` | [results/official/g_table.md](results/official/g_table.md), `results/official/latency_*.json` |
| Text and tables: SAM3-I | `evaluation.sam3i` | [results/sam3i.md](results/sam3i.md) |
| Table: speed and accuracy on one V100 | `evaluation.latency_competitors` | [results/latency_competitors.md](results/latency_competitors.md) |
| Text: label audit | judged by hand from drawn masks | [results/label_audit.json](results/label_audit.json) |
| Figure: failures | `experiments.diagnose`, figures | [results/diagnose/](results/diagnose) |
| Figures: qualitative examples | [paper/make_qualitative.py](paper/make_qualitative.py) | `paper/figs/qualitative*.pdf` |
| Table: full splits, against published models | `evaluation.official full ...` | [results/official_full/](results/official_full); published numbers in [paper/baselines.md](paper/baselines.md) |

## Team

We worked in the same room: we decided together what to ask of the AI assistant and discussed its results until we understood them. Each member was responsible for one part of the project and for the matching parts of the paper:

| Member | Account | Responsible for | Part of the paper |
|---|---|---|---|
| 陳勇叡 | [RaphaelWiwos](https://github.com/RaphaelWiwos) | **Data and baselines.** Image-disjoint splits and leakage check, Ref-L4, the 211 hard expressions, SAM 3 Agent (8B and 27B) and its latency, label audit, reproduction guide, rerun from a fresh copy | First draft, research questions and definitions, qualitative figures |
| 鄭家縉 | [JohnSmith24533](https://github.com/JohnSmith24533) | **Diagnosis.** Fine-tuning of single components, linear probes, activation patching, attention sink, failure analysis, finding all instances | Abstract, conclusion, what SAM 3 knows |
| 徐皓恩 | [snshawntin](https://github.com/snshawntin) | **Losses and published baselines.** Training with SAM 3's own loss (learning rates, five seeds), comparison of losses and correct answers, reproduction of eSAM, full official splits | Related work on eSAM, results with SAM 3's loss, speed differences |
| 黃振軒 | [NEVERLAND0407](https://github.com/NEVERLAND0407) | **Controls and other models.** Category names, focal loss, non-spatial expressions, adapter switched off, Grounding DINO, SAM3-I, speed against SSP-SAM and EVF-SAM | Overall structure, training section, revisions after review |
| 蔡昕翰 | [TWTom041](https://github.com/TWTom041) | **Selectors and tools.** Parser, geometric rules, rerankers, Templates, official evaluation, timing tools, command-line program | Generated numbers, fact sheet |

The parts depend on each other: all experiments share the splits and the evaluation code. The diagnosis pointed to the text and fusion encoders, where SAM 3-Sp is trained. The controls and the loss comparison tested why this training works, the second detector whether it holds elsewhere, and the selectors and Agents what can be reached without changing SAM 3.

We assigned each commit afterwards to the member responsible for that part; commit dates are therefore not the original ones.

An AI coding assistant wrote most of the code, ran the experiments under our direction, and drafted text. It also drafted the 211 hard expressions. We confirmed those as a set, not one by one.

## Licenses and attribution

- **SAM 3** code and weights are Meta's, under the [SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE). `checkpoints/sam3sp_control.pt` is derived from them, so the same license applies to it ([copy](checkpoints/LICENSE-SAM3)). The download script uses a public ModelScope mirror of `facebook/sam3`; by downloading the weights you accept that license.
- **COCO**: annotations are CC BY 4.0. The images belong to their Flickr authors and follow the [COCO terms of use](https://cocodataset.org/#termsofuse). This repository contains reduced copies of some train2014 images in `tools/review/` and in the figures and galleries.
- **RefCOCO, RefCOCO+** (Kazemzadeh et al., 2014; Yu et al., 2016) and **RefCOCOg** (Mao et al., 2016) come from the [`refer`](https://github.com/lichengunc/refer) project (Apache 2.0), through the `jxu124` mirrors on Hugging Face, which state no license of their own.
- **[Ref-L4](https://huggingface.co/datasets/JierunChen/Ref-L4)** is CC BY-NC 4.0. We do not redistribute it.
- **Demo photos** in `results/official/demo/trees/`, both CC BY-SA 2.0: [Field with two trees](https://commons.wikimedia.org/wiki/File:Field_with_two_trees_-_geograph.org.uk_-_7163349.jpg) by John H Darch and [Two trees in field](https://commons.wikimedia.org/wiki/File:Two_trees_in_field_-_geograph.org.uk_-_5992204.jpg) by Trevor Littlewood. The overlays are our modifications, under the same license.
