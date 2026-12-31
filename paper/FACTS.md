# Fact sheet for writing the report

Every claim, its number, where to check it, and its limits. `paper/main.tex` is a draft to consult, not the submission.
Status: **stable** = will not change today; **pending** = a run is still going, do not write it yet.

## WITHDRAWN on Dec 31: "76% readable, 51% chosen"

**Do not write that SAM 3 knows the answer but does not use it.** The 51% was a measurement error of ours. The script read the score of only one SAM 3 output per object (the best-fitting box), while SAM 3 often gives its high score to another output on the same object. Giving each object the highest score of any output on it, on all 2,394 test prompts: **SAM 3 72.4%, probe 76.4%** (+4.0 points [2.3, 5.7]). The gap is real but small.

## Compared with the presentation

| Said in the talk | Now |
|---|---|
| Simple positions ("on the left") are fine; "second from the left" and "next to" are the problem | holds |
| When it fails, it mostly returns nothing | holds at SAM 3's own threshold; in half of those cases its top guess was right |
| The position information arrives, the model just does not use it well | **wrong for SAM 3**: a probe reads 76.4%, SAM 3 itself gets 72.4% |
| If any object of that kind counts, "SAM 3's original way", the model gets worse | holds for *expressions* with every instance correct (0.415 to 0.331). That is not SAM 3's original training: on category names with its own loss, nothing changes (0.424) |
| "So the cause is training it to find them all" | **not shown**: this training can suppress position words; why SAM 3 lacks the skill stays open |
| Only the training goal changes; LoRA on L1 and L2, 0.5M parameters, 42 minutes | holds |
| 0.41 to 0.57 | holds (0.567 for SAM 3-Sp, 0.574 with the rules for "near") |
| "More accurate" than SAM 3 Agent, 0.63 against 0.55 | **only if the 8B Agent's failed sessions (17%) count as zero**. On the sessions it finished: Agent 0.665, SAM 3-Sp 0.640, full pipeline 0.648. The 27B Agent scores 0.720 |
| About 350 times faster | holds (8B Agent) |

## The argument in four sentences

1. SAM 3 is trained to find *every* instance of a noun phrase, so it does badly when a prompt means *one* instance ("the second cup from the left").
2. The answer is not hidden inside: a simple classifier on its features finds the intended instance hardly more often than SAM 3 does. It has to be learned.
3. A small add-on (LoRA, 0.5M parameters) trained to pick the one intended instance teaches much of this, at the same speed.
4. It is still behind specialized models and strong LLM agents, mostly on relations between objects.

## The story in order (each result answers the question the previous one raises)

1. Ask SAM 3 for one object and it often picks another of the same kind, or nothing. (table of SAM 3's errors)
2. Is the right one known inside but not picked? Hardly: a classifier on its features does barely better. Better scoring cannot fix it; the features must improve. (probe figure, left)
3. Where can a small change do that? The words act in the fusion encoder, and training the text and fusion encoders helps twice as much as training the scoring. (probe figure, right; component table)
4. Why did SAM 3 never learn it? One plausible reason: in its training, every instance was a correct answer. Accept only one, and it learns to choose, better than the classifier could from the old features. (training table, first rows)
5. More of its original training does not do this, and neither do new parts; a single correct answer does, even with an ordinary detector loss. (rest of the training table)
6. How far does choosing go? Better on every benchmark, good at order and direction, still weak when a second object must be found first. (benchmark, relation and Agent tables)

## Terms

- **gIoU**: average, over prompts, of the overlap between predicted and true mask (0 to 1). **cIoU**: total overlap over total area; large objects count more. Never compare a gIoU with a cIoU.
- **Absolute / ordinal / relative**: "left", "top" / "second", "leftmost" / "next to", "behind".
- **Referent**: the object the phrase means. **Instance choice**: how often the right object is picked, given that some object of the right category was picked.
- **Linear probe**: a very simple classifier trained on the model's frozen internal features. If it can find the answer, the answer is in the features.
- **Activation patching**: swap one part of the text input inside the model and see whether the answer moves.
- **LoRA**: small trainable matrices added to a frozen model.
- **95% interval [a, b]**: if it contains 0, do not call the difference real.
- **SAM 3-Sp**: SAM 3 plus our LoRA, trained to pick the referent (called `control` / `sam3sp` in the code).

## Claims

| Claim | Number | Check in | Status |
|---|---|---|---|
| SAM 3 is not worse on "left/right" than on non-spatial text | RefCOCO gIoU 0.660 vs 0.596 | `results/baseline_dev.md` | stable |
| It is worse on ordinal and relative | 0.497 and 0.361 | same | stable |
| At its own threshold it mostly returns nothing | 45-69% of prompts, for groups of 80+ prompts | same | stable |
| SAM 3 leaves little unused | probe 76.4% vs SAM 3's score 72.4%, +4.0 points [2.3, 5.7], chance 31.6% (n = 2,394) | `results/linear_probes.md` | stable |
| When SAM 3 picks wrong, its features rarely help | probe right in 34% [30, 39] of 660 cases; guessing among the other instances 41% | `results/linear_probes.md` | stable |
| Training adds to what the features held | Strongest probe (fusion encoder output, 77.5%): like for like, where both SAM 3 and ours hit the right category (n = 1,929), 84.8% vs 80.1%, +4.7 [3.1, 6.3]. On all 2,394 the lead is not certain: 78.7% vs 77.5%, +1.2 [-0.6, 3.0]. Against the decoder-query probe (76.4%): +2.3 [0.2, 4.4] and +6.5 [4.6, 8.5] | `results/linear_probes.md` | stable |
| Relation words act through the fusion encoder | 98-101% of the effect in the median, other routes at most 2% each; swapping words there flips the choice in at least 99% of cases, elsewhere at most 1%. Holds for left/right, top/bottom, leftmost, second from, next to | `results/activation_patching.md`, `results/activation_patching_ordinal.md` | stable (redone with the corrected score) |
| SAM 3 understands "second" only partly | "the second X from the left/right": right object 42%, outermost object 20%, chance 21% | `results/activation_patching_ordinal.md` | stable |
| Fine-tuning helps most on text and fusion encoders | +0.082, +0.071 vs +0.032, +0.029 | `results/component_ft_summary.md` | stable |
| Training to pick one instance helps | ordinal+relative 0.415 to 0.561 +-0.010 (three seeds), +0.146 [0.131, 0.160]. The released model is one run, 0.564 | `results/gpu4/`, `paper/make_assets.py` | stable |
| Extra architecture does not help further | -0.023 and +0.007 (second not significant) | `results/sam3sp_summary.md` | stable |
| Better on all 8 official splits (spatial prompts) | +0.12 to +0.18 gIoU; ordinal+relative 0.409 to 0.567 | `results/official/summary.md` | stable |
| Transfers to other data | Ref-L4 +0.068, templates +0.074 | `results/official/g_table.md` | stable |
| Learns some relations, not all | left/right of +0.259, above/below +0.172, second from +0.127, near +0.024 (n.s.) | `results/geosynth/report.md` | stable |
| Speed | 211 ms vs 204 ms per query, V100 | `results/official/latency_*.json` | stable |
| Same V100, same 300 spatial prompts | time / gIoU: EVF-SAM2 142 ms / 0.772; SAM 3 203 / 0.487; **SAM 3-Sp 212 / 0.631**; SSP-SAM-224 242 / 0.648 (tie); SSP-SAM-336 258 / 0.683; EVF-SAM 264 / 0.775 | `results/latency_competitors.md` | stable |
| **SAM3-I, run by us under our protocol** | ordinal+relative gIoU 57.7 vs ours 56.7 (-1.0 [-1.8, -0.2]); RefCOCO testB -2.9; the other seven splits within one point; 300 prompts tied; 236 ms vs 212 ms | `results/sam3i.md` | stable |
| SAM3-I's training files contain 5,980 of our 6,549 evaluation images | on images not in them it still leads by 0.8 [0.1, 1.6] | same | stable |
| SAM3-I's parameters | reported 312M. In the released checkpoint the weight matrices of its text adapters (311M) are all zero; kept out of the paper because we cannot tell whether that is the final model | same | for discussion only |
| Each further prompt on the same image | SAM 3-Sp 73 ms, the slowest; EVF-SAM(2) 43-44, SSP-SAM 19-21 | same | stable |
| More training on SAM 3's own task does not teach choosing | SAM 3's published loss, best of three rates, three seeds: gIoU +0.009 [0.003, 0.015], instance choice 0.599 vs 0.600. Limit: these runs see 1.2 prompts per step, the expression runs 6.0 | `results/gpu4/sam3sp_sam3loss_names*.json` | stable |
| Accepting every instance on expressions hurts choosing, with every loss | instance choice 0.600 to 0.503 (our loss), 0.494 (SAM 3's loss), 0.402 (focal), three seeds each; at the best of three learning rates 0.561 (our loss) and 0.535 (focal), one seed | `results/sam3sp_control_all*.json`, `results/gpu4/sam3sp_{sam3loss_all,exhaustive}*.json` | stable |
| With SAM 3's own loss, one correct answer barely teaches choosing | gIoU +0.073 [+0.060, +0.085], but choice 0.608 +-0.017 vs 0.600 (five seeds). Score weight 100 instead of 20: 0.629 +-0.021; gain per seed +0.065, +0.036, -0.003, +0.004, +0.005. Small and seed dependent, so not the explanation | `results/gpu4/sam3sp_sam3loss_one*.json` | stable |
| Most forgetting comes from our loss | find-everything F1: SAM 3 0.74, SAM 3's loss with one correct answer 0.66, SAM 3-Sp 0.02. That variant answers for 99.7% of absent categories | `results/concept_retention.md` | stable, seed 0 |
| One correct answer helps even with a detector-type loss | 0.542 +-0.008 (three seeds), +0.127 [0.113, 0.140]; our loss adds 0.019 [0.012, 0.026] | `results/gpu4/sam3sp_one_sigmoid*.json` | stable |
| Expressions, but every instance correct: harmful | 0.331 +-0.010 (three seeds), -0.085 [-0.102, -0.068] | `results/gpu4/sam3sp_exhaustive*.json` | stable |
| **Training without spatial words gives about 70% of the gain** | 0.517 +-0.009 (three seeds), +0.102 [0.087, 0.116]; spatial examples add 0.044 [0.036, 0.052]. **But less than half of the better choosing:** instance choice 0.600 to 0.638, against 0.689 with spatial examples | `results/gpu4/sam3sp_control_nonspatial*.json` | stable |
| Full official splits, cIoU | 70.2/74.3/64.5, 56.6/66.6/46.9, 63.9/64.7; +8.4 to +16.9 points over SAM 3 | `results/official_full/` | stable |
| Against published models (cIoU) | 3.4 to 9.4 points below SSP-SAM on every split; against SAM 3 Agent 8B, ahead on four (+0.6 to +2.1), behind on four (-2.2 to -8.7) | `paper/baselines.md` | stable, but different training data and read-out |
| A repeat on another GPU type agrees | ordinal+relative 0.566 (RTX 5090) vs 0.564 (V100) | `results/gpu4/sam3sp_control.json` | stable |
| **It forgets how to find every instance** | plain names: recall 77% to 37%, F1 0.74 to 0.02 (0.49 after removing repeated masks), 77 masks per prompt | `results/concept_retention.md` | stable |
| **It holds for a second detector** (Grounding DINO tiny, three seeds) | instance choice 0.454 before; referent with our loss 0.610, referent focal 0.549, names 0.454, expressions with every instance 0.421. Box IoU 0.366 to 0.521 with our loss | `results/second_model.md` | stable |
| The second detector leaves more unused | probe 59.4% vs own score 48.9%, +10.5 points [8.0, 12.9] (SAM 3: +4.0) | same | stable |

## Do not write

- "SAM 3 ignores spatial words." It handles plain left/right about as well as other text.
- "The training objective is *the* cause." We showed that rewarding all instances can suppress spatial words, not that this is what limits SAM 3. Missing referring phrases in its training data could explain it too.
- "We beat SAM 3 Agent." With crashed sessions counted as wrong we lead the 8B Agent by 0.068 gIoU. On the 1,324 sessions it finished, it leads, 0.665 vs 0.640. The 27B Agent is better either way (0.720 vs 0.618).
- "We are the first to look inside SAM 3 to explain why it fails on such phrases." eSAM (NeurIPS 2026, `esam`; read in full) did so before us: in the fusion encoder, the start-of-text token absorbs about half of the attention (54.8% on RefCOCO val), and editing that attention helps without training. It does not test whether the right instance is encoded, does not separate same-category instances, does no training, and has no results by relation type. We do all four.
- "First to make SAM 3 follow referring expressions." SAM3-I (ACL 2026) did it before us, with a reported 312M parameters, and is slightly more accurate.
- "The gain is about spatial language." Non-spatial prompts improve by a similar amount (+0.136).
- "It learns to choose without seeing spatial words." Only partly. Overlap gains 70%, instance choice only 0.038 of 0.089.
- "SAM 3-Sp replaces SAM 3" or "keeps its original abilities." It does not. Use the adapter for referring phrases only, and plain SAM 3 for "all cups". Switched off, it gives back exactly SAM 3 (bit-identical on 20 images, `results/lora_off_switch.json`).
- "Rarely" for the probe when SAM 3 is wrong: it is right in 34%, which is no better than guessing among the others.
- Development numbers (0.415 to 0.561) as the headline. The clean ones are from the official splits: 0.409 to 0.567.
- "It knows when nothing matches." It was never trained or tested on that.
- "The most efficient" or "the fastest". EVF-SAM2 is faster and more accurate. What holds: far fewer trained parameters (0.5M), 9 ms on top of SAM 3, faster than SSP-SAM and the first EVF-SAM for a single prompt.
- "Improves everything." On the 211 hard prompts the gain is not significant (+0.020 [-0.024, 0.063]).
- "User-verified dataset", without explaining: the 211 prompts were drafted by the AI and confirmed in one go, not one by one.

## Questions you may be asked

- **Isn't the probe's task easier?** Yes, it picks among known objects of the right category, and it still barely beats SAM 3. That makes the conclusion safer. A non-linear classifier might read more.
- **Isn't this just fine-tuning on RefCOCO?** Partly, probably. Evidence against *only* that: gains on Ref-L4 and on template prompts with no human style. Training on the same images with category names does not help at all, so it is not just seeing the images. Style adaptation can still be part of it.
- **Did it learn to pick better, or just to answer more often?** Both, and mostly to pick better on ordinal and relative prompts. Of 727 newly correct answers, 388 were prompts where SAM 3 had picked the wrong object, 142 were misses. 158 prompts went from right to wrong. (The totals of wrong picks, 989 to 916, hide this, because some former misses are now wrong picks.)
- **Aren't some labels wrong?** Yes. RefCOCO/+/g were written and outlined by people, not by us. In 72 random cases (`results/label_audit.json`): of 36 that only SAM 3-Sp gets right, 3 are debatable and SAM 3's answer was never the better one; of 36 failures of SAM 3-Sp, 8 are debatable and in 3 our answer is defensible. One AI judge, not blind. The template test uses COCO geometry, not human phrases, and shows gains too.
- **Why is it slower than EVF-SAM2?** Mostly the image encoder: 134 ms for SAM 3's, 67 ms for SAM 2's, which EVF-SAM2 uses. The steps that depend on the prompt take 73 ms against 45 ms; image loading and preparation is 26 ms faster in ours. We build on the original SAM 3 (November 2025), not SAM 3.1. (`results/latency_competitors.md`)
- **Were test images used in training?** No. Train, development and test images are disjoint, and `spatial_sam3.data.splits` checks it.
- **Why did the project change direction?** The first plan (rules and a reranker on top of SAM 3) gained at most 0.054 on ordinal and relative prompts, against 0.158 for fine-tuning. It is documented in `experiments/LOG.md`.

## How far to trust other papers

- **Our claims rest on our own runs.** Other papers give context and credit; none of them is evidence for our findings.
- **Published numbers for plain SAM 3 disagree.** RefCOCO val, cIoU: 38.8 (`earlysem`), 47.2 (`esam`), 42.0 on 500 samples (`llmseg`), 54.9 in our run, where the best query is always returned. The read-out rule changes the score a lot, so never subtract a number in one paper from a number in another.
- **Peer reviewed, safe to cite for what they report:** SAM 3, SAM3-I, eSAM, `earlysem`, LISA, GLaMM, Sa2VA, What'sUp, Ref-L4 (workshop).
- **Preprints, write "report" and never "show":** `pcm`, `proposalselect`, SSP-SAM, EVF-SAM, `evoprompt`.
- **Reviewed does not mean verified.** eSAM's explanation and gains are being re-tested here under matched rules (`results/attention_sink.md`).
- **Left out on purpose:** VTU (posted Dec 30, 87.3 cIoU on RefCOCO val) and a workshop paper on SAM 3 adapters. The paper does not need either.

## Where we challenge other papers

Each challenge rests on our own runs or on the other paper's own table.

1. **"SAM 3 misses the object" (`earlysem`).** Often it only stays silent. It returns nothing for 51% of 9,865 development expressions, and in 50% [49, 52] of those its best query already covers the right object. (`results/baseline_dev.json`)
2. **Read-out rules can pass for progress (`esam`, `earlysem`).** We rebuilt eSAM's edit and hit its published numbers under its own rule (53.6 cIoU / 58.6 gIoU on RefCOCO val). Its gain over SAM 3 there is +4.8 / +5.6 points. When both must always answer, it is +0.6 [-0.1, 1.2] / +1.5 [1.1, 2.0]. Most of the gain is answering more often. Published SAM 3 baselines differ for the same reason: 38.8, 47.2, and 54.9 in our run. The 47.2 is consistent with "best mask above 0.15, no retry" (we get 47.4 / 46.8), but the paper does not say so. Read-outs tested on RefCOCO val only. On our development set (always answering), the edit does not improve which object is picked: ordinal+relative instance choice 0.600 to 0.586 (-0.015 [-0.027, -0.002]), against 0.692 for SAM 3-Sp. gIoU over all prompts +0.009 [0.004, 0.013]; on top of SAM 3-Sp -0.007 [-0.011, -0.003]. The edit's settings were tuned for plain SAM 3. (`results/attention_sink.md`)
3. **The attention sink does not explain our gain (`esam`).** Their measurement is right: we get 55.2% on RefCOCO val, they report 54.8%. But learning to choose does not shrink it. On 1,000 development prompts the start token gets 50% of the attention in SAM 3, 58% and 54% in SAM 3-Sp (two seeds), and 62-65% in the worst variant. Suppressing the token alone changes cIoU by +0.1 points [-0.3, 0.4] when SAM 3 always answers. (`results/attention_sink.md`)

Fair wording: "a gain over a SAM 3 baseline can come from answering more often". Not: "eSAM does not work", "their baseline is wrong", "they hid it". Their published numbers hold up, and the edit does improve the chosen mask by about one point.
