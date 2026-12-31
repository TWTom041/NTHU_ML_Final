"""Tables and intervals of second_model.py -> results/second_model.{json,md}.

Intervals: 95% percentile bootstrap resampling dev images (2,000 resamples, seed 0), paired
with the untrained model on the same expressions. With several seeds, an expression's value is
its mean over seeds, so the interval covers the choice of images, not of seeds.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from spatial_sam3.experiments.second_model import CONDITIONS, groups_of, metrics

TITLE = "# Does it hold for a second model? Grounding DINO tiny\n"
SETUP = """## Setup

- **Model.** `IDEA-Research/grounding-dino-tiny` (Swin-T, 900 queries). Its training data are Objects365, GoldG and Cap4M; \
RefCOCO/+/g are not among them (mmdetection `configs/grounding_dino/README.md`; the Grounding DINO paper, arXiv 2303.05499, \
lists its RefC-trained variants separately). It is trained to return every object that matches the text.
- **Score of a query.** The model's standard one: the maximum over text tokens of the query-token logits. The prompt is the full \
expression in lower case, closed by a period; periods and question marks inside it are removed, because the model reads them as \
separators between phrases.
- **Metrics.** Box IoU of the top query with the referent's box. Instance choice: of the cases where the top query covers \
(IoU >= 0.5) an instance of the right category, the share where it is the referent.
- **Own score of an instance.** The highest score of any query on it (IoU >= 0.5, each query assigned to the instance it \
overlaps most). Using only the best-overlapping query instead makes the own score look worse than it is, because the confident \
query is often a near-duplicate.
- **Probe.** As `linear_probes`: spatial dev expressions with at least two non-crowd instances of the category and a localized \
referent, softmax over the candidates, 70/30 split by image, 300 full-batch AdamW steps.
- **Training.** LoRA on all linear layers of the BERT text encoder (rank 1, 165,888 parameters) and of the six text-image \
fusion ("feature enhancer") layers (rank 3, 338,688), 504,576 in total; everything else frozen, dropout off. 3,000 steps, one \
training image with up to 8 expressions each; names/all sees each category of the image once, so fewer prompts per step. AdamW without weight decay, \
one-cycle schedule (5% warm-up), bf16 autocast; evaluation in fp32. Losses as in `training.py` without the mask terms: \
classification + 2 L1 + GIoU, on the final decoder layer only.
- **Learning rate.** One rate for both parameter groups, chosen on the softmax variant only (table 3). As that may favor this \
variant, every variant was also trained at 3e-4.
- **Intervals.** 95%, 2,000 paired bootstrap resamples of dev images. With several seeds an expression counts with its mean \
over seeds, so the intervals do not cover the choice of seed. No evaluation images were used.
- One RTX 5090 per run; about 31 minutes of training (names/all: 11).
"""
CONCLUSIONS = """## What carries over from SAM 3, and what does not

Development images, ordinal and relative expressions unless stated; 1e-3 with three seeds per variant.

**Carries over**

- *The queries say more about the referent than the score does.* Among instances of the right category, a linear probe on the \
frozen queries picks the referent in 59.4% of cases, the model's own score in 48.9% (+0.105 [+0.080, +0.129]; chance 31.6%).
- *Training on all instances does not fix this.* With category names as prompts, box IoU changes by +0.004 [-0.008, +0.017] and \
instance choice by +0.000 [-0.017, +0.018]. With expressions as prompts, instance choice falls by 0.033 [0.011, 0.054], and by \
0.102 [0.089, 0.115] over all expressions.
- *Training on the referent does.* The softmax variant raises box IoU from 0.366 to 0.521 (+0.155 [+0.138, +0.173]) and instance \
choice from 0.454 to 0.610 (+0.156 [+0.132, +0.180]). Both referent variants improve instance choice in every seed.
- *After softmax training the own score is slightly better than the probe on the untrained queries*: 0.622 against 0.594, \
+0.028 [+0.006, +0.048]. At 3e-4 (one seed) the difference is not significant.

**Does not carry over, or only in part**

- *The probe is much weaker than for SAM 3* (59.4% against 76.4%), which suggests that this model encodes the referent less \
completely. On ordinal expressions it reaches 45.6%.
- *Much of the probe's accuracy can be matched without the decoder queries.* A probe that sees only the box geometry and the \
text reaches 55.5%. The query probe is \
ahead by 0.039 [0.011, 0.068] overall; the lead comes from relative expressions (+0.128 [+0.080, +0.175]), and on absolute ones \
there is none (-0.006 [-0.043, +0.031]).
- *The loss matters more than for SAM 3.* The focal variant is behind the softmax variant by 0.107 [0.097, 0.116] in box IoU \
and 0.060 [0.048, 0.073] in instance choice. In one of its three seeds at 1e-3 the boxes degrade gradually (box IoU of the best \
query 0.930 to 0.654), which accounts for part of the box IoU gap. Without that seed focal is still behind: 0.448 against 0.520 \
(seeds 1 and 2), and 0.426 (two seeds) against 0.523 (one seed) at 3e-4.

**Cautions.** The names/all variant also trains with fewer prompts per step. "Best" learning rates rest on one or two seeds at \
3e-4 and mostly differ by less than the spread over seeds. All results are on RefCOCO-style expressions, on images from the \
split used to choose the learning rate.
"""
MAIN_RATE = 1e-3  # three seeds for every variant
RESAMPLES = 2000
GROUPS = ("all", "non-spatial", "absolute", "ordinal", "relative", "ord.+rel.")
LABELS = {
    "concept": "category names / all instances (focal)",
    "exhaustive": "expressions / all instances (focal)",
    "one_sigmoid": "expressions / the referent (focal)",
    "control": "expressions / the referent (softmax)",
}
# mmdetection configs/grounding_dino/README.md, Grounding DINO-T (O365, GoldG, Cap4M), P@1.
PUBLISHED = {"refcoco": {"val": 50.77, "testA": 57.45, "testB": 44.97},
             "refcoco+": {"val": 51.64, "testA": 57.25, "testB": 46.35},
             "refcocog": {"val": 60.42, "test": 59.74}}
KEYS = ["dataset", "sent_id"]


def per_expression(df: pd.DataFrame) -> pd.DataFrame:
    """Numerator / denominator columns whose summed ratio is the metric."""
    out = df[[*KEYS, "image_id", "relation"]].copy()
    correct, wrong = df["bucket"] == "correct", df["bucket"] == "wrong instance"
    for m, num, den in (("box_iou", df["iou"], 1.0), ("acc50", df["iou"] >= 0.5, 1.0),
                        ("instance_choice", correct, correct | wrong),
                        ("score_pick", df["score_pick"].fillna(False), df["score_pick"].notna())):
        out[f"{m}_num"], out[f"{m}_den"] = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    return out


def average_seeds(runs: list[pd.DataFrame]) -> pd.DataFrame:
    stacked = pd.concat([per_expression(r) for r in runs])
    return stacked.groupby(KEYS, sort=True).agg(
        {c: "first" if c in ("image_id", "relation") else "mean" for c in stacked.columns if c not in KEYS}).reset_index()


def ratio_boot(df: pd.DataFrame, metric: str, weights: np.ndarray, images: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(images, df["image_id"].to_numpy())
    num = np.bincount(idx, df[f"{metric}_num"], minlength=len(images))
    den = np.bincount(idx, df[f"{metric}_den"], minlength=len(images))
    return np.concatenate([[num.sum() / den.sum()], (weights @ num) / (weights @ den)])


def difference(a: pd.DataFrame, b: pd.DataFrame, metric: str) -> dict[str, float]:
    images = np.unique(np.concatenate([a["image_id"], b["image_id"]]))
    weights = np.random.default_rng(0).multinomial(len(images), np.full(len(images), 1 / len(images)), RESAMPLES)
    d = ratio_boot(a, metric, weights, images) - ratio_boot(b, metric, weights, images)
    return {"diff": float(d[0]), "lo": float(np.quantile(d[1:], 0.025)), "hi": float(np.quantile(d[1:], 0.975))}


def fmt(d: dict[str, float]) -> str:
    return f"{d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"


def md_table(header: list[str], rows: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(r) + " |" for r in [header, ["---"] * len(header), *rows]]) + "\n"


def probe_section(runs: Path) -> tuple[dict, str]:
    df = pd.read_parquet(runs / "probe.parquet")
    methods = [c for c in df.columns if c not in ("relation", "image_id", *KEYS)]
    images = np.unique(df["image_id"])
    weights = np.random.default_rng(0).multinomial(len(images), np.full(len(images), 1 / len(images)), RESAMPLES)

    def boot(sub: pd.DataFrame, value: pd.Series) -> dict:
        d = ratio_boot(sub.assign(x_num=value.astype(float), x_den=1.0), "x", weights, images)
        return {"diff": float(d[0]), "lo": float(np.nanquantile(d[1:], 0.025)), "hi": float(np.nanquantile(d[1:], 0.975))}

    subsets = {"all": df, **{k: df[df["relation"] == k] for k in ("absolute", "ordinal", "relative")}}
    data = {"n": {k: len(s) for k, s in subsets.items()},
            "accuracy": {m: {k: boot(s, s[m]) for k, s in subsets.items()} for m in methods},
            "query_linear_minus": {m: {k: boot(s, s["query, linear"] - s[m]) for k, s in subsets.items()}
                                   for m in methods if m != "query, linear"}}
    rows = [["test expressions", *(str(n) for n in data["n"].values())]]
    rows += [[m, *(f"{v['diff']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]" for v in per.values())]
             for m, per in data["accuracy"].items()]
    rows += [[f"**query, linear − {m}**", *(fmt(v) for v in data["query_linear_minus"][m].values())]
             for m in ("own score", "own score, best-overlapping query only", "geometry x prompt")]
    return data, md_table(["top-1 among same-category instances", *subsets], rows)


COLUMNS = [("ord.+rel.", "box_iou"), ("absolute", "box_iou"), ("non-spatial", "box_iou"), ("all", "box_iou"),
           ("ord.+rel.", "acc50"), ("ord.+rel.", "instance_choice"), ("all", "instance_choice")]
NAMES = {"box_iou": "box IoU", "acc50": "Acc@0.5", "instance_choice": "instance choice"}
HEAD = [f"{NAMES[m]}, {g}" for g, m in COLUMNS]
FIRST = ["training prompts / correct answer", "learning rate"]


def training_section(runs: Path, base: pd.DataFrame, out: dict) -> list[str]:
    """Every variant at every learning rate; contrasts at MAIN_RATE, which has all seeds."""
    m0, base_x = out["baseline"], average_seeds([base])
    entries: dict[tuple[str, float], dict] = {}
    for path in sorted(p for c in CONDITIONS for p in runs.glob(f"{c}_*.json")):
        config = json.loads(path.read_text())
        e = entries.setdefault((config["cond"], config["lr"]), {"configs": [], "records": []})
        e["configs"].append(config)
        e["records"].append(pd.read_parquet(path.with_suffix(".parquet")))
    if not entries:
        return []
    for e in entries.values():
        e["seeds"] = [{k: metrics(g) for k, g in groups_of(r).items()} for r in e["records"]]
        e["mean"] = average_seeds(e["records"])

    def values(e: dict, g: str, m: str) -> np.ndarray:
        return np.array([s[g][m] for s in e["seeds"]])

    def cell(e: dict, g: str, m: str) -> str:
        v = values(e, g, m)
        return f"{v.mean():.3f}" + (f" ± {v.std(ddof=1):.3f}" if len(v) > 1 else "")

    order = sorted(entries, key=lambda k: (CONDITIONS.index(k[0]), -k[1]))
    best = {c: max((k for k in order if k[0] == c), key=lambda k: values(entries[k], "ord.+rel.", "box_iou").mean())
            for c in dict.fromkeys(k[0] for k in order)}
    main = [["untrained", "–", "–", *(f"{m0[g][m]:.3f}" for g, m in COLUMNS), f"{m0['all']['best_iou']:.3f}"]]
    diff, seed_rows, loss_rows, pick = [], [], [], [["untrained", "–", *(f"{m0[g]['score_pick']:.3f}" for g in GROUPS)]]
    for k in order:
        e, name = entries[k], [LABELS[k[0]], f"{k[1]:g}" + (" (best)" if best[k[0]] == k else "")]
        d = {g: {m: difference(groups_of(e["mean"])[g], groups_of(base_x)[g], m)
                 for m in ("box_iou", "acc50", "instance_choice", "score_pick")} for g in GROUPS}
        out["runs"].append({"cond": k[0], "label": LABELS[k[0]], "lr": k[1], "best_rate": best[k[0]] == k,
                            "configs": e["configs"], "per_seed": e["seeds"], "minus_untrained": d})
        main.append([*name, str(len(e["seeds"])), *(cell(e, g, m) for g, m in COLUMNS), cell(e, "all", "best_iou")])
        diff.append([*name, *(fmt(d[g][m]) for g, m in COLUMNS)])
        pick.append([*name, *(f"{values(e, g, 'score_pick').mean():.3f}" for g in GROUPS)])
        for c, s in sorted(zip(e["configs"], e["seeds"]), key=lambda x: x[0]["seed"]):
            seed_rows.append([*name, str(c["seed"]), *(f"{s[g][m]:.3f}" for g, m in COLUMNS)])
            curve = pd.DataFrame(c["curve"])
            loss_rows.append([*name, str(c["seed"]),
                              *(f"{curve[x][:1].mean():.3f} → {curve[x][-5:].mean():.3f}" for x in ("cls", "box_l1", "box_giou")),
                              f"{c['train_seconds'] / 60:.0f} min"])

    contrasts = []
    for a, b in (("control", "concept"), ("one_sigmoid", "concept"), ("control", "one_sigmoid"), ("exhaustive", "concept")):
        if a in best and b in best:
            d = {g: {m: difference(groups_of(entries[a, MAIN_RATE]["mean"])[g], groups_of(entries[b, MAIN_RATE]["mean"])[g], m)
                     for m in NAMES} for g in GROUPS}
            out["contrasts"][f"{a} - {b}"] = d
            contrasts.append([f"{LABELS[a]} − {LABELS[b]}", *(fmt(d[g][m]) for g, m in COLUMNS)])

    # The probe is compared with the own score on the expressions whose referent the model localizes.
    test = pd.read_parquet(runs / "probe.parquet")[[*KEYS, "query, linear"]]
    base_test, gap = base_x.merge(test, on=KEYS), []
    for k in [None, *order]:
        x = base_test if k is None else entries[k]["mean"].merge(test, on=KEYS)
        probe_x = x.assign(score_pick_num=x["query, linear"] * x["score_pick_den"])
        value = {m: float(x[f"{m}_num"].sum() / x[f"{m}_den"].sum()) for m in ("score_pick", "instance_choice")}
        change = {m: difference(x, base_test, m) for m in value}
        vs_probe = difference(x, probe_x, "score_pick")
        name = ["untrained", "–"] if k is None else [LABELS[k[0]], f"{k[1]:g}" + (" (best)" if best[k[0]] == k else "")]
        out["own_score_on_probe_test"]["untrained" if k is None else f"{k[0]}@{k[1]:g}"] = {
            "value": value, "minus_untrained": change, "score_pick_minus_probe": vs_probe}
        gap.append([*name, *(c for m in value for c in (f"{value[m]:.3f}", "–" if k is None else fmt(change[m]))), fmt(vs_probe)])

    return [
        "## 4. What counts as correct during training\n",
        "Best: the rate with the higher mean box IoU on ord.+rel. dev expressions. ± is the standard deviation over seeds.\n",
        md_table([*FIRST, "seeds", *HEAD, "best query's box IoU, all"], main),
        "\nDifference to the untrained model:\n", md_table([*FIRST, *HEAD], diff),
        "\nDifferences between variants, all at 1e-3:\n", md_table(["contrast", *HEAD], contrasts),
        f"\nDoes training close the gap to the probe? Test expressions of the probe; linear probe on the untrained queries: "
        f"{test['query, linear'].mean():.3f}.\n",
        md_table([*FIRST, "own score picks the referent", "change", "top query on the referent, if on the category", "change",
                  "own score − probe"], gap),
        "\nThe own score as a chooser on all dev expressions with at least two instances of the category:\n",
        md_table([*FIRST, *GROUPS], pick),
        "\nPer seed:\n", md_table([*FIRST, "seed", *HEAD], seed_rows),
        "\nTraining losses (first 100 → mean of the last 500 steps):\n",
        md_table([*FIRST, "seed", "classification", "box L1", "box GIoU", "time"], loss_rows)]


def report(runs: Path, results: Path) -> None:
    base_all = pd.read_parquet(runs / "baseline.parquet")
    base = base_all[base_all["in_paper_dev"]]
    out: dict = {"model": "IDEA-Research/grounding-dino-tiny", "published_acc": PUBLISHED}
    md = []

    acc = base_all.groupby("dataset")["iou"].agg(lambda x: float((x >= 0.5).mean()))
    out["all_dev_acc"] = {d: {"n": int((base_all["dataset"] == d).sum()), "acc50": acc[d]} for d in PUBLISHED}
    md += ["## Check: untrained model against published zero-shot accuracy\n",
           md_table(["dataset", "expressions (all dev)", "Acc@0.5, dev", "published P@1"],
                    [[d, str(v["n"]), f"{100 * v['acc50']:.1f}", ", ".join(f"{s} {x:.1f}" for s, x in PUBLISHED[d].items())]
                     for d, v in out["all_dev_acc"].items()])]

    out["baseline"] = {k: metrics(g) for k, g in groups_of(base).items()}
    md += ["## 1. Untrained model, dev expressions of `baseline_dev`\n",
           md_table(["relation", "n", "mean box IoU", "Acc@0.5", "instance choice", "wrong instance", "best query's box IoU"],
                    [[k, str(m["n"]), *(f"{m[c]:.3f}" for c in ("box_iou", "acc50", "instance_choice", "wrong_instance", "best_iou"))]
                     for k, m in out["baseline"].items()])]

    out["probe"], probe_md = probe_section(runs)
    top = average_seeds([base]).merge(pd.read_parquet(runs / "probe.parquet")[KEYS], on=KEYS)
    out["probe"]["top_query_on_referent"] = {
        k: {"n": int(g["instance_choice_den"].sum()),
            "value": float(g["instance_choice_num"].sum() / g["instance_choice_den"].sum())}
        for k, g in groups_of(top).items() if len(g)}
    md += ["## 2. Linear probe on frozen final decoder queries\n", probe_md,
           "\nActual overall top query on the referent, among test expressions where it lands on the category: "
           + ", ".join(f"{k} {v['value']:.3f} (n = {v['n']})" for k, v in out["probe"]["top_query_on_referent"].items()) + "\n"]

    lr_rows = []
    out["lr_check"] = []
    for path in sorted(runs.glob("lr_*.json"), key=lambda p: json.loads(p.read_text())["lr"]):
        cfg = json.loads(path.read_text())
        rec = pd.read_parquet(path.with_suffix(".parquet"))
        g = groups_of(rec)
        out["lr_check"].append({"lr": cfg["lr"], "steps": cfg["steps"], "metrics": {k: metrics(x) for k, x in g.items()}})
        lr_rows.append([f"{cfg['lr']:g}", str(cfg["steps"]), str(len(g["ord.+rel."])),
                        f"{metrics(g['ord.+rel.'])['box_iou']:.3f}", f"{metrics(g['all'])['box_iou']:.3f}"])
    if lr_rows:
        md += ["## 3. Learning-rate check (softmax variant only, dev subset)\n",
               md_table(["peak learning rate", "steps", "n ord.+rel.", "box IoU, ord.+rel.", "box IoU, all"], lr_rows)]

    out["runs"], out["contrasts"], out["own_score_on_probe_test"] = [], {}, {}
    md += training_section(runs, base, out)

    results.mkdir(parents=True, exist_ok=True)
    (results / "second_model.json").write_text(json.dumps(out, indent=1))
    md = [TITLE, CONCLUSIONS, SETUP, *md]
    (results / "second_model.md").write_text("\n".join(md))
    print("\n".join(md))
