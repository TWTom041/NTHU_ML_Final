"""Does SAM3-Sp, fine-tuned to pick ONE referent, still segment every instance of a concept?

Dev images; one prompt per COCO category with >= 1 non-crowd instance (the bare category
name), plus one absent category per image (seed 0; no annotation of it, crowd included).
A model's output is SAM 3's native one: every query with score > 0.5. `Sam3Processor` does
no de-duplication, so neither do we; the same numbers after greedy mask NMS (IoU 0.5) are
reported separately as a diagnostic.

Matching, per prompt in descending score: a prediction takes the unmatched GT mask with the
highest IoU if that IoU is >= 0.5. An unmatched prediction with at least half its area in
crowd regions of the category is ignored; any other is a false positive ("duplicate" if it
overlaps an already matched GT at IoU >= 0.5). A prediction's label does not depend on
lower-scoring ones, so one pass over all 200 queries gives the result at every threshold.

Per-query labels go to $ML_ROOT/concept_retention/<model>/<block>.npz; finished blocks are
skipped, so a rerun resumes and models can be added later. SAM3-Sp leaves the image encoder
unchanged, so the models of one run share the image features. `--summarize` needs no GPU and
covers every model whose blocks are complete.

    TIME=150 MEM=48G scripts/gpu_slot uv run python -m spatial_sam3.experiments.concept_retention plain control exhaustive
    MEM=16G scripts/art2 uv run python -m spatial_sam3.experiments.concept_retention --summarize
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO

from spatial_sam3.data import refcoco, splits
from spatial_sam3.experiments.sam3sp_mask_probe import load_model
from spatial_sam3.masks import upsample_mask_logits
from spatial_sam3.paths import DATA_ROOT, ML_ROOT, RESULTS_DIR

SEED = 0
MATCH_IOU = 0.5
CROWD_FRACTION = 0.5
NMS_IOU = 0.5
SCORE_THRESHOLD = 0.5  # Sam3Processor default
THRESHOLDS = np.arange(1, 100) / 100
BLOCK = 100  # images per output file
PROMPT_BATCH = 8
BOOTSTRAP = 1000
STATE_DIR = ML_ROOT / "concept_retention"
OUT = RESULTS_DIR / "concept_retention"
BUCKETS = {"all": (1, np.inf), "1 instance": (1, 1), "2-4 instances": (2, 4), "5+ instances": (5, np.inf)}


@dataclass
class ImagePrompts:
    image_id: int
    category_ids: list[int]  # present categories, then the absent one
    num_present: int


def build_prompts(coco: COCO, image_ids: list[int]) -> list[ImagePrompts]:
    rng = np.random.default_rng(SEED)
    out = []
    for image_id in image_ids:
        anns = coco.loadAnns(coco.getAnnIds(imgIds=[image_id]))
        annotated = {a["category_id"] for a in anns}
        present = sorted({a["category_id"] for a in anns if not a["iscrowd"]})
        absent = int(rng.choice(sorted(set(coco.cats) - annotated)))
        out.append(ImagePrompts(image_id, [*present, absent], len(present)))
    return out


def label(iou_gt: np.ndarray, crowd_fraction: np.ndarray) -> dict[str, np.ndarray]:
    """Labels of the predictions of one prompt, given in descending score order."""
    n, num_gt = iou_gt.shape
    tp = np.zeros(n, bool)
    if num_gt:
        free = np.ones(num_gt, bool)
        for q in np.flatnonzero(iou_gt.max(1) >= MATCH_IOU):
            candidates = np.where(free, iou_gt[q], -1)
            best = int(candidates.argmax())
            if candidates[best] >= MATCH_IOU:
                free[best] = False
                tp[q] = True
    ignored = ~tp & (crowd_fraction >= CROWD_FRACTION)
    duplicate = ~tp & ~ignored & (iou_gt >= MATCH_IOU).any(1)
    return {"tp": tp, "ignored": ignored, "duplicate": duplicate}


def nms_keep(iou: np.ndarray) -> np.ndarray:
    keep = np.ones(len(iou), bool)
    for q in range(len(iou)):
        if keep[q]:
            keep[q + 1 :] &= iou[q, q + 1 :] < NMS_IOU
    return keep


def pairwise(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Intersection and IoU of (N, HW) and (M, HW) float masks."""
    inter = a @ b.T
    union = a.sum(1)[:, None] + b.sum(1)[None] - inter
    return inter, inter / union.clamp(min=1)


def label_prompt(scores: torch.Tensor, mask_logits: torch.Tensor, gt: torch.Tensor, crowd: torch.Tensor, size) -> dict[str, np.ndarray]:
    """gt (K, HW) and crowd (1, HW) float masks of the prompt's category."""
    order = scores.argsort(descending=True, stable=True)
    pred = upsample_mask_logits(mask_logits[order], *size).flatten(1).float()
    iou_gt = pairwise(pred, gt)[1].cpu().numpy()
    crowd_fraction = ((pred @ crowd.T)[:, 0] / pred.sum(1).clamp(min=1)).cpu().numpy()
    keep = nms_keep(pairwise(pred, pred)[1].cpu().numpy())
    out = {"score": scores[order].cpu().numpy(), "kept": keep, **label(iou_gt, crowd_fraction)}
    for k, v in label(iou_gt[keep], crowd_fraction[keep]).items():
        full = np.zeros(len(keep), bool)
        full[keep] = v
        out[f"nms_{k}"] = full
    return out


@torch.inference_mode()
def run(coco: COCO, prompts: list[ImagePrompts], names: list[str], state: Path) -> None:
    blocks = [prompts[i : i + BLOCK] for i in range(0, len(prompts), BLOCK)]
    pending = {n: [b for b in range(len(blocks)) if not (state / n / f"{b:03d}.npz").exists()] for n in names}
    runners = {n: load_model("plain" if n == "plain" else f"sam3sp:{n}") for n in names if pending[n]}
    for name, runner in runners.items():
        trained = {k for k, p in runner.model.named_parameters() if p.requires_grad}
        assert not any("vision" in k for k in trained), f"{name} changes the image encoder"
        (state / name).mkdir(parents=True, exist_ok=True)
    for b, block in enumerate(blocks):
        active = [n for n in runners if b in pending[n]]
        if not active:
            continue
        rows: dict[str, list[dict]] = {n: [] for n in active}
        for item in block:
            info = coco.imgs[item.image_id]
            size = (info["height"], info["width"])
            image = Image.open(refcoco.image_path(info["file_name"])).convert("RGB")
            device = runners[active[0]].device
            features = runners[active[0]].encode_image(image)
            targets = []
            for cat in item.category_ids:
                anns = coco.loadAnns(coco.getAnnIds(imgIds=[item.image_id], catIds=[cat]))
                gt = [coco.annToMask(a) for a in anns if not a["iscrowd"]]
                crowd = [coco.annToMask(a) for a in anns if a["iscrowd"]]
                gt = np.stack(gt) if gt else np.zeros((0, *size), np.uint8)
                crowd = np.max(crowd, 0) if crowd else np.zeros(size, np.uint8)
                targets.append([torch.as_tensor(m, device=device).float() for m in (gt.reshape(len(gt), size[0] * size[1]), crowd.reshape(1, -1))])
            texts = [coco.cats[c]["name"] for c in item.category_ids]
            for name in active:
                for start in range(0, len(texts), PROMPT_BATCH):
                    g = runners[name].ground(features, texts[start : start + PROMPT_BATCH])
                    for p in range(g.logits.shape[0]):
                        k = start + p
                        gt, crowd = targets[k]
                        rows[name].append({
                            "image_id": item.image_id, "category_id": item.category_ids[k], "present": k < item.num_present, "num_gt": len(gt),
                            **label_prompt(g.scores[p], g.mask_logits[p], gt, crowd, size),
                        })
        for name in active:
            path = state / name / f"{b:03d}.npz"
            part = path.with_suffix(".part")
            with part.open("wb") as f:
                np.savez_compressed(f, **{key: np.stack([r[key] for r in rows[name]]) for key in rows[name][0]})
            part.rename(path)
        print(f"block {b + 1}/{len(blocks)}: {', '.join(active)}", flush=True)


# ---------------------------------------------------------------- metrics


def load_rows(name: str, num_blocks: int, state: Path) -> dict[str, np.ndarray] | None:
    paths = [state / name / f"{b:03d}.npz" for b in range(num_blocks)]
    if not all(p.exists() for p in paths):
        return None
    parts = [np.load(p) for p in paths]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}


def count_above(scores: np.ndarray, flags: np.ndarray) -> np.ndarray:
    """(P, Q) scores and flags -> (P, T): flagged queries with score > each threshold."""
    level = np.searchsorted(THRESHOLDS, scores.astype(np.float64), side="left")  # thresholds below the score
    hist = np.zeros((len(scores), len(THRESHOLDS) + 1))
    np.add.at(hist, (np.arange(len(scores))[:, None], level), flags)
    return hist[:, ::-1].cumsum(1)[:, ::-1][:, 1:]


def average_precision(tp: np.ndarray, weight: np.ndarray, num_gt: float) -> float:
    """Area under the interpolated precision-recall curve; rows in descending score order."""
    hits = np.cumsum(weight * tp)
    precision = hits / np.maximum(np.cumsum(weight), 1e-9)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    return float((envelope * weight * tp).sum() / num_gt)


def ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.divide(a, b, out=np.full(np.shape(a), np.nan), where=np.asarray(b) > 0)


def f1_curve(tp: np.ndarray, fp: np.ndarray, gt: np.ndarray) -> np.ndarray:
    return ratio(2 * tp, tp + fp + gt)


def evaluate(rows: dict[str, np.ndarray], image_ids: np.ndarray, weights: np.ndarray, half: np.ndarray) -> dict[str, np.ndarray]:
    """Every metric for each row of `weights` (B, I); row 0 is the unweighted sample."""
    image = np.searchsorted(image_ids, rows["image_id"])
    at = int(np.flatnonzero(THRESHOLDS == SCORE_THRESHOLD)[0])
    present, num_gt = rows["present"], rows["num_gt"].astype(float)

    def total(values: np.ndarray, select: np.ndarray, w: np.ndarray = weights) -> np.ndarray:
        """Weighted sum over images of per-prompt values (P,) or (P, T)."""
        per_image = np.zeros((len(image_ids), *values.shape[1:]))
        np.add.at(per_image, image[select], values[select])
        return w @ per_image

    out = {}
    for prefix, kept in (("", np.ones_like(rows["kept"])), ("nms_", rows["kept"])):
        tp = count_above(rows["score"], rows[f"{prefix}tp"])
        ignored = count_above(rows["score"], rows[f"{prefix}ignored"])
        output = count_above(rows["score"], kept)
        fp = output - tp - ignored
        for bucket, (low, high) in BUCKETS.items():
            sel = present & (num_gt >= low) & (num_gt <= high)
            t, f, n = total(tp[:, at], sel), total(fp[:, at], sel), total(num_gt, sel)
            prompts = total(np.ones(len(sel)), sel)
            key = f"{prefix}{bucket}"
            out[f"{key}|precision"], out[f"{key}|recall"], out[f"{key}|f1"] = ratio(t, t + f), ratio(t, n), f1_curve(t, f, n)
            out[f"{key}|predictions per prompt"] = ratio(total(output[:, at], sel), prompts)
            out[f"{key}|ignored per prompt"] = ratio(total(ignored[:, at], sel), prompts)
            out[f"{key}|gt per prompt"] = ratio(n, prompts)
            out[f"{key}|prompts with no output"] = ratio(total((output[:, at] == 0).astype(float), sel), prompts)
            if not prefix:
                dup = total(count_above(rows["score"], rows["duplicate"])[:, at], sel)
                out[f"{key}|duplicate share of FP"] = ratio(dup, f)
            q = np.broadcast_to(sel[:, None], rows["score"].shape) & kept & ~rows[f"{prefix}ignored"]
            order = np.argsort(-rows["score"][q], kind="stable")
            hit = rows[f"{prefix}tp"][q][order]
            owner = np.broadcast_to(image[:, None], q.shape)[q][order]
            out[f"{key}|ap50"] = np.array([average_precision(hit, w[owner], g) if g else np.nan for w, g in zip(weights, n)])
        absent = ~present
        any_output = total((output > 0).astype(float), absent)
        absents = total(np.ones(len(absent)), absent)
        out[f"{prefix}absent|any output"] = ratio(any_output[:, at], absents)
        # Threshold chosen on images with half == 0, all metrics measured on the others.
        choose = np.array([half == 0], float)
        curve = f1_curve(total(tp, present, choose), total(fp, present, choose), total(num_gt, present, choose)[:, None])[0]
        best = int(np.nanargmax(curve))
        held = weights * (half == 1)
        t, f, n = (total(x, present, held) for x in (tp, fp, num_gt))
        out[f"{prefix}held-out|threshold"] = np.full(len(weights), THRESHOLDS[best])
        out[f"{prefix}held-out|precision"] = ratio(t[:, best], t[:, best] + f[:, best])
        out[f"{prefix}held-out|recall"] = ratio(t[:, best], n)
        out[f"{prefix}held-out|f1"] = f1_curve(t[:, best], f[:, best], n)
        out[f"{prefix}held-out|f1 at 0.5"] = f1_curve(t[:, at], f[:, at], n)
        out[f"{prefix}held-out|absent any output"] = ratio(
            total((output[:, best] > 0).astype(float), absent, held), total(np.ones(len(absent)), absent, held))
    return out


def interval(values: np.ndarray) -> dict:
    low, high = np.nanpercentile(values[1:], [2.5, 97.5])
    return {"value": float(values[0]), "low": float(low), "high": float(high)}


def summarize(prompts: list[ImagePrompts], state: Path, out: Path) -> None:
    image_ids = np.array([p.image_id for p in prompts])
    num_blocks = -(-len(prompts) // BLOCK)
    rng = np.random.default_rng(SEED)
    n = len(image_ids)
    weights = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=BOOTSTRAP)])
    half = rng.permutation(n) % 2
    metrics, incomplete = {}, []
    for name in sorted((p.name for p in state.iterdir()), key=lambda s: (s != "plain", s != "control", s)):
        rows = load_rows(name, num_blocks, state)
        if rows is None:
            incomplete.append(name)
            continue
        assert np.array_equal(np.unique(rows["image_id"]), image_ids), f"{name}: labels of other images"
        metrics[name] = evaluate(rows, image_ids, weights, half)
        first = rows
    if not metrics:
        raise SystemExit(f"no model has all {num_blocks} blocks; incomplete: {incomplete}")
    present = first["present"]
    sizes = {b: int((present & (first["num_gt"] >= lo) & (first["num_gt"] <= hi)).sum()) for b, (lo, hi) in BUCKETS.items()}
    result = {
        "images": n, "prompts": sizes, "gt_instances": int(first["num_gt"].sum()), "absent_prompts": int((~present).sum()),
        "models": {m: {k: interval(v) for k, v in d.items()} for m, d in metrics.items()},
        "difference_vs_plain": {
            m: {k: interval(v - metrics["plain"][k]) for k, v in d.items()} for m, d in metrics.items() if m != "plain" and "plain" in metrics
        },
        "incomplete_models": incomplete,
    }
    out.with_suffix(".json").write_text(json.dumps(result, indent=2))
    out.with_suffix(".md").write_text(to_markdown(result))
    print(out.with_suffix(".md").read_text())


def table(models: dict, columns: list[tuple[str, str]], signed: bool = False) -> list[str]:
    fmt = "{value:+.3f} [{low:+.3f}, {high:+.3f}]" if signed else "{value:.3f} [{low:.3f}, {high:.3f}]"
    lines = ["| model | " + " | ".join(c for c, _ in columns) + " |", "|---|" + "---:|" * len(columns)]
    for name, m in models.items():
        cells = [f"{m[k]['value']:.2f}" if k.endswith("threshold") else fmt.format(**m[k]) for _, k in columns]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def to_markdown(result: dict) -> str:
    models = result["models"]
    core = [("precision", "precision"), ("recall", "recall"), ("F1", "f1"), ("AP@0.5", "ap50")]
    lines = [
        "# Concept retention: does SAM3-Sp still segment every instance?",
        "",
        f"{result['images']:,} dev images, prompt = COCO category name: {result['prompts']['all']:,} present (image, category) prompts with "
        f"{result['gt_instances']:,} non-crowd instances, and {result['absent_prompts']:,} absent-category prompts. Output = all queries with score > 0.5, "
        "no de-duplication (as Sam3Processor). Greedy matching at mask IoU >= 0.5; predictions mostly on crowd regions are ignored. Micro averages; "
        "AP@0.5 ranks all 200 queries of all present prompts by score (one pooled ranking, not a per-category mean). "
        f"Brackets: 95% bootstrap over images ({BOOTSTRAP:,} resamples). `plain` = SAM 3.",
    ]
    for bucket in BUCKETS:
        lines += ["", f"## {bucket} ({result['prompts'][bucket]:,} prompts)", ""]
        extra = [("predictions / prompt", "predictions per prompt"), ("GT / prompt", "gt per prompt"),
                 ("duplicates / FP", "duplicate share of FP"), ("no output", "prompts with no output")]
        lines += table(models, [(c, f"{bucket}|{k}") for c, k in core + extra])
    if result["difference_vs_plain"]:
        for bucket in BUCKETS:
            lines += ["", f"## Paired difference from plain SAM 3, {bucket}", ""]
            lines += table(result["difference_vs_plain"], [(c, f"{bucket}|{k}") for c, k in core], signed=True)
    lines += ["", "## Absent categories", ""] + table(models, [("prompts with any output", "absent|any output")])
    held = [("threshold", "threshold"), ("precision", "precision"), ("recall", "recall"), ("F1", "f1"),
            ("F1 at 0.5, same images", "f1 at 0.5"), ("absent prompts with any output", "absent any output")]
    lines += ["", "## Best threshold per model (max F1 on half of the images, measured on the other half)", ""]
    lines += table(models, [(c, f"held-out|{k}") for c, k in held])
    lines += ["", f"## Diagnostic: after greedy mask NMS (IoU {NMS_IOU}; not part of Sam3Processor)", ""]
    lines += table(models, [(c, f"nms_all|{k}") for c, k in core] + [("predictions / prompt", "nms_all|predictions per prompt")])
    lines += ["", "Same, best threshold per model on held-out images:", ""]
    lines += table(models, [(c, f"nms_held-out|{k}") for c, k in held])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="*", help="`plain` or a condition in $ML_ROOT/ckpt/sam3sp")
    parser.add_argument("--summarize", action="store_true", help="write the tables from the saved labels")
    parser.add_argument("--limit", type=int, help="smoke test on the first N images; writes nothing to results/")
    args = parser.parse_args()
    coco = COCO(str(DATA_ROOT / "coco/annotations/instances_train2014.json"))
    prompts = build_prompts(coco, sorted(splits.read_split("dev")))[: args.limit]
    state = STATE_DIR if args.limit is None else ML_ROOT / f"concept_retention_smoke{args.limit}"
    if args.models:
        run(coco, prompts, args.models, state)
    if args.summarize:
        summarize(prompts, state, OUT if args.limit is None else state.with_name(f"{state.name}_summary"))


if __name__ == "__main__":
    main()
