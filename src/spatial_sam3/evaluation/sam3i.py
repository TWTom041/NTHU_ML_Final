"""SAM3-I (arXiv 2512.04585, Stage 3 checkpoint) on the official RefCOCO/+/g splits.

The authors' code has no licence and is not part of this repository: a clone and the released
files are read from $ML_ROOT (SAM3-I/, checkpoint_model.pt = the `model` entry of their
checkpoint.pt, sam3i_datasets/ = their annotation JSONs). The model is built and called as in
their scripts/inference.py (category `simple`, stage 1_1, 1008 px, bf16 autocast), except that
all expressions of an image share one image encoding.

Two read-outs of the same forward pass:
  best    the highest-scoring query, always returned (this project's protocol)
  theirs  the highest-scoring query if its score exceeds 0.5, else an empty mask, IoU 0
          (scripts/eval.sh for RefCOCO: DET_THRESHOLD=0.5, --keep_top1)

    python -m spatial_sam3.evaluation.sam3i run --out records.jsonl [--limit 20] [--pad]   GPU, resumable
    python -m spatial_sam3.evaluation.sam3i overlap --out overlap.json             training images, parameters
    python -m spatial_sam3.evaluation.sam3i report records.jsonl overlap.json      results/sam3i.*
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from spatial_sam3.data import refcoco
from spatial_sam3.evaluation.latency import load_sample
from spatial_sam3.masks import upsample_mask_logits
from spatial_sam3.paths import ML_ROOT, RESULTS_DIR

THRESHOLD = 0.5
RESOLUTION = 1008
BATCH = 16
STAGE, TEXT_TYPE = "1_1", 2  # their `simple` category: sentences that name the target
BOOTSTRAP = 10_000
SPLITS = [(d, s) for d, splits in refcoco.EVAL_SPLITS.items() for s in splits]
LABELS = {"refcoco": "RefCOCO", "refcoco+": "RefCOCO+", "refcocog": "RefCOCOg"}


def build_model(root: Path = ML_ROOT) -> torch.nn.Module:
    package = root / "SAM3-I/sam3"
    sys.path.insert(0, str(package))
    from sam3 import build_sam3_image_model

    checkpoint = root / "checkpoint_model.pt"
    model = build_sam3_image_model(
        bpe_path=str(package / "assets/bpe_simple_vocab_16e6.txt.gz"), checkpoint_path=str(checkpoint), eval_mode=True,
        enable_segmentation=True, device="cuda", load_from_HF=False, inst_stage=STAGE,
        adapter_config={"adapter_dim": 64, "adapter_heads": 4, "adapter_scale": 1.0})
    # Their loader silently skips missing and mismatching weights.
    saved = torch.load(checkpoint, map_location="cpu", mmap=True)["model"]
    state = model.state_dict()
    del model.backbone.text  # unused second copy of the text encoder left by their loader
    state = {k: v for k, v in state.items() if not k.startswith("backbone.text.")}
    bad = [k for k, v in state.items() if k not in saved or not torch.equal(saved[k], v.cpu())]
    if bad:
        raise RuntimeError(f"{len(bad)} weights not loaded from the checkpoint: {bad[:8]}")
    return model


def preprocess(image: Image.Image) -> torch.Tensor:
    from torchvision.transforms import functional as F

    return F.normalize(F.to_tensor(F.resize(image, (RESOLUTION, RESOLUTION))), [0.5] * 3, [0.5] * 3)[None].cuda()


@torch.inference_mode()
def ground(model, features: dict, size: tuple[int, int], sentences: list[str], pad: bool = False):
    """Per sentence: best score, best mask, as ((N,) scores, (N, H, W) bool masks), given
    `model.backbone.forward_image` features; call under autocast. `pad` fills every batch to BATCH
    prompts (ROCm compiles kernels for each new batch size)."""
    from sam3.model.data_misc import FindStage

    w, h = size
    scores, masks = [], []
    for start in range(0, len(sentences), BATCH):
        chunk = sentences[start : start + BATCH]
        real = len(chunk)
        if pad:
            chunk = chunk + [chunk[-1]] * (BATCH - real)
        n = len(chunk)
        stage = FindStage(img_ids=torch.zeros(n, dtype=torch.long, device="cuda"), text_ids=torch.arange(n, device="cuda"),
                          input_boxes=None, input_boxes_mask=None, input_boxes_label=None, input_points=None,
                          input_points_mask=None)
        text = model.backbone.forward_text(captions=chunk, text_type=TEXT_TYPE, device="cuda")
        out = model.forward_grounding(backbone_out={**features, **text}, find_input=stage, find_target=None,
                                      geometric_prompt=model._get_dummy_prompt(n), text_type=TEXT_TYPE)
        prob = (out["pred_logits"].sigmoid() * out["presence_logit_dec"].sigmoid().unsqueeze(1)).max(-1).values.float()
        top = prob[:real].max(1)
        scores.append(top.values)
        masks.append(upsample_mask_logits(out["pred_masks"][torch.arange(real, device="cuda"), top.indices].float(), h, w))
    return torch.cat(scores), torch.cat(masks)


def run(out: Path, limit: int | None, pad: bool) -> None:
    expressions = refcoco.load_expressions()
    expressions = expressions[expressions["split"] != "train"]
    done = set()
    if out.exists():
        done = {json.loads(line)["image_id"] for line in out.read_text().splitlines()}
    groups = [(i, g) for i, g in expressions.groupby("image_id") if i not in done][:limit]
    model = build_model()
    print(torch.__version__, torch.cuda.get_device_name(), f"{len(done)} images done, {len(groups)} to go", flush=True)
    start = time.perf_counter()
    with open(out, "a") as f:
        for k, (image_id, rows) in enumerate(groups):
            image = Image.open(refcoco.image_path(rows.iloc[0].file_name)).convert("RGB")
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                features = model.backbone.forward_image(preprocess(image))
                scores, masks = ground(model, features, image.size, list(rows["sentence"]), pad)
            gts: dict[int, torch.Tensor] = {}
            for r in rows.itertuples(index=False):
                if r.ann_id not in gts:
                    gts[r.ann_id] = torch.as_tensor(refcoco.decode_mask(r.segmentation, r.height, r.width), device="cuda").bool()
            gt = torch.stack([gts[a] for a in rows["ann_id"]])
            inter = (masks & gt).flatten(1).sum(1).tolist()
            union = (masks | gt).flatten(1).sum(1).tolist()
            gt_area = gt.flatten(1).sum(1).tolist()
            f.write(json.dumps({"image_id": int(image_id), "rows": [
                [r.dataset, r.split, int(r.sent_id), s, i, u, a]
                for r, s, i, u, a in zip(rows.itertuples(index=False), scores.tolist(), inter, union, gt_area)]}) + "\n")
            if k % 50 == 0:
                f.flush()
                print(f"  {k}/{len(groups)} images, {time.perf_counter() - start:.0f} s", flush=True)
    print(f"finished in {time.perf_counter() - start:.0f} s", flush=True)


def count_parameters() -> dict:
    """From the checkpoint. Their loader leaves a second, unused copy of the text encoder in
    `backbone.text` (the forward pass uses `backbone.language_backbone`); it is not counted."""
    saved = torch.load(ML_ROOT / "checkpoint_model.pt", map_location="cpu", mmap=True)["model"]
    size = {k: v.numel() for k, v in saved.items()
            if not k.startswith("backbone.text.") and not k.endswith(("freqs_cis", "attn_mask"))}
    trained = {k: n for k, n in size.items() if "adapter" in k or k.split(".")[0].endswith("_proj")}
    simple = {k: n for k, n in trained.items() if "adapter" in k and "adapter2" not in k and "adapter12" not in k}
    text = {k for k in trained if k.startswith("backbone.language_backbone.")}
    # Every weight matrix of the text adapters is zero, so their layer norms feed into zeros and only
    # the output biases act.
    matrices = [k for k in text if saved[k].ndim > 1]
    if any(saved[k].any() for k in matrices):
        raise RuntimeError("text adapters have non-zero weight matrices: the count of acting parameters is wrong")
    acting = {k: int((saved[k] != 0).sum()) for k in simple if not (k in text and ".norm" in k)}
    return {"total": sum(size.values()), "trained": sum(trained.values()),
            "trained_text_adapters": sum(trained[k] for k in text),
            "text_adapter_matrices_all_zero": sum(trained[k] for k in matrices),
            "trained_for_simple_sentences": sum(simple.values()),
            "nonzero_and_acting_for_simple_sentences": sum(acting.values())}


def their_refcoco_set(expressions: pd.DataFrame) -> list[int]:
    """sent_ids of the expressions scripts/eval.sh scores for RefCOCO: the first sentence of each
    object entry in RefCOCO/sam3i_val.json."""
    data = json.loads((ML_ROOT / "sam3i_datasets/RefCOCO/sam3i_val.json").read_text())
    sentences = {i["id"]: i["text_inst_input"]["simple_query"][0] for i in data["images"]}
    val = expressions[(expressions["dataset"] == "refcoco") & (expressions["split"] == "val")]
    index = {(r.ref_id, r.sentence.strip().lower()): r.sent_id for r in val.itertuples(index=False)}
    keys = [(a["ref_id"], sentences[a["image_id"]].strip().lower()) for a in data["annotations"]]
    lost = [k for k in keys if k not in index]
    print(f"their RefCOCO val: {len(keys)} entries, {len(lost)} not matched to our expressions {lost[:5]}", flush=True)
    return [int(index[k]) for k in keys if k in index]


def overlap(out: Path) -> None:
    """Evaluation images in SAM3-I's released training JSONs. COCO 2014 and 2017 share image ids."""
    expressions = refcoco.load_expressions()
    evaluation = expressions[expressions["split"] != "train"]
    sample_images = set(load_sample()["image_id"])
    result: dict = {"training_files": {}}
    union: set[int] = set()
    objects: set[int] = set()  # COCO annotation ids of targets, where the files give them
    queries: set[tuple[int, str]] = set()
    for path in sorted((ML_ROOT / "sam3i_datasets").rglob("sam3i_train.json")):
        data = json.loads(path.read_text())
        names = [Path(i["file_name"]).stem.split("_")[-1] for i in data["images"]]
        ids = {int(n) for n in names if n.isdigit() and len(n) == 12}
        folders = sorted({str(Path(i["file_name"]).parent) for i in data["images"]})[:5]
        union |= ids
        objects |= {int(a[k]) for a in data["annotations"] for k in ("ann_id", "original_ann_id") if isinstance(a.get(k), int)}
        for image in data["images"]:
            stem = Path(image["file_name"]).stem.split("_")[-1]
            if stem.isdigit() and len(stem) == 12:
                queries |= {(int(stem), q.strip().lower()) for q in image["text_inst_input"].get("simple_query", [])}
        result["training_files"][path.parent.name] = {
            "images_entries": len(data["images"]), "annotations": len(data["annotations"]), "coco_images": len(ids),
            "folders": folders, "evaluation_images": len(ids & set(evaluation["image_id"])),
        }
        print(path.parent.name, result["training_files"][path.parent.name], flush=True)
    result["evaluation_images"] = int(evaluation["image_id"].nunique())
    result["evaluation_images_in_training"] = len(union & set(evaluation["image_id"]))
    result["evaluation_expressions"] = len(evaluation)
    result["evaluation_expressions_object_in_training"] = int(evaluation["ann_id"].isin(objects).sum())
    result["evaluation_expressions_same_image_and_sentence_in_training"] = sum(
        (i, t.strip().lower()) in queries for i, t in zip(evaluation["image_id"], evaluation["sentence"]))
    result["sample_images"] = len(sample_images)
    result["sample_images_in_training"] = len(union & sample_images)
    result["splits"] = {f"{d}-{s}": {"images": int(g["image_id"].nunique()), "in_training": int(g["image_id"].drop_duplicates().isin(union).sum())}
                        for (d, s), g in evaluation.groupby(["dataset", "split"])}
    print(result, flush=True)
    result["evaluation_images_not_in_training"] = sorted(int(i) for i in set(evaluation["image_id"]) - union)
    result["their_refcoco_val_sent_ids"] = their_refcoco_set(expressions)
    result["parameters"] = count_parameters()
    print(result["parameters"], flush=True)
    out.write_text(json.dumps(result))


def metrics(df: pd.DataFrame) -> dict:
    """gIoU / cIoU / P@0.5 of both read-outs, and gIoU of SAM3-Sp and SAM 3 on the same expressions."""
    accepted = df["score"] > THRESHOLD
    theirs = df["iou"].where(accepted, 0.0)
    return {
        "n": len(df),
        "best": {"gIoU": df["iou"].mean(), "cIoU": df["inter"].sum() / df["union"].sum(), "P@0.5": (df["iou"] >= 0.5).mean()},
        "theirs": {
            "gIoU": theirs.mean(),
            "cIoU": df["inter"].where(accepted, 0).sum() / df["union"].where(accepted, df["gt_area"]).sum(),
            "P@0.5": (theirs >= 0.5).mean(), "rejected": 1 - accepted.mean(),
        },
        **{m: {"gIoU": df[f"{m}_iou"].mean(), "cIoU": df[f"{m}_inter"].sum() / df[f"{m}_union"].sum(),
               "P@0.5": (df[f"{m}_iou"] >= 0.5).mean()} for m in ("sam3sp", "sam3")},
        "sam3sp_minus_best": paired(df["sam3sp_iou"] - df["iou"], df["image_id"]),
    }


def paired(delta: pd.Series, images: pd.Series) -> list[float]:
    """Mean difference and 95% bootstrap interval, resampling images."""
    groups = delta.groupby(images.to_numpy()).agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(0)
    means = []
    for _ in range(BOOTSTRAP):
        s = groups[rng.integers(0, len(groups), len(groups))].sum(0)
        means.append(s[0] / s[1])
    return [float(delta.mean()), *(float(v) for v in np.percentile(means, [2.5, 97.5]))]


def load_records(path: Path) -> pd.DataFrame:
    rows = [(rec["image_id"], *row) for rec in map(json.loads, path.read_text().splitlines()) for row in rec["rows"]]
    df = pd.DataFrame(rows, columns=["image_id", "dataset", "split", "sent_id", "score", "inter", "union", "gt_area"])
    df["iou"] = df["inter"] / df["union"]
    parts = []
    for d, s in SPLITS:
        part = df[(df["dataset"] == d) & (df["split"] == s)]
        for m in ("sam3sp", "sam3"):
            ref = pd.DataFrame(json.loads((RESULTS_DIR / f"official_full/{d}-{s}-full/{m}.json").read_text())["records"])
            columns = {c: f"{m}_{c}" for c in ("iou", "inter", "union")}
            extra = ["relation"] if m == "sam3sp" else []
            part = part.merge(ref[["sent_id", *extra, *columns]].rename(columns=columns), on="sent_id", validate="one_to_one")
        if len(part) != len(ref):
            raise RuntimeError(f"{d}-{s}: {len(part)} records for {len(ref)} expressions")
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def report(records: Path, overlap_path: Path) -> None:
    df = load_records(records)
    training = json.loads(overlap_path.read_text())
    unseen = df["image_id"].isin(training.pop("evaluation_images_not_in_training"))
    refcoco_val = df[(df["dataset"] == "refcoco") & (df["split"] == "val")]
    theirs = refcoco_val[refcoco_val["sent_id"].isin(training.pop("their_refcoco_val_sent_ids"))]
    sample = load_sample()[["dataset", "sent_id"]].merge(df, on=["dataset", "sent_id"], how="left", validate="one_to_one")
    relational = df["relation"].isin(["ordinal", "relative"])
    subsets = {"300 spatial expressions (speed table)": sample}
    subsets["RefCOCO val, first sentence of each object (their evaluation set)"] = theirs
    subsets |= {f"{LABELS[d]} {s}": df[(df["dataset"] == d) & (df["split"] == s)] for d, s in SPLITS}
    subsets |= {"ordinal and relative, all splits": df[relational],
                "all splits, image not in SAM3-I's training files": df[unseen],
                "ordinal and relative, image not in SAM3-I's training files": df[relational & unseen]}
    result = {name: metrics(g) for name, g in subsets.items() if len(g)}
    (RESULTS_DIR / "sam3i.json").write_text(json.dumps({
        "parameters": training.pop("parameters"),
        "metrics": result, "training_overlap": training,
        "records": {c: df[c].round(5).tolist() for c in ("dataset", "split", "sent_id", "score", "inter", "union")},
    }))
    pct = lambda m: f"{100 * m['gIoU']:.1f} / {100 * m['cIoU']:.1f} / {100 * m['P@0.5']:.1f}"  # noqa: E731
    table = ["| expressions | n | SAM3-I, best query | SAM3-I, their read-out | SAM3-Sp | SAM 3 | gIoU, SAM3-Sp minus SAM3-I (best query) |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for name, m in result.items():
        delta, lo, hi = (100 * v for v in m["sam3sp_minus_best"])
        table.append(f"| {name} | {m['n']} | {pct(m['best'])} | {pct(m['theirs'])} | {pct(m['sam3sp'])} | {pct(m['sam3'])} "
                     f"| {delta:+.1f} [{lo:+.1f}, {hi:+.1f}] |")
    files = ["| training file | COCO images | of our 6,549 evaluation images |", "| --- | --- | --- |"]
    files += [f"| {k} | {v['coco_images']} | {v['evaluation_images']} |" for k, v in training["training_files"].items()]
    path = RESULTS_DIR / "sam3i.md"
    old = path.read_text() if path.exists() else ""
    notes = old[old.index("## Notes"):old.index("## Training files")].strip() if "## Notes" in old else "## Notes"
    path.write_text("\n\n".join(["# SAM3-I on our evaluation sets", "gIoU / cIoU / P@0.5, in %.", "\n".join(table), notes,
                                 "## Training files", "\n".join(files)]) + "\n")
    print(path.read_text())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, help="number of images")
    p.add_argument("--pad", action="store_true", help="constant batch size (ROCm)")
    p = sub.add_parser("overlap")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("report")
    p.add_argument("records", type=Path)
    p.add_argument("overlap", type=Path)
    args = ap.parse_args()
    if args.command == "run":
        run(args.out, args.limit, args.pad)
    elif args.command == "overlap":
        overlap(args.out)
    else:
        report(args.records, args.overlap)


if __name__ == "__main__":
    main()
