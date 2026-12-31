"""Ref-L4 (JierunChen/Ref-L4) expressions, normalized to one row per caption (SPEC D1).

Ref-L4 annotates **boxes only** (`bbox` = COCO-style [x, y, w, h] in pixels). Its images
come from two sources, recognizable by the `coco_` / `o365_` id prefixes:

  coco  COCO train2014 images (the RefCOCO/+/g val/test images); `bbox_id` = `coco_<COCO
        annotation id>`, so the COCO instance mask is attached as `segmentation`.
  o365  Objects365 images; boxes only, `segmentation` is None.

Evaluation therefore uses **box IoU** (top-1 query box vs GT box) on every row, as the
official Ref-L4 protocol does, and additionally mask IoU on the COCO-sourced rows.

The val and test splits annotate the same objects with different captions (one raw, one
rewritten), so they share images and boxes.

    CPUS=4 MEM=16G TIME=60 scripts/art2 uv run python -m spatial_sam3.data.refl4
"""

import json
import os
import shutil
import tarfile
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download

from spatial_sam3.data import refcoco, splits
from spatial_sam3.lexicon import RELATION_TYPES, default_lexicon
from spatial_sam3.paths import DATA_ROOT, DERIVED_DIR

HF_REPO = "JierunChen/Ref-L4"
HF_REVISION = "d62c4f4e5f3a639b34adab34e5c8ffeb39f168c1"
REFL4_DIR = DATA_ROOT / "refl4"
HF_DIR = REFL4_DIR / "hf"
IMAGES_DIR = REFL4_DIR / "images"
EXPRESSIONS_PATH = REFL4_DIR / "expressions.parquet"
COCO_ANNOTATIONS = DATA_ROOT / "coco/annotations/instances_train2014.json"
SUMMARY_PATH = DERIVED_DIR / "refl4_summary.md"
SPLITS = ("val", "test")
# SAM3's text encoder context (VETextEncoder.context_length); longer prompts are cut to
# SOT + 30 BPE tokens + EOT before encoding.
SAM3_CONTEXT_LENGTH = 32
BBOX_MATCH_TOL = 1.0  # px; Ref-L4 COCO boxes must equal the COCO annotation's box


def download() -> None:
    """Parquet annotations + images.tar.gz (3.5 GB) into $DATA_ROOT/refl4."""
    snapshot_download(
        HF_REPO,
        revision=HF_REVISION,
        repo_type="dataset",
        local_dir=HF_DIR,
        allow_patterns=["README.md", "*.parquet", "images.tar.gz"],
    )
    if IMAGES_DIR.exists():
        return
    partial = REFL4_DIR / "images.partial"
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    with tarfile.open(HF_DIR / "images.tar.gz") as tar:
        tar.extractall(partial, filter="data")
    os.rename(partial, IMAGES_DIR)


def _sam3_tokenizer():
    from sam3.model.tokenizer_ve import SimpleTokenizer

    return SimpleTokenizer(bpe_path=str(files("sam3") / "assets/bpe_simple_vocab_16e6.txt.gz"))


def _coco_annotations(ann_ids: set[int]) -> dict[int, dict]:
    with open(COCO_ANNOTATIONS) as f:
        anns = json.load(f)["annotations"]
    return {a["id"]: a for a in anns if a["id"] in ann_ids}


def build_expressions() -> pd.DataFrame:
    raw = pd.concat(
        [pd.read_parquet(HF_DIR / f"ref-l4-{s}.parquet") for s in SPLITS], ignore_index=True
    )
    source = raw["image_id"].str.split("_").str[0]
    if not set(source) <= {"coco", "o365"}:
        raise ValueError(f"unexpected image sources {sorted(set(source))}")
    is_coco = source == "coco"
    if not raw.loc[is_coco, "file_name"].str.startswith("COCO_train2014_").all():
        raise ValueError("COCO-sourced Ref-L4 images outside train2014")
    coco_ann_ids = raw.loc[is_coco, "bbox_id"].str.removeprefix("coco_").astype(int)
    coco_anns = _coco_annotations(set(coco_ann_ids))

    tokenizer = _sam3_tokenizer()
    lexicon = default_lexicon()
    window = SAM3_CONTEXT_LENGTH - 2  # SOT and EOT
    rows = []
    for r, src in zip(raw.itertuples(index=False), source):
        bbox = [float(v) for v in r.bbox]
        coco_image_id = coco_ann_id = None
        segmentation = None
        if src == "coco":
            coco_image_id = int(r.image_id.removeprefix("coco_"))
            coco_ann_id = int(r.bbox_id.removeprefix("coco_"))
            ann = coco_anns[coco_ann_id]
            if ann["image_id"] != coco_image_id:
                raise ValueError(f"Ref-L4 id {r.id}: COCO annotation {coco_ann_id} is on another image")
            if np.abs(np.subtract(ann["bbox"], bbox)).max() > BBOX_MATCH_TOL:
                raise ValueError(f"Ref-L4 id {r.id}: box differs from COCO annotation {coco_ann_id}")
            segmentation = json.dumps(ann["segmentation"])
        tokens = tokenizer.encode(r.caption)
        rows.append(
            {
                "dataset": "refl4",
                "split": r.split,
                "ann_id": int(r.id),
                "source": src,
                "image_id": r.image_id,
                "coco_image_id": coco_image_id,
                "bbox_id": r.bbox_id,
                "coco_ann_id": coco_ann_id,
                "file_name": r.file_name,
                "height": int(r.height),
                "width": int(r.width),
                "category_id": r.ori_category_id,
                "sentence": r.caption,
                "is_rewrite": bool(r.is_rewrite),
                "bbox_xywh": bbox,
                "segmentation": segmentation,
                "num_words": len(r.caption.split()),
                "num_tokens": len(tokens) + 2,
                "relation": lexicon.classify(r.caption),
                # Relation type of the part SAM3 actually encodes (None if the spatial
                # terms all fall beyond the 32-token context).
                "relation_in_context": lexicon.classify(tokenizer.decode(tokens[:window])),
            }
        )
    df = pd.DataFrame(rows)
    df["coco_image_id"] = df["coco_image_id"].astype("Int64")
    df["coco_ann_id"] = df["coco_ann_id"].astype("Int64")
    df["truncated"] = df["num_tokens"] > SAM3_CONTEXT_LENGTH
    if df["ann_id"].duplicated().any():
        raise ValueError("duplicate Ref-L4 annotation ids")
    missing = sorted(set(df["file_name"]) - {p.name for p in IMAGES_DIR.iterdir()})
    if missing:
        raise ValueError(f"{len(missing)} Ref-L4 images missing from {IMAGES_DIR}, e.g. {missing[:3]}")
    return df


def load_expressions() -> pd.DataFrame:
    return pd.read_parquet(EXPRESSIONS_PATH)


def image_path(file_name: str) -> Path:
    return IMAGES_DIR / file_name


def coco_image_ids(expressions: pd.DataFrame) -> set[int]:
    return set(int(i) for i in expressions["coco_image_id"].dropna())


def _relation_table(df: pd.DataFrame) -> list[str]:
    cols = (*RELATION_TYPES, "non-spatial")
    lines = [
        "| split | source | expressions | spatial | " + " | ".join(cols) + " | spatial in SAM3 context |",
        "|---|---|---:|---:|" + "---:|" * len(cols) + "---:|",
    ]
    for split in SPLITS:
        s = df[df["split"] == split]
        for source, g in [*s.groupby("source", sort=True), ("all", s)]:
            rel = g["relation"].fillna("non-spatial").value_counts()
            lines.append(
                f"| {split} | {source} | {len(g)} | {int(g['relation'].notna().sum())} | "
                + " | ".join(str(int(rel.get(c, 0))) for c in cols)
                + f" | {int(g['relation_in_context'].notna().sum())} |"
            )
    return lines


def _length_table(df: pd.DataFrame) -> list[str]:
    lines = [
        "| split | subset | n | words mean | words median | words p90 | words max | SAM3 tokens mean | truncated at 32 tokens |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split in SPLITS:
        s = df[df["split"] == split]
        subsets = [("all", s), ("spatial", s[s["relation"].notna()])]
        subsets += [(rel, s[s["relation"] == rel]) for rel in RELATION_TYPES]
        subsets.append(("non-spatial", s[s["relation"].isna()]))
        for name, g in subsets:
            w = g["num_words"]
            lines.append(
                f"| {split} | {name} | {len(g)} | {w.mean():.1f} | {w.median():.0f} | "
                f"{w.quantile(0.9):.0f} | {w.max()} | {g['num_tokens'].mean():.1f} | "
                f"{g['truncated'].mean():.1%} |"
            )
    return lines


def _term_table(df: pd.DataFrame, top: int = 8) -> list[str]:
    """Most frequent lexicon phrases deciding each relation type (val + test)."""
    lexicon = default_lexicon()
    lines = ["| relation | captions | most frequent matched phrases (share of captions) |", "|---|---:|---|"]
    for rel in RELATION_TYPES:
        g = df[df["relation"] == rel]
        counts: dict[str, int] = {}
        for sentence in g["sentence"]:
            text = sentence.lower()
            if lexicon.exclude is not None:
                text = lexicon.exclude.sub(" ", text)
            for term in set(lexicon.patterns[rel].findall(text)):
                counts[term] = counts.get(term, 0) + 1
        ranked = sorted(counts.items(), key=lambda kv: -kv[1])[:top]
        terms = ", ".join(f"`{t}` {c / len(g):.0%}" for t, c in ranked)
        lines.append(f"| {rel} | {len(g)} | {terms} |")
    return lines


def leakage_counts(expressions: pd.DataFrame) -> dict[str, int]:
    """Ref-L4 COCO images that are also in each of our image splits."""
    ids = coco_image_ids(expressions)
    return {name: len(ids & splits.read_split(name)) for name in ("eval", "dev", "synth_pool")}


def summarize(df: pd.DataFrame) -> str:
    val, test = (df[df["split"] == s] for s in SPLITS)
    shared_boxes = len(set(val["bbox_id"]) & set(test["bbox_id"]))
    shared_images = len(set(val["image_id"]) & set(test["image_id"]))
    coco_ids = coco_image_ids(df)
    leak = leakage_counts(df)
    parts = [
        "# Ref-L4 spatial subsets (lexicon v1)",
        "",
        f"Source: `{HF_REPO}` (`ref-l4-val.parquet`, `ref-l4-test.parquet`, `images.tar.gz`). "
        f"Built by `spatial_sam3.data.refl4` -> `$DATA_ROOT/refl4/expressions.parquet`.",
        "",
        "## What Ref-L4 provides",
        "",
        f"- {len(df)} captions ({len(val)} val, {len(test)} test) on {df['image_id'].nunique()} images, "
        f"{df['bbox_id'].nunique()} distinct objects, {df['category_id'].nunique()} source category ids "
        "(`ori_category_id`: COCO and Objects365 ids; Ref-L4's evaluator maps COCO ids onto Objects365's 365 classes).",
        "- Ground truth is a **box only** (`bbox` [x, y, w, h], pixels). Images come from COCO "
        "train2014 (`coco_*`, the RefCOCO/+/g val/test images) and Objects365 (`o365_*`).",
        f"- COCO-sourced rows: `bbox_id` = `coco_<COCO annotation id>`; every box equals the COCO "
        f"annotation box (tolerance {BBOX_MATCH_TOL} px, asserted), so the COCO instance mask is attached as "
        "`segmentation`. Objects365 rows have no mask.",
        f"- val and test annotate the **same objects** with different captions: {shared_boxes} of "
        f"{val['bbox_id'].nunique()} val objects and {shared_images} images also appear in test.",
        "- Evaluation: **box IoU** of the top-1 query box vs the GT box on every row (Ref-L4's own "
        "protocol is box Acc@0.5); **mask IoU** additionally on the COCO-sourced subset only.",
        "",
        "## Spatial subsets per split and relation type",
        "",
        "`spatial in SAM3 context`: the relation type is still detected in the part of the caption SAM3 "
        f"encodes (first {SAM3_CONTEXT_LENGTH - 2} BPE tokens).",
        "",
        *_relation_table(df),
        "",
        "Relation type = highest-priority type (relative > ordinal > absolute) with a lexicon match. "
        "Ref-L4 captions are long, so most contain some relation word:",
        "",
        *_term_table(df),
        "",
        "## Expression length",
        "",
        f"SAM3 tokens include SOT/EOT; SAM3 truncates prompts longer than {SAM3_CONTEXT_LENGTH} tokens.",
        "",
        *_length_table(df),
        "",
        "## Leakage (SPEC D4)",
        "",
        f"Ref-L4 COCO images: {len(coco_ids)}. Overlap with our image splits: "
        f"eval (RefCOCO/+/g val/test) {leak['eval']}, dev {leak['dev']}, synth_pool {leak['synth_pool']}. "
        "`splits.check_leakage` treats every Ref-L4 COCO image as an evaluation image.",
        "",
    ]
    return "\n".join(parts)


def prepare() -> pd.DataFrame:
    """Download, build the expressions table, and write the summary."""
    download()
    df = build_expressions()
    df.to_parquet(EXPRESSIONS_PATH)
    SUMMARY_PATH.write_text(summarize(df))
    return df


def main() -> None:
    df = prepare()
    print(SUMMARY_PATH.read_text())
    splits.check_leakage(refcoco.load_expressions(), df)
    print("Leakage check passed (RefCOCO/+/g + Ref-L4).")


if __name__ == "__main__":
    main()
