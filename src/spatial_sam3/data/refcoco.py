"""RefCOCO / RefCOCO+ / RefCOCOg expressions, normalized to one row per sentence.

Source: the `jxu124/*` Hugging Face mirrors of the original `refer` annotations
(UNC splits for RefCOCO/+, UMD splits for RefCOCOg), which carry COCO segmentation.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download
from pycocotools import mask as mask_utils

from spatial_sam3.paths import COCO_TRAIN2014, REFCOCO_DIR

HF_REPOS = {
    "refcoco": "jxu124/refcoco",
    "refcoco+": "jxu124/refcocoplus",
    "refcocog": "jxu124/refcocog",
}
HF_REVISIONS = {
    "refcoco": "9fba8200c5326e996f789191f095bd464ef1d09e",
    "refcoco+": "12e20b0b6039fbf656e89e2f26597e84c1037847",
    "refcocog": "55319436ad54b9480cefda6b9d64397de92456dd",
}
EVAL_SPLITS = {
    "refcoco": ("val", "testA", "testB"),
    "refcoco+": ("val", "testA", "testB"),
    "refcocog": ("val", "test"),
}
EXPRESSIONS_PATH = REFCOCO_DIR / "expressions.parquet"


def _load_raw(dataset: str) -> pd.DataFrame:
    root = Path(
        snapshot_download(HF_REPOS[dataset], revision=HF_REVISIONS[dataset], repo_type="dataset", allow_patterns="data/*.parquet")
    )
    return pd.concat(
        [pd.read_parquet(p) for p in sorted((root / "data").glob("*.parquet"))],
        ignore_index=True,
    )


def build_expressions() -> pd.DataFrame:
    """One row per referring sentence across all three datasets."""
    rows = []
    for dataset in HF_REPOS:
        raw = _load_raw(dataset)
        for r in raw.itertuples(index=False):
            ann = json.loads(r.raw_anns)
            info = json.loads(r.raw_image_info)
            for s in r.sentences:
                rows.append(
                    {
                        "dataset": dataset,
                        "split": r.split,
                        "ref_id": int(r.ref_id),
                        "ann_id": int(r.ann_id),
                        "image_id": int(r.image_id),
                        "file_name": info["file_name"],
                        "height": int(info["height"]),
                        "width": int(info["width"]),
                        "category_id": int(r.category_id),
                        "sent_id": int(s["sent_id"]),
                        "sentence": s["sent"],
                        "bbox_xywh": [float(v) for v in ann["bbox"]],
                        "segmentation": json.dumps(ann["segmentation"]),
                    }
                )
    df = pd.DataFrame(rows)
    expected = {d: set(s) | {"train"} for d, s in EVAL_SPLITS.items()}
    for dataset, group in df.groupby("dataset"):
        found = set(group["split"])
        if found != expected[dataset]:
            raise ValueError(f"{dataset}: splits {sorted(found)} != {sorted(expected[dataset])}")
    return df


def load_expressions() -> pd.DataFrame:
    return pd.read_parquet(EXPRESSIONS_PATH)


def decode_mask(segmentation: str, height: int, width: int) -> np.ndarray:
    """COCO polygon/RLE segmentation (JSON string) -> HxW bool mask."""
    seg = json.loads(segmentation)
    if isinstance(seg, list):
        rles = mask_utils.frPyObjects(seg, height, width)
        rle = mask_utils.merge(rles)
    elif isinstance(seg["counts"], list):
        rle = mask_utils.frPyObjects(seg, height, width)
    else:
        rle = seg
    return mask_utils.decode(rle).astype(bool)


def image_path(file_name: str) -> Path:
    return COCO_TRAIN2014 / file_name
