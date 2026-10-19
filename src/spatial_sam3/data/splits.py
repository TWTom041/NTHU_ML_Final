"""Image-disjoint splits (SPEC D3-D5) and the leakage check (D4).

Evaluation images: every image in any val/test split of RefCOCO, RefCOCO+, or RefCOCOg
(they share COCO train2014 images, so a RefCOCOg train image can be a RefCOCO test image),
plus the COCO images of Ref-L4 (checked, not used to build the splits).
Remaining train images are split into a GT-labeled dev set and a pool for synthetic
SAM3 Agent labels (which is itself split train/dev/test later, by image).
"""

import numpy as np
import pandas as pd

from spatial_sam3.data.refcoco import EVAL_SPLITS
from spatial_sam3.paths import DERIVED_DIR

SPLITS_DIR = DERIVED_DIR / "splits"
DEV_NUM_IMAGES = 2000
SEED = 0


def eval_image_ids(expressions: pd.DataFrame) -> set[int]:
    is_eval = pd.Series(False, index=expressions.index)
    for dataset, splits in EVAL_SPLITS.items():
        is_eval |= (expressions["dataset"] == dataset) & expressions["split"].isin(splits)
    return set(expressions.loc[is_eval, "image_id"].astype(int))


def build_splits(expressions: pd.DataFrame) -> dict[str, list[int]]:
    eval_ids = eval_image_ids(expressions)
    train_ids = sorted(set(expressions["image_id"].astype(int)) - eval_ids)
    rng = np.random.default_rng(SEED)
    dev = sorted(int(i) for i in rng.choice(train_ids, size=DEV_NUM_IMAGES, replace=False))
    dev_set = set(dev)
    pool = [i for i in train_ids if i not in dev_set]
    return {"eval": sorted(eval_ids), "dev": dev, "synth_pool": pool}


def write_splits(splits: dict[str, list[int]]) -> None:
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    for name, ids in splits.items():
        (SPLITS_DIR / f"{name}_images.txt").write_text("".join(f"{i}\n" for i in ids))


def read_split(name: str) -> set[int]:
    return {int(x) for x in (SPLITS_DIR / f"{name}_images.txt").read_text().split()}


def check_leakage(expressions: pd.DataFrame, refl4_expressions: pd.DataFrame) -> None:
    """Raise if any training/dev image appears in an evaluation split (SPEC D4).

    `refl4_expressions`: the Ref-L4 table (`spatial_sam3.data.refl4`); its COCO-sourced
    images count as evaluation images. Its Objects365 images cannot collide with COCO ids.
    """
    refl4_ids = {int(i) for i in refl4_expressions["coco_image_id"].dropna()}
    eval_ids = eval_image_ids(expressions) | read_split("eval") | refl4_ids
    for name in ("dev", "synth_pool"):
        leaked = read_split(name) & eval_ids
        if leaked:
            raise AssertionError(f"{len(leaked)} {name} images are evaluation images, e.g. {sorted(leaked)[:5]}")
    overlap = read_split("dev") & read_split("synth_pool")
    if overlap:
        raise AssertionError(f"{len(overlap)} images are in both dev and synth_pool")
