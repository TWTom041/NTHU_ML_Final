"""Image-disjoint splits (SPEC D3-D5) and the leakage check (D4).

Evaluation images: every image in any val/test split of RefCOCO, RefCOCO+, or RefCOCOg
(they share COCO train2014 images, so a RefCOCOg train image can be a RefCOCO test image),
plus the COCO images of Ref-L4 (checked, not used to build the splits).
Remaining train images are split into a GT-labeled dev set and a pool for synthetic
SAM3 Agent labels (which is itself split train/dev/test later, by image).
The custom set D2 (`data/custom/{draft,verified}.json`, image id % 10 == 0) and the templated
geometric set D3 (`data/geosynth/{dev,test}_ids.txt`, image id % 10 != 0) use COCO train2014
images of no RefCOCO/+/g or Ref-L4 split; the check asserts this too.
"""

import json

import numpy as np
import pandas as pd

from spatial_sam3.data import geosynth
from spatial_sam3.data.refcoco import EVAL_SPLITS
from spatial_sam3.paths import DERIVED_DIR

SPLITS_DIR = DERIVED_DIR / "splits"
CUSTOM_FILES = (DERIVED_DIR / "custom/draft.json", DERIVED_DIR / "custom/verified.json")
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


def custom_image_ids() -> set[int]:
    """D2 images: union of the drafted and the user-verified items."""
    ids: set[int] = set()
    for path in CUSTOM_FILES:
        if path.exists():
            ids |= {int(item["image_id"]) for item in json.loads(path.read_text())["items"]}
    return ids


def check_leakage(expressions: pd.DataFrame, refl4_expressions: pd.DataFrame) -> None:
    """Raise if any training/dev image appears in an evaluation split (SPEC D4).

    `refl4_expressions`: the Ref-L4 table (`spatial_sam3.data.refl4`); its COCO-sourced
    images count as evaluation images. Its Objects365 images cannot collide with COCO ids.
    D2 and D3 images must belong to no RefCOCO/+/g split (train included) and no Ref-L4 split,
    to their residue class mod 10, and to no other evaluation set; D3 dev and test are disjoint.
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

    used = set(expressions["image_id"].astype(int)) | eval_ids | read_split("dev") | read_split("synth_pool")
    heldout = {
        "custom (D2)": (custom_image_ids(), 0),
        "geosynth-dev (D3)": (geosynth.image_ids("dev"), 1),
        "geosynth-test (D3)": (geosynth.image_ids("test"), 1),
    }
    for name, (ids, nonzero) in heldout.items():
        leaked = ids & used
        if leaked:
            raise AssertionError(f"{len(leaked)} {name} images are RefCOCO/+/g, Ref-L4, dev or synth_pool images, e.g. {sorted(leaked)[:5]}")
        wrong = {i for i in ids if (i % 10 != 0) != bool(nonzero)}
        if wrong:
            raise AssertionError(f"{len(wrong)} {name} images outside its id % 10 pool, e.g. {sorted(wrong)[:5]}")
    names = list(heldout)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            overlap = heldout[a][0] & heldout[b][0]
            if overlap:
                raise AssertionError(f"{len(overlap)} images are in both {a} and {b}, e.g. {sorted(overlap)[:5]}")
