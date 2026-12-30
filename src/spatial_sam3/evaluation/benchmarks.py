"""Official benchmarks: the spatial subsets (SPEC §1, lexicon `relation` column) of the
RefCOCO/+/g val/test splits and of Ref-L4 val/test, the D3 templated geometric set
(`geosynth-dev` / `geosynth-test`, every expression spatial), and the D2 custom set (`custom`:
user-verified items only, data/custom/verified.json; unavailable until the review is exported).

RefCOCO/+/g, D2 and D3 ground truth is a COCO instance mask (mask IoU). Ref-L4 ground truth is a box:
box IoU on every row (primary, Ref-L4's protocol) and mask IoU on COCO-sourced rows only
(see data/refl4_summary.md).
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from spatial_sam3.data import custom, geosynth, refcoco, refl4


@dataclass(frozen=True)
class Benchmark:
    name: str
    dataset: str
    split: str
    full: bool = False  # every expression of the split, not only the spatial subset

    @property
    def is_refl4(self) -> bool:
        return self.dataset == "refl4"

    @property
    def id_column(self) -> str:
        """Unique expression id within the benchmark (Ref-L4 caption id, D2 item id, or RefCOCO sent_id)."""
        if self.dataset == "custom":
            return "item_id"
        return "ann_id" if self.is_refl4 else "sent_id"

    def unavailable_reason(self) -> str | None:
        """Why the benchmark cannot run, or None. Only D2 can be unavailable: before the user's
        complete review is exported (draft labels are never evaluated)."""
        return custom.verification_error() if self.dataset == "custom" else None

    @property
    def primary(self) -> str:
        """Headline metric column (SPEC A2 uses box gIoU on Ref-L4)."""
        return "box gIoU" if self.is_refl4 else "gIoU"

    def expressions(self) -> pd.DataFrame:
        if self.is_refl4:
            df = refl4.load_expressions()
        elif self.dataset == "geosynth":
            df = geosynth.load_expressions()
        elif self.dataset == "custom":
            df = custom.load_expressions()
        else:
            df = refcoco.load_expressions()
        df = df[(df["dataset"] == self.dataset) & (df["split"] == self.split)]
        if not self.full:
            df = df[df["relation"].notna()]
        if df.empty or df[self.id_column].duplicated().any():
            raise ValueError(f"{self.name}: {len(df)} expressions or duplicate {self.id_column}")
        return df.reset_index(drop=True)

    def image_path(self, file_name: str) -> Path:
        return refl4.image_path(file_name) if self.is_refl4 else refcoco.image_path(file_name)


BENCHMARKS: dict[str, Benchmark] = {
    f"{dataset}-{split}": Benchmark(f"{dataset}-{split}", dataset, split)
    for dataset, splits in refcoco.EVAL_SPLITS.items()
    for split in splits
} | {f"refl4-{split}": Benchmark(f"refl4-{split}", "refl4", split) for split in refl4.SPLITS} | {
    f"geosynth-{split}": Benchmark(f"geosynth-{split}", "geosynth", split) for split in geosynth.SPLITS
} | {"custom": Benchmark("custom", "custom", "test")}
REFCOCO_BENCHMARKS = [b for b in BENCHMARKS.values() if b.dataset in refcoco.EVAL_SPLITS]
# Whole official splits (spatial and non-spatial), comparable with published numbers. Kept out of
# BENCHMARKS, whose consumers (summary, g_table) are defined on the spatial subsets.
FULL_BENCHMARKS = {f"{b.name}-full": Benchmark(f"{b.name}-full", b.dataset, b.split, full=True) for b in REFCOCO_BENCHMARKS}


def resolve(spec: str) -> list[Benchmark]:
    """'all' (every available spatial benchmark), 'full' (the whole RefCOCO/+/g splits) or a
    comma-separated list of benchmark names."""
    if spec == "full":
        return list(FULL_BENCHMARKS.values())
    if spec == "all":
        out = []
        for b in BENCHMARKS.values():
            reason = b.unavailable_reason()
            if reason:
                print(f"skipping {b.name}: {reason}", file=sys.stderr)
            else:
                out.append(b)
        return out
    names = spec.split(",")
    known = BENCHMARKS | FULL_BENCHMARKS
    unknown = [n for n in names if n not in known]
    if unknown:
        raise SystemExit(f"unknown benchmark(s) {unknown}; choose from: all, full, {', '.join(known)}")
    for n in names:
        reason = known[n].unavailable_reason()
        if reason:
            raise SystemExit(f"benchmark {n} not available: {reason}")
    return [known[n] for n in names]
