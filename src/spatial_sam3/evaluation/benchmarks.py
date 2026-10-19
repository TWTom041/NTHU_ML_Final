"""Official benchmarks: the spatial subsets (SPEC §1, lexicon `relation` column) of the
RefCOCO/+/g val/test splits and of Ref-L4 val/test.

RefCOCO/+/g ground truth is a COCO instance mask (mask IoU). Ref-L4 ground truth is a box:
box IoU on every row (primary, Ref-L4's protocol) and mask IoU on COCO-sourced rows only
(see data/refl4_summary.md).
"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from spatial_sam3.data import refcoco, refl4


@dataclass(frozen=True)
class Benchmark:
    name: str
    dataset: str
    split: str

    @property
    def is_refl4(self) -> bool:
        return self.dataset == "refl4"

    @property
    def id_column(self) -> str:
        """Unique expression id within the benchmark (Ref-L4 caption id or RefCOCO sent_id)."""
        return "ann_id" if self.is_refl4 else "sent_id"

    @property
    def primary(self) -> str:
        """Headline metric column (SPEC A2 uses box gIoU on Ref-L4)."""
        return "box gIoU" if self.is_refl4 else "gIoU"

    def expressions(self) -> pd.DataFrame:
        df = refl4.load_expressions() if self.is_refl4 else refcoco.load_expressions()
        df = df[(df["dataset"] == self.dataset) & (df["split"] == self.split) & df["relation"].notna()]
        if df.empty or df[self.id_column].duplicated().any():
            raise ValueError(f"{self.name}: {len(df)} expressions or duplicate {self.id_column}")
        return df.reset_index(drop=True)

    def image_path(self, file_name: str) -> Path:
        return refl4.image_path(file_name) if self.is_refl4 else refcoco.image_path(file_name)


BENCHMARKS: dict[str, Benchmark] = {
    f"{dataset}-{split}": Benchmark(f"{dataset}-{split}", dataset, split)
    for dataset, splits in refcoco.EVAL_SPLITS.items()
    for split in splits
} | {f"refl4-{split}": Benchmark(f"refl4-{split}", "refl4", split) for split in refl4.SPLITS}
REFCOCO_BENCHMARKS = [b for b in BENCHMARKS.values() if not b.is_refl4]


def resolve(spec: str) -> list[Benchmark]:
    """'all' or a comma-separated list of benchmark names."""
    names = list(BENCHMARKS) if spec == "all" else spec.split(",")
    unknown = [n for n in names if n not in BENCHMARKS]
    if unknown:
        raise SystemExit(f"unknown benchmark(s) {unknown}; choose from: all, {', '.join(BENCHMARKS)}")
    return [BENCHMARKS[n] for n in names]
