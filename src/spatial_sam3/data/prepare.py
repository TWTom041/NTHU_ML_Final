"""Build expressions (RefCOCO/+/g, Ref-L4), spatial subsets, and splits; then run the leakage check.

    scripts/art2 uv run python -m spatial_sam3.data.prepare
"""

import pandas as pd

from spatial_sam3.data import refcoco, refl4, splits
from spatial_sam3.lexicon import RELATION_TYPES, default_lexicon
from spatial_sam3.paths import DERIVED_DIR

SUMMARY_PATH = DERIVED_DIR / "subsets_summary.md"


def summarize(expressions: pd.DataFrame) -> str:
    dev_ids = splits.read_split("dev")
    df = expressions.copy()
    df.loc[(df["split"] == "train") & df["image_id"].isin(dev_ids), "split"] = "dev"
    df = df[df["split"] != "train"]
    lines = [
        "| dataset | split | expressions | spatial | " + " | ".join(RELATION_TYPES) + " |",
        "|---|---|---:|---:|" + "---:|" * len(RELATION_TYPES),
    ]
    for (dataset, split), g in df.groupby(["dataset", "split"], sort=True):
        counts = g["relation"].value_counts()
        lines.append(
            f"| {dataset} | {split} | {len(g)} | {int(g['relation'].notna().sum())} | "
            + " | ".join(str(int(counts.get(r, 0))) for r in RELATION_TYPES)
            + " |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    expressions = refcoco.build_expressions()
    lexicon = default_lexicon()
    expressions["relation"] = expressions["sentence"].map(lexicon.classify)
    refcoco.EXPRESSIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    expressions.to_parquet(refcoco.EXPRESSIONS_PATH)

    split_ids = splits.build_splits(expressions)
    splits.write_splits(split_ids)
    splits.check_leakage(expressions, refl4.prepare())

    summary = summarize(expressions)
    SUMMARY_PATH.write_text(
        "# Spatial subsets (lexicon v1)\n\n"
        f"Images: eval {len(split_ids['eval'])}, dev {len(split_ids['dev'])}, "
        f"synthetic pool {len(split_ids['synth_pool'])}. Leakage check passed.\n\n" + summary
    )
    print(SUMMARY_PATH.read_text())


if __name__ == "__main__":
    main()
