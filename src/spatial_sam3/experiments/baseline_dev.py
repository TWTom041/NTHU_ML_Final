"""Plain SAM3 on dev expressions, with failure buckets (SPEC §5.2, Track B). The set and the
buckets are described in `evaluation.dev`.

    GPUS=1 scripts/art2 uv run python -m spatial_sam3.experiments.baseline_dev
"""

import json

import pandas as pd
import torch
from pycocotools.coco import COCO

from spatial_sam3.evaluation.dev import dev_expressions, evaluate_image, summarize, to_markdown
from spatial_sam3.paths import DATA_ROOT, RESULTS_DIR
from spatial_sam3.sam3_runner import Sam3Runner

OUT_JSON = RESULTS_DIR / "baseline_dev.json"
OUT_MD = RESULTS_DIR / "baseline_dev.md"


def main() -> None:
    expressions = dev_expressions()
    coco = COCO(str(DATA_ROOT / "coco/annotations/instances_train2014.json"))
    runner = Sam3Runner(amp_dtype=torch.float16)
    records = []
    groups = list(expressions.groupby("image_id"))
    for i, (_, rows) in enumerate(groups):
        records.extend(evaluate_image(runner, coco, rows))
        if i % 200 == 0:
            print(f"{i}/{len(groups)} images", flush=True)
    df = pd.DataFrame(records)
    summary = summarize(df)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(records))
    OUT_MD.write_text(
        "# Plain SAM3 on dev expressions (fp16, prediction = top-1 query)\n\n" + to_markdown(summary)
    )
    print(OUT_MD.read_text())


if __name__ == "__main__":
    main()
