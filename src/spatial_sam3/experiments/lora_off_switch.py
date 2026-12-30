"""Is plain SAM 3 recovered exactly when the SAM3-Sp LoRA contribution is set to zero?

20 dev images with their first <= 8 referring expressions plus each referent's category
name, fp16 as in the evaluations, image encoding included. Compared with plain SAM 3 by the
largest absolute difference of any output: a second run of plain SAM 3 (is the pipeline
deterministic at all?), the LoRA model with every lora_b zeroed, and the LoRA model as
trained (the difference the switch removes).

    scripts/gpu_slot uv run python -m spatial_sam3.experiments.lora_off_switch control
"""

import json
import sys

import torch
from PIL import Image
from pycocotools.coco import COCO

from spatial_sam3.data import refcoco
from spatial_sam3.experiments import baseline_dev
from spatial_sam3.experiments.sam3sp_mask_probe import load_model
from spatial_sam3.lora import LoRALinear
from spatial_sam3.paths import DATA_ROOT, RESULTS_DIR

NUM_IMAGES = 20
OUTPUTS = ("logits", "presence_logits", "boxes_cxcywh", "mask_logits")
OUT = RESULTS_DIR / "lora_off_switch.json"


def outputs(runner, groups: list[tuple[str, list[str]]]) -> list[dict[str, torch.Tensor]]:
    out = []
    for file_name, prompts in groups:
        g = runner.ground(runner.encode_image(Image.open(refcoco.image_path(file_name)).convert("RGB")), prompts)
        out.append({k: getattr(g, k).cpu() for k in OUTPUTS})
    return out


def compare(a: list[dict], b: list[dict]) -> dict:
    return {
        "bit_identical": all(torch.equal(x[k], y[k]) for x, y in zip(a, b) for k in OUTPUTS),
        "max_abs_difference": {k: max(float((x[k] - y[k]).abs().max()) for x, y in zip(a, b)) for k in OUTPUTS},
    }


def main() -> None:
    names = sys.argv[1:] or ["control"]
    categories = COCO(str(DATA_ROOT / "coco/annotations/instances_train2014.json")).cats
    groups = []
    for _, rows in list(baseline_dev.dev_expressions().groupby("image_id"))[:NUM_IMAGES]:
        rows = rows.head(8)
        groups.append((rows.iloc[0].file_name, [*rows["sentence"], *(categories[c]["name"] for c in rows["category_id"].unique())]))
    plain_runner = load_model("plain")
    plain = outputs(plain_runner, groups)
    result = {
        "images": len(groups),
        "prompts": sum(len(p) for _, p in groups),
        "precision": "fp16 autocast",
        "plain_rerun": compare(plain, outputs(plain_runner, groups)),
    }
    del plain_runner
    for name in names:
        runner = load_model(f"sam3sp:{name}")
        trained = compare(plain, outputs(runner, groups))
        layers = [m for m in runner.model.modules() if isinstance(m, LoRALinear)]
        lora = {id(p) for m in layers for p in (m.lora_a, m.lora_b)}
        assert layers and all(id(p) in lora for p in runner.model.parameters() if p.requires_grad), f"{name} has trained parameters other than LoRA"
        with torch.no_grad():
            for m in layers:
                m.lora_b.zero_()
        result[name] = {"lora_layers": len(layers), "lora_zeroed": compare(plain, outputs(runner, groups)), "lora_on": trained}
        del runner
        torch.cuda.empty_cache()
    OUT.write_text(json.dumps(result, indent=2))
    print(OUT.read_text())


if __name__ == "__main__":
    main()
