"""B1(c) activation patching: which route carries the left/right (top/bottom) effect?

The prompt reaches the output through three routes:
  E  text -> fusion encoder -> fused image memory      (L2)
  D  text -> decoder text cross-attention + presence    (L3, decoder)
  S  text -> DotProductScoring's pooled prompt          (L3, scoring)
For a pair of opposite prompts (first = left/top, second = right/bottom) every route takes
its text from either prompt: a 2x2x2 factorial in one batch of 8. Per condition the margin
m = z[first instance] - z[second instance] (class logits of the matched queries,
presence-independent) is measured.

  sufficiency(route)  patch `first` into that route of the `second` run:
                      (m(route=first, others=second) - m_second) / (m_first - m_second)
  necessity(route)    patch `second` into that route of the `first` run:
                      (m_first - m(route=second, others=first)) / (m_first - m_second)

Cases and templates come from B1(a) (dev images, COCO instances); only cases where the
prompts change the margin (|m_first - m_second| > 0.5) are scored.

    GPUS=1 scripts/art2 uv run python -m spatial_sam3.experiments.b1c_patching
"""

import itertools
import json

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO

from spatial_sam3.data import refcoco, splits
from spatial_sam3.experiments.b1a_prompt_sensitivity import find_cases
from spatial_sam3.masks import box_iou_xyxy
from spatial_sam3.paths import DATA_ROOT, RESULTS_DIR
from spatial_sam3.sam3_runner import Sam3Runner

TEMPLATES = {
    "horizontal": ("the {x} on the left", "the {x} on the right"),
    "vertical": ("the {x} at the top", "the {x} at the bottom"),
}
ROUTES = ("E", "D", "S")
CONDITIONS = list(itertools.product((0, 1), repeat=3))  # (E, D, S) source prompt, 0 = first
MIN_EFFECT = 0.5
MATCH_IOU = 0.5
OUT_JSON = RESULTS_DIR / "b1c_patching.json"
OUT_MD = RESULTS_DIR / "b1c_patching.md"


@torch.inference_mode()
def factorial(runner: Sam3Runner, image_features: dict, prompts: list[str]) -> dict:
    """Run all 8 route combinations. Returns per-condition class logits, presence logits, boxes."""
    from sam3.model.data_misc import FindStage

    model = runner.model
    dev = runner.device
    find_input = FindStage(
        img_ids=torch.zeros(2, device=dev, dtype=torch.long),
        text_ids=torch.arange(2, device=dev, dtype=torch.long),
        input_boxes=None,
        input_boxes_mask=None,
        input_boxes_label=None,
        input_points=None,
        input_points_mask=None,
    )
    with runner._autocast():
        bo = dict(image_features)
        bo.update(model.backbone.forward_text(prompts, device=dev))
        prompt, prompt_mask, bo = model._encode_prompt(bo, find_input, model._get_dummy_prompt(num_prompts=2))
        bo, enc, _ = model._run_encoder(bo, find_input, prompt, prompt_mask)

        e_idx = torch.tensor([c[0] for c in CONDITIONS], device=dev)
        d_idx = torch.tensor([c[1] for c in CONDITIONS], device=dev)
        s_idx = torch.tensor([c[2] for c in CONDITIONS], device=dev)
        memory = enc["encoder_hidden_states"]  # (HW, 2, d), seq-first
        assert memory.shape[1] == 2 and enc["pos_embed"].shape[1] == 2
        padding = enc["padding_mask"]
        n = len(CONDITIONS)
        tgt = model.transformer.decoder.query_embed.weight.unsqueeze(1).repeat(1, n, 1)
        hs, ref_boxes, presence, _ = model.transformer.decoder(
            tgt=tgt,
            memory=memory[:, e_idx],
            memory_key_padding_mask=None if padding is None else padding[e_idx],
            pos=enc["pos_embed"][:, e_idx],
            reference_boxes=None,
            level_start_index=enc["level_start_index"],
            spatial_shapes=enc["spatial_shapes"],
            valid_ratios=enc["valid_ratios"][e_idx],
            tgt_mask=None,
            memory_text=prompt[:, d_idx],
            text_attention_mask=prompt_mask[d_idx],
            apply_dac=False,
        )
        out: dict = {}
        model._update_scores_and_boxes(
            out,
            hs.transpose(1, 2),
            ref_boxes.transpose(1, 2),
            prompt[:, s_idx],
            prompt_mask[s_idx],
            dec_presence_out=presence.transpose(1, 2),
        )
    return {
        "logits": out["pred_logits"].squeeze(-1).float(),  # (8, Q)
        "presence": out["presence_logit_dec"].reshape(n).float(),
        "boxes_cxcywh": out["pred_boxes"].float(),
    }


def margins(result: dict, boxes: torch.Tensor, first: int, second: int) -> np.ndarray | None:
    cx, cy, w, h = result["boxes_cxcywh"].unbind(-1)
    pred = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)
    out = []
    for c in range(len(CONDITIONS)):
        iou, q = box_iou_xyxy(boxes[[first, second]], pred[c]).max(1)
        if (iou < MATCH_IOU).any():
            return None
        z = result["logits"][c, q]
        out.append(float(z[0] - z[1]))
    return np.array(out)


def main() -> None:
    coco = COCO(str(DATA_ROOT / "coco/annotations/instances_train2014.json"))
    cases = find_cases(coco, sorted(splits.read_split("dev")))
    runner = Sam3Runner(amp_dtype=torch.float16)
    cond_index = {c: i for i, c in enumerate(CONDITIONS)}
    records = []
    for case in cases:
        first_tmpl, second_tmpl = TEMPLATES[case.axis]
        prompts = [first_tmpl.format(x=case.category), second_tmpl.format(x=case.category)]
        image = Image.open(refcoco.image_path(case.file_name)).convert("RGB")
        result = factorial(runner, runner.encode_image(image), prompts)
        boxes = torch.as_tensor(case.boxes_xyxy, dtype=torch.float32, device=runner.device)
        m = margins(result, boxes, case.first, case.second)
        if m is None:
            continue
        m_first, m_second = m[cond_index[(0, 0, 0)]], m[cond_index[(1, 1, 1)]]
        effect = m_first - m_second
        rec = {
            "image_id": case.image_id,
            "category": case.category,
            "axis": case.axis,
            "margins": m.tolist(),
            "effect": float(effect),
            "presence": result["presence"].sigmoid().tolist(),
        }
        if abs(effect) > MIN_EFFECT:
            for r, route in enumerate(ROUTES):
                patch_in = tuple(0 if k == r else 1 for k in range(3))
                patch_out = tuple(1 if k == r else 0 for k in range(3))
                rec[f"sufficiency_{route}"] = float((m[cond_index[patch_in]] - m_second) / effect)
                rec[f"necessity_{route}"] = float((m_first - m[cond_index[patch_out]]) / effect)
        records.append(rec)

    summary = {}
    for axis in TEMPLATES:
        rs = [r for r in records if r["axis"] == axis]
        scored = [r for r in rs if "sufficiency_E" in r]
        summary[axis] = {
            "cases": len(rs),
            "cases_with_effect": len(scored),
            "effect_positive_rate": float(np.mean([r["effect"] > 0 for r in rs])),
            **{
                f"{kind}_{route}_median": float(np.median([r[f"{kind}_{route}"] for r in scored]))
                for kind in ("sufficiency", "necessity")
                for route in ROUTES
            },
        }
    OUT_JSON.write_text(json.dumps({"summary": summary, "records": records}, indent=2))
    lines = ["| | " + " | ".join(TEMPLATES) + " |", "|---|" + "---:|" * len(TEMPLATES)]
    lines.append("| cases (extremes matched in all 8 conditions) | " + " | ".join(str(summary[a]["cases"]) for a in TEMPLATES) + " |")
    lines.append("| cases with effect (abs margin change > 0.5) | " + " | ".join(str(summary[a]["cases_with_effect"]) for a in TEMPLATES) + " |")
    lines.append("| effect in the right direction | " + " | ".join(f"{summary[a]['effect_positive_rate']:.3f}" for a in TEMPLATES) + " |")
    for kind in ("sufficiency", "necessity"):
        for route in ROUTES:
            key = f"{kind}_{route}_median"
            lines.append(f"| {kind} {route}, median | " + " | ".join(f"{summary[a][key]:.3f}" for a in TEMPLATES) + " |")
    OUT_MD.write_text(
        "# B1(c) activation patching — plain SAM3, dev split\n\n"
        "Routes: E = text→fusion encoder, D = text→decoder cross-attention/presence, S = text→scoring head.\n\n"
        + "\n".join(lines)
        + "\n"
    )
    print(OUT_MD.read_text())


if __name__ == "__main__":
    main()
