"""B1(c) activation patching: which route carries the left/right (top/bottom) effect?

The prompt reaches the output through three routes:
  E  text -> fusion encoder -> fused image memory      (L2)
  D  text -> decoder text cross-attention + presence    (L3, decoder)
  S  text -> DotProductScoring's pooled prompt          (L3, scoring)
For a pair of opposite prompts (first = left/top, second = right/bottom) every route takes
its text from either prompt: a 2x2x2 factorial in one batch of 8.

Margin measure. Per condition m = z[first instance] - z[second instance] (class logits,
presence-independent). An instance's z is the highest logit of any query on it (box IoU
>= 0.5, each query counted for the instance it overlaps most), matched per condition.

  sufficiency(route)  patch `first` into that route of the `second` run:
                      (m(route=first, others=second) - m_second) / (m_first - m_second)
  necessity(route)    patch `second` into that route of the `first` run:
                      (m_first - m(route=second, others=first)) / (m_first - m_second)

Only cases where the prompts change the margin (|m_first - m_second| > 0.5) are scored.
The same with z from the single best-box query is kept for comparison: it understates
SAM3, which usually gives only one of the several queries on an object a high score.

Choice measure, without matching the pair. The model's choice is the instance under its
overall top-scoring query. Among cases whose two unpatched runs choose different instances:
how often does patching one route move the choice to the instance of the run it came from?

Cases and templates come from B1(a) (dev images, COCO instances). Query logits and boxes are
cached in $ML_ROOT/features, so a rerun with unchanged cases needs no GPU.

    scripts/gpu_slot uv run python -m spatial_sam3.experiments.b1c_patching
"""

import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO

from spatial_sam3.data import refcoco, splits
from spatial_sam3.experiments.b1a_prompt_sensitivity import find_cases
from spatial_sam3.masks import box_iou_xyxy
from spatial_sam3.paths import DATA_ROOT, ML_ROOT, RESULTS_DIR
from spatial_sam3.sam3_runner import Sam3Runner

TEMPLATES = {
    "horizontal": ("the {x} on the left", "the {x} on the right"),
    "vertical": ("the {x} at the top", "the {x} at the bottom"),
}
ROUTES = ("E", "D", "S")
CONDITIONS = list(itertools.product((0, 1), repeat=3))  # (E, D, S) source prompt, 0 = first
FIRST, SECOND = CONDITIONS.index((0, 0, 0)), CONDITIONS.index((1, 1, 1))
# `first` patched into one route of the second run, and `second` into one route of the first.
PATCH_IN = {r: CONDITIONS.index(tuple(int(k != i) for k in range(3))) for i, r in enumerate(ROUTES)}
PATCH_OUT = {r: CONDITIONS.index(tuple(int(k == i) for k in range(3))) for i, r in enumerate(ROUTES)}
KINDS = ("sufficiency", "necessity")
MIN_EFFECT = 0.5
MATCH_IOU = 0.5
BOOTSTRAP = 1000
SEED = 0
CACHE_DIR = ML_ROOT / "features"
OUT = RESULTS_DIR / "b1c_patching"


@dataclass
class PairCase:
    group: str  # column of the result table
    image_id: int
    file_name: str
    category: str
    prompts: tuple[str, str]
    boxes_xyxy: np.ndarray  # (N, 4) normalized instances of the category
    first: int  # instance named by prompts[0]
    second: int  # instance named by prompts[1]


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


def query_outputs(cases: list[PairCase], cache: Path | None) -> list[dict[str, torch.Tensor]]:
    """Per case, the logits (8, Q), presence logits (8,) and xyxy boxes (8, Q, 4) of `factorial`."""
    key = [(c.file_name, *c.prompts) for c in cases]
    if cache is not None and cache.exists():
        saved = torch.load(cache)
        if saved["key"] == key:
            return saved["outputs"]
    runner = Sam3Runner(amp_dtype=torch.float16)
    outputs = []
    for i, case in enumerate(cases):
        image = Image.open(refcoco.image_path(case.file_name)).convert("RGB")
        result = factorial(runner, runner.encode_image(image), list(case.prompts))
        cx, cy, w, h = result.pop("boxes_cxcywh").unbind(-1)
        result["boxes_xyxy"] = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)
        outputs.append({k: v.cpu() for k, v in result.items()})
        if i % 100 == 0:
            print(f"{i}/{len(cases)}", flush=True)
    if cache is not None:
        torch.save({"key": key, "outputs": outputs}, cache)
    return outputs


def route_scores(z: torch.Tensor) -> dict:
    """z (8, 2): logits of the first and second instance per condition, -inf where unmatched.
    Margins, effect of the prompt pair, and sufficiency / necessity if there is an effect."""
    if torch.isinf(z).any():
        return {}
    m = (z[:, 0] - z[:, 1]).double().numpy()
    effect = m[FIRST] - m[SECOND]
    out = {"margins": m.tolist(), "effect": float(effect)}
    if abs(effect) > MIN_EFFECT:
        for r in ROUTES:
            out[f"sufficiency_{r}"] = float((m[PATCH_IN[r]] - m[SECOND]) / effect)
            out[f"necessity_{r}"] = float((m[FIRST] - m[PATCH_OUT[r]]) / effect)
    return out


def measure(case: PairCase, output: dict[str, torch.Tensor]) -> dict:
    boxes = torch.as_tensor(case.boxes_xyxy, dtype=torch.float32)
    logits = output["logits"]
    iou = torch.stack([box_iou_xyxy(boxes, b) for b in output["boxes_xyxy"]])  # (8, N, Q)
    overlap, owner = iou.max(1)
    owner = owner.masked_fill(overlap < MATCH_IOU, -1)  # (8, Q) instance under each query
    pair = torch.tensor([case.first, case.second])
    highest = logits[:, None].masked_fill(owner[:, None] != pair[None, :, None], float("-inf")).amax(2)
    best_iou, best_q = iou[:, pair].max(2)
    best_box = logits.gather(1, best_q).masked_fill(best_iou < MATCH_IOU, float("-inf"))
    return {
        "group": case.group, "image_id": case.image_id, "category": case.category, "prompts": case.prompts,
        "num_instances": len(boxes), "first": case.first, "second": case.second,
        "choice": owner.gather(1, logits.argmax(1, keepdim=True))[:, 0].tolist(),  # -1: on no instance
        "presence": output["presence"].sigmoid().tolist(),
        **route_scores(highest),
        "best_box": route_scores(best_box),
    }


def resamples(records: list[dict]) -> list[np.ndarray]:
    """Record indices of bootstrap samples over images."""
    rng = np.random.default_rng(SEED)
    images = np.array([r["image_id"] for r in records])
    members = [np.flatnonzero(images == i) for i in np.unique(images)]
    return [np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))]) for _ in range(BOOTSTRAP)]


def margin_summary(records: list[dict]) -> dict:
    """`records` hold the output of `route_scores` and the image id."""
    matched = [r for r in records if "effect" in r]
    scored = [r for r in matched if "sufficiency_E" in r]
    out = {
        "cases": len(matched),
        "cases_with_effect": len(scored),
        "effect_positive_rate": float(np.mean([r["effect"] > 0 for r in matched])),
        "effect_positive_rate_among_effects": float(np.mean([r["effect"] > 0 for r in scored])),
    }
    samples = resamples(scored)
    for kind, route in itertools.product(KINDS, ROUTES):
        v = np.array([r[f"{kind}_{route}"] for r in scored])
        out[f"{kind}_{route}_median"] = float(np.median(v))
        out[f"{kind}_{route}_median_ci95"] = np.percentile([np.median(v[i]) for i in samples], [2.5, 97.5]).tolist()
        out[f"{kind}_{route}_iqr"] = np.percentile(v, [25, 75]).tolist()
    return out


def choice_summary(records: list[dict]) -> dict:
    choices = np.array([r["choice"] for r in records])
    a, b = choices[:, FIRST], choices[:, SECOND]
    on_instances = (a >= 0) & (b >= 0)
    differs = on_instances & (a != b)
    pair = np.array([(r["first"], r["second"]) for r in records])
    out = {
        "cases": len(records),
        "top query on no instance of X, either prompt": int((~on_instances).sum()),
        "same instance under both prompts": int((on_instances & (a == b)).sum()),
        "different instances": int(differs.sum()),
        "different instances, both as named": int((differs & (a == pair[:, 0]) & (b == pair[:, 1])).sum()),
    }
    used = [r for r, d in zip(records, differs) if d]
    samples = resamples(used)
    choices, a, b = choices[differs], a[differs], b[differs]
    for r in ROUTES:
        into_second, into_first = choices[:, PATCH_IN[r]], choices[:, PATCH_OUT[r]]
        moved = {
            "flip": np.stack([into_second == a, into_first == b], 1),  # to the source run's instance
            "changed": np.stack([into_second != b, into_first != a], 1),  # to anything else than before
        }
        for name, v in moved.items():
            out[f"{name}_{r}"] = float(v.mean())
            out[f"{name}_{r}_ci95"] = np.percentile([v[i].mean() for i in samples], [2.5, 97.5]).tolist()
        out[f"flip_{r}_into_second"], out[f"flip_{r}_into_first"] = moved["flip"].mean(0).tolist()
    return out


def summarize(records: list[dict]) -> dict:
    return {
        **margin_summary(records),
        "best_box": margin_summary([{"image_id": r["image_id"], **r["best_box"]} for r in records]),
        "choice": choice_summary(records),
    }


def table(columns: dict[str, dict], rows: list[tuple[str, callable]]) -> list[str]:
    lines = ["| | " + " | ".join(columns) + " |", "|---|" + "---:|" * len(columns)]
    return lines + [f"| {name} | " + " | ".join(cell(s) for s in columns.values()) + " |" for name, cell in rows]


def to_markdown(summary: dict[str, dict]) -> str:
    def both(name: str, cell) -> list:
        return [(name, cell), (f"{name} — best-box query only", lambda s: cell(s["best_box"]))]

    def estimate(key: str, ci: str):
        return lambda s: f"{s[key]:.3f} [{s[ci][0]:.3f}, {s[ci][1]:.3f}]"

    rows = [
        *both("cases (both instances matched in all 8 conditions)", lambda s: str(s["cases"])),
        *both("cases with effect (abs margin change > 0.5)", lambda s: str(s["cases_with_effect"])),
        *both("effect in the right direction", lambda s: f"{s['effect_positive_rate']:.3f}"),
        *both("same, cases with effect only", lambda s: f"{s['effect_positive_rate_among_effects']:.3f}"),
    ]
    spread = []
    for kind, route in itertools.product(KINDS, ROUTES):
        key = f"{kind}_{route}"
        rows += both(f"{kind} {route}, median", estimate(f"{key}_median", f"{key}_median_ci95"))
        spread += both(f"{kind} {route}", lambda s, key=key: "{:.3f} to {:.3f}".format(*s[f"{key}_iqr"]))
    choices = {g: s["choice"] for g, s in summary.items()}
    counts = [k for k in next(iter(choices.values())) if not k.startswith(("flip", "changed"))]
    flips = [(k, lambda s, k=k: str(s[k])) for k in counts]
    flips += [(f"patching {r} flips the choice to the other run's instance", estimate(f"flip_{r}", f"flip_{r}_ci95")) for r in ROUTES]
    flips += [(f"patching {r} changes the choice at all", estimate(f"changed_{r}", f"changed_{r}_ci95")) for r in ROUTES]
    return "\n".join([
        "Routes: E = text→fusion encoder, D = text→decoder cross-attention/presence, S = text→scoring head. Brackets: 95% bootstrap over images.",
        "",
        "## Margin between the two named instances",
        "",
        "An instance's score is the highest logit of any query on it; the second row of each pair uses only its best-box query (the earlier rule).",
        "",
        *table(summary, rows),
        "",
        "Interquartile range over cases:",
        "",
        *table(summary, spread),
        "",
        "## Choice: the instance under the model's overall top query",
        "",
        "No rule for matching the pair. Flip rates are over the cases where the two unpatched runs choose different instances, patching in both directions.",
        "",
        *table(choices, flips),
    ]) + "\n"


def run(cases: list[PairCase], cache: Path | None) -> tuple[list[dict], dict[str, dict]]:
    records = [measure(c, o) for c, o in zip(cases, query_outputs(cases, cache))]
    return records, {g: summarize([r for r in records if r["group"] == g]) for g in dict.fromkeys(c.group for c in cases)}


def main() -> None:
    coco = COCO(str(DATA_ROOT / "coco/annotations/instances_train2014.json"))
    cases = [
        PairCase(c.axis, c.image_id, c.file_name, c.category, tuple(t.format(x=c.category) for t in TEMPLATES[c.axis]), c.boxes_xyxy, c.first, c.second)
        for c in find_cases(coco, sorted(splits.read_split("dev")))
    ]
    records, summary = run(cases, CACHE_DIR / "b1c_patching.pt")
    OUT.with_suffix(".json").write_text(json.dumps({"summary": summary, "records": records}, indent=2))
    OUT.with_suffix(".md").write_text("# B1(c) activation patching — plain SAM3, dev split\n\n" + to_markdown(summary))
    print(OUT.with_suffix(".md").read_text())


if __name__ == "__main__":
    main()
