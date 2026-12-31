"""Do the SAM 3 findings hold on a second open-vocabulary DETR-style detector?

Model: Grounding DINO tiny (`IDEA-Research/grounding-dino-tiny`, Swin-T), pre-trained on
Objects365, GoldG and Cap4M, i.e. without RefCOCO/+/g, to return all objects matching the text.
Query score: the model's standard one for a referring expression, the maximum over text tokens
of the query-token logits (Hugging Face post-processing and mmdetection's RefCOCO evaluation).

    baseline   untrained model on all dev expressions, plus features for the probes
    probe      linear probes on the frozen final decoder queries (protocol of linear_probes)
    train      LoRA (text encoder rank 1 + feature enhancer rank 3) under one of four targets:
                 concept          category names, all instances, focal
                 exhaustive       expressions, all instances of the category, focal
                 one_sigmoid      expressions, the referent, focal
                 control          expressions, the referent, softmax over queries
               (condition names of train_sam3sp; same sampling, losses and schedule, boxes only)
    report     results/second_model.{json,md} (second_model_report.py)

Runs in an environment with requirements/second_detector.txt (docs/REPRODUCE.md, step 4c); the
model files are read from $ML_ROOT/m.

    python -m spatial_sam3.experiments.second_model train --cond control --lr 3e-4 --seed 0
"""

import argparse
import json
import time
from dataclasses import dataclass
from functools import partial

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from pycocotools.coco import COCO
from torch.utils.checkpoint import checkpoint
from torchvision.ops import generalized_box_iou_loss

from spatial_sam3.data import refcoco, splits
from spatial_sam3.evaluation.dev import PARTIAL_IOU, dev_expressions
from spatial_sam3.experiments import linear_probes
from spatial_sam3.lora import apply_lora
from spatial_sam3.masks import box_iou_xyxy
from spatial_sam3.paths import DATA_ROOT, ML_ROOT, RESULTS_DIR
from spatial_sam3.training import (
    EXPRESSIONS_PER_STEP,
    LOC_WEIGHTS,
    MATCH_IOU,
    category_instances,
    exhaustive_loss,
    referent_boxes,
    referring_loss,
    sample_step,
    train_expressions,
)

MODEL_DIR = ML_ROOT / "m"
RUNS_DIR = ML_ROOT / "runs"
FEATURES_PATH = RUNS_DIR / "probe_features.npz"
META_PATH = RUNS_DIR / "probe_meta.parquet"
CONDITIONS = ("concept", "exhaustive", "one_sigmoid", "control")
TEXT_LORA_RANK = 1
ENHANCER_LORA_RANK = 3
STEPS = 3000
LOG_EVERY = 100
BATCH = 8
UNMATCHED = -1e4


@dataclass
class Output:
    logits: torch.Tensor  # (P, Q) query score: maximum token logit
    mean_scores: torch.Tensor  # (P, Q) mean token probability over the phrase (secondary score)
    boxes_xyxy: torch.Tensor  # (P, Q, 4), normalized
    queries: torch.Tensor  # (P, Q, C) final decoder output
    pooled_text: torch.Tensor  # (P, C) mean enhanced text feature over the phrase


class CachedBackbone(torch.nn.Module):
    """Runs the frozen image backbone once per image and repeats its output per prompt."""

    def __init__(self, backbone: torch.nn.Module):
        super().__init__()
        self.backbone = backbone
        self.position_embedding = backbone.position_embedding
        self.cached = None

    def encode(self, pixel_values: torch.Tensor) -> None:
        mask = torch.ones(pixel_values.shape[0], *pixel_values.shape[2:], dtype=torch.long, device=pixel_values.device)
        with torch.no_grad():
            self.cached = self.backbone(pixel_values, mask)

    def forward(self, pixel_values: torch.Tensor, pixel_mask: torch.Tensor):
        n = len(pixel_values)
        features, positions = self.cached
        return ([(f.expand(n, -1, -1, -1), m.expand(n, -1, -1)) for f, m in features],
                [p.expand(n, -1, -1, -1) for p in positions])


def deformable_sampling(value, spatial_shapes, shapes_list, level_start_index, locations, weights, im2col_step):
    """transformers' MultiScaleDeformableAttention summed level by level instead of stacking
    all levels first: same result, less memory traffic (the bottleneck of a training step)."""
    batch, _, heads, dim = value.shape
    grids = (2 * locations - 1).permute(3, 0, 2, 1, 4, 5).flatten(1, 2)  # (levels, B * heads, Q, points, 2)
    weights = weights.permute(3, 0, 2, 1, 4).flatten(1, 2)[:, :, None]  # (levels, B * heads, 1, Q, points)
    out = 0.0
    for level, (v, (h, w)) in enumerate(zip(value.split([h * w for h, w in shapes_list], dim=1), shapes_list)):
        grid = v.permute(0, 2, 3, 1).reshape(batch * heads, dim, h, w)
        sampled = F.grid_sample(grid, grids[level], mode="bilinear", padding_mode="zeros", align_corners=False)
        out = out + (sampled * weights[level]).sum(-1)
    return out.view(batch, heads * dim, -1).transpose(1, 2).contiguous()


def prompt_text(sentence: str) -> str:
    """Lower case, closed by a period. '.' and '?' separate phrases in Grounding DINO, so
    inside an expression they are replaced by spaces."""
    return " ".join(sentence.lower().replace(".", " ").replace("?", " ").split()) + "."


class GroundingDino:
    def __init__(self):
        from transformers import AutoImageProcessor, AutoTokenizer, GroundingDinoForObjectDetection

        self.device = torch.device("cuda")
        self.processor = AutoImageProcessor.from_pretrained(MODEL_DIR)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        self.model = GroundingDinoForObjectDetection.from_pretrained(MODEL_DIR, dtype=torch.float32)
        self.model.to(self.device).eval().requires_grad_(False)  # dropout off, as for SAM 3
        self.model.model.backbone = CachedBackbone(self.model.model.backbone)
        for layer in self.model.model.encoder.layers:  # recomputed in the backward pass: 8 prompts fit in memory
            layer.forward = partial(checkpoint, layer.forward, use_reentrant=False)
        for module in self.model.modules():
            if type(module).__name__ == "MultiScaleDeformableAttention":
                module.forward = deformable_sampling

    def encode_image(self, image: Image.Image) -> torch.Tensor:
        pixels = self.processor(images=image, return_tensors="pt")["pixel_values"].to(self.device)
        self.model.model.backbone.encode(pixels)
        return pixels

    def ground(self, pixels: torch.Tensor, sentences: list[str]) -> Output:
        tok = self.tokenizer([prompt_text(s) for s in sentences], padding=True, return_tensors="pt").to(self.device)
        # Training runs under bf16 autocast (LoRA weights and losses in fp32), evaluation in fp32.
        with torch.autocast("cuda", torch.bfloat16, enabled=torch.is_grad_enabled()):
            out = self.model(pixel_values=pixels.expand(len(sentences), -1, -1, -1), **tok)
        special = torch.isin(tok["input_ids"], torch.tensor([101, 102, 1012, 1029], device=self.device))
        phrase = (tok["attention_mask"].bool() & ~special).float()
        phrase = phrase / phrase.sum(1, keepdim=True).clamp(min=1)
        token_logits = out.logits[..., : phrase.shape[1]].float()
        cx, cy, w, h = out.pred_boxes.float().unbind(-1)
        return Output(
            logits=token_logits.amax(-1),
            mean_scores=(token_logits.sigmoid() * phrase[:, None]).sum(-1),
            boxes_xyxy=torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1),
            queries=out.last_hidden_state,
            pooled_text=(out.encoder_last_hidden_state_text * phrase[..., None]).sum(1),
        )

    def add_lora(self) -> dict[str, list[torch.nn.Parameter]]:
        return {
            "text": apply_lora(self.model.model.text_backbone.encoder, TEXT_LORA_RANK),
            "enhancer": apply_lora(self.model.model.encoder.layers, ENHANCER_LORA_RANK),
        }


def load_coco() -> COCO:
    return COCO(str(DATA_ROOT / "coco/annotations/instances_train2014.json"))


def open_image(row) -> Image.Image:
    return Image.open(refcoco.image_path(row.file_name)).convert("RGB")


def normalized_boxes(anns: list[dict], w: int, h: int, device) -> torch.Tensor:
    return torch.tensor([[x / w, y / h, (x + bw) / w, (y + bh) / h] for x, y, bw, bh in (a["bbox"] for a in anns)],
                        dtype=torch.float32, device=device)


# ---------------------------------------------------------------- evaluation


def pixel_iou(a: torch.Tensor, b: torch.Tensor, w: int, h: int) -> torch.Tensor:
    scale = torch.tensor([w, h, w, h], dtype=torch.float32, device=a.device)
    return box_iou_xyxy(a * scale, b * scale)


@torch.inference_mode()
def evaluate(model: GroundingDino, coco: COCO, expressions: pd.DataFrame, features: dict | None = None) -> pd.DataFrame:
    """Top-1 box records with the buckets of `evaluation.dev` (box IoU instead of mask IoU). With
    `features`, also collects the probe inputs of spatial expressions (protocol of linear_probes)."""
    records = []
    groups = list(expressions.groupby("image_id"))
    for gi, (image_id, rows) in enumerate(groups):
        first = rows.iloc[0]
        w, h = int(first.width), int(first.height)
        pixels = model.encode_image(open_image(first))
        anns = coco.loadAnns(coco.getAnnIds(imgIds=[int(image_id)]))
        inst = normalized_boxes(anns, w, h, model.device)
        cats = [a["category_id"] for a in anns]
        for start in range(0, len(rows), BATCH):
            chunk = rows.iloc[start : start + BATCH]
            g = model.ground(pixels, list(chunk["sentence"]))
            gt = referent_boxes(chunk, model.device).float()
            for p, r in enumerate(chunk.itertuples(index=False)):
                top = int(g.logits[p].argmax())
                iou = float(pixel_iou(g.boxes_xyxy[p, top][None], gt[p][None], w, h))
                best_iou, best = pixel_iou(g.boxes_xyxy[p, top][None], inst, w, h)[0].max(0)
                if iou >= MATCH_IOU:
                    bucket = "correct"
                elif best_iou >= MATCH_IOU:
                    bucket = "wrong instance" if cats[int(best)] == r.category_id else "wrong object"
                else:
                    bucket = "partial" if iou >= PARTIAL_IOU else "miss"
                record = {"dataset": r.dataset, "relation": r.relation, "sent_id": int(r.sent_id),
                          "image_id": int(image_id), "iou": iou, "bucket": bucket,
                          "best_iou": float(pixel_iou(gt[p][None], g.boxes_xyxy[p], w, h).max()), "score_pick": None}
                cands = [k for k, a in enumerate(anns) if a["category_id"] == r.category_id and not a["iscrowd"]]
                ref = [k for k, c in enumerate(cands) if anns[c]["id"] == r.ann_id]
                if len(cands) >= 2 and ref:
                    cand_iou = pixel_iou(inst[cands], g.boxes_xyxy[p], w, h)  # (K, Q)
                    c_iou, c_q = cand_iou.max(1)
                    matched = c_iou >= MATCH_IOU
                    if matched[ref[0]]:
                        # An instance's own score is the highest score of any query on it (IoU >=
                        # MATCH_IOU, each query assigned to the instance it overlaps most): the
                        # confident query is often a near-duplicate of the best-overlapping one.
                        owner = cand_iou.argmax(0)
                        on = (cand_iou >= MATCH_IOU) & (owner[None] == torch.arange(len(cands), device=owner.device)[:, None])
                        score = g.logits[p][None].masked_fill(~on, UNMATCHED).amax(1)
                        record["score_pick"] = bool(score.argmax() == ref[0])
                        if features is not None and r.relation != "non-spatial":
                            collect(features, g, p, r, inst[cands], c_q, matched, ref[0], score)
                records.append(record)
        if gi % 500 == 0:
            print(f"eval: {gi}/{len(groups)} images", flush=True)
    return pd.DataFrame(records)


def collect(features: dict, g: Output, p: int, r, boxes, q, matched, ref: int, score) -> None:
    expr = features["num_exprs"]
    features["num_exprs"] += 1
    n = len(boxes)
    wh = boxes[:, 2:] - boxes[:, :2]
    features["query"].append(g.queries[p, q].cpu())
    features["geometry"].append(torch.cat([(boxes[:, :2] + boxes[:, 2:]) / 2, wh, wh.prod(1, keepdim=True)], 1).cpu())
    features["prompt"].append(g.pooled_text[p].expand(n, -1).cpu())
    features["score"].append(score.cpu())
    features["score_best_box"].append(g.logits[p, q].masked_fill(~matched, UNMATCHED).cpu())
    features["score_mean"].append(g.mean_scores[p, q].masked_fill(~matched, UNMATCHED).cpu())
    for k in range(n):
        features["rows"].append({"expr": expr, "sent_id": int(r.sent_id), "image_id": int(r.image_id),
                                 "dataset": r.dataset, "relation": r.relation, "is_referent": k == ref,
                                 "matched": bool(matched[k]), "num_candidates": n})


FEATURE_KEYS = ("query", "geometry", "prompt", "score", "score_best_box", "score_mean")


def baseline() -> None:
    """All dev expressions (superset of `dev_expressions()`, whose non-spatial part
    is a sample): the full set is what published RefCOCO accuracies compare to."""
    df = refcoco.load_expressions()
    dev = df[(df["split"] == "train") & df["image_id"].isin(splits.read_split("dev"))].copy()
    dev["relation"] = dev["relation"].fillna("non-spatial")
    features = {"num_exprs": 0, "rows": [], **{k: [] for k in FEATURE_KEYS}}
    records = evaluate(GroundingDino(), load_coco(), dev, features)
    paper = dev_expressions()
    keys = set(zip(paper["dataset"], paper["sent_id"]))
    records["in_paper_dev"] = [k in keys for k in zip(records["dataset"], records["sent_id"])]
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(FEATURES_PATH, **{k: torch.cat(features[k]).float().numpy() for k in FEATURE_KEYS})
    pd.DataFrame(features["rows"]).to_parquet(META_PATH)
    records.to_parquet(RUNS_DIR / "baseline.parquet")
    print("Acc@0.5, all dev expressions:", records.groupby("dataset")["iou"].agg(lambda x: (x >= 0.5).mean()).to_dict())
    print(table(records[records["in_paper_dev"]]).to_string())


def groups_of(records: pd.DataFrame) -> dict[str, pd.DataFrame]:
    rel = records["relation"]
    return {"all": records, **{k: records[rel == k] for k in ("non-spatial", "absolute", "ordinal", "relative")},
            "ord.+rel.": records[rel.isin(["ordinal", "relative"])]}


def metrics(g: pd.DataFrame) -> dict[str, float]:
    correct, wrong = (g["bucket"] == "correct").sum(), (g["bucket"] == "wrong instance").sum()
    pick = g["score_pick"].dropna().astype(float)
    return {"n": len(g), "box_iou": g["iou"].mean(), "acc50": (g["iou"] >= MATCH_IOU).mean(),
            "instance_choice": correct / (correct + wrong), "wrong_instance": wrong / len(g),
            "best_iou": g["best_iou"].mean(), "score_pick": pick.mean()}


def table(records: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({k: metrics(g) for k, g in groups_of(records).items()}).T.round(3)


# ---------------------------------------------------------------- probe


def probe() -> None:
    data = np.load(FEATURES_PATH)
    meta = pd.read_parquet(META_PATH).reset_index(drop=True)
    rng = np.random.default_rng(linear_probes.SEED)
    images = meta["image_id"].unique()
    train_images = set(rng.choice(images, size=int(0.7 * len(images)), replace=False).tolist())
    train = meta["image_id"].isin(train_images).to_numpy()
    test_meta = meta[~train]
    out = {"chance": test_meta.groupby("expr")["num_candidates"].first().rdiv(1.0)}
    for name, key in (("own score", "score"), ("own score, best-overlapping query only", "score_best_box"),
                      ("own score, best-overlapping query, mean over tokens", "score_mean")):
        out[name] = linear_probes.top1_correct(data[key][~train], test_meta).astype(float)
    for name, key, bilinear in (("geometry, linear", "geometry", False), ("geometry x prompt", "geometry", True),
                                ("query, linear", "query", False), ("query x prompt", "query", True)):
        scores = linear_probes.train_probe(data[key], data["prompt"], meta, train, bilinear)
        out[name] = linear_probes.top1_correct(scores[~train], test_meta).astype(float)
    result = pd.DataFrame(out)
    first = test_meta.groupby("expr").first()
    result[["relation", "image_id", "dataset", "sent_id"]] = first[["relation", "image_id", "dataset", "sent_id"]]
    result.to_parquet(RUNS_DIR / "probe.parquet")
    print("train expressions", meta.loc[train, "expr"].nunique(), "matched candidates", meta["matched"].mean())
    print(result[list(out)].mean().round(3).to_string())
    print(result.groupby("relation")[list(out)].mean().round(3).T.to_string())


# ---------------------------------------------------------------- training


def localization_loss(g: Output, targets: list[torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
    """Box part of training.localization_loss: queries with IoU >= MATCH_IOU to a target, and
    the best query of each target, regressed to it; averaged per prompt."""
    l1, giou = 0.0, 0.0
    for p, boxes in enumerate(targets):
        ious = box_iou_xyxy(boxes, g.boxes_xyxy[p].detach())
        best_iou, assign = ious.max(0)
        selected = best_iou >= MATCH_IOU
        forced = ious.argmax(1)
        selected[forced] = True
        assign[forced] = torch.arange(len(boxes), device=assign.device)
        q = selected.nonzero(as_tuple=True)[0]
        pred, gt = g.boxes_xyxy[p, q], boxes[assign[q]]
        l1 = l1 + (pred - gt).abs().sum(-1).mean() / len(targets)
        giou = giou + generalized_box_iou_loss(pred, gt, reduction="mean") / len(targets)
    loss = LOC_WEIGHTS["box_l1"] * l1 + LOC_WEIGHTS["box_giou"] * giou
    return loss, {"box_l1": float(l1), "box_giou": float(giou)}


def target_boxes(rows: pd.DataFrame, cond: str, coco: COCO, device) -> list[torch.Tensor]:
    if cond in ("control", "one_sigmoid"):
        return list(referent_boxes(rows, device).float()[:, None])
    out = []
    for r in rows.itertuples():
        anns = category_instances(coco, r.image_id, r.category_id)
        if not any(a["id"] == r.ann_id for a in anns):  # referent annotated as crowd
            anns = anns + coco.loadAnns([int(r.ann_id)])
        out.append(normalized_boxes(anns, int(r.width), int(r.height), device))
    return out


def train(cond: str, seed: int, lr: float, steps: int, eval_limit: int | None, name: str) -> None:
    out_path = RUNS_DIR / f"{name}.json"
    if out_path.exists():
        print(f"{out_path} exists; nothing to do")
        return
    torch.manual_seed(seed)
    model, coco = GroundingDino(), load_coco()
    groups_params = model.add_lora()
    params = [p for ps in groups_params.values() for p in ps]
    config = {"cond": cond, "seed": seed, "lr": lr, "steps": steps, "expressions_per_step": EXPRESSIONS_PER_STEP,
              "text_lora_rank": TEXT_LORA_RANK, "enhancer_lora_rank": ENHANCER_LORA_RANK,
              "trainable_params": {k: sum(p.numel() for p in ps) for k, ps in groups_params.items()}}
    print(config, flush=True)
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=steps, pct_start=0.05)
    rng = np.random.default_rng(seed)
    groups = [g for _, g in train_expressions(spatial_only=False).groupby("image_id")]
    parts, curve, start = [], [], time.perf_counter()
    for step in range(steps):
        rows = sample_step(groups, rng)
        if cond == "concept":
            rows = rows.drop_duplicates("category_id")
            rows = rows.assign(sentence=[coco.cats[int(c)]["name"] for c in rows["category_id"]])
        pixels = model.encode_image(open_image(rows.iloc[0]))
        g = model.ground(pixels, list(rows["sentence"]))
        targets = target_boxes(rows, cond, coco, model.device)
        ious = [box_iou_xyxy(t, g.boxes_xyxy[p].detach()) for p, t in enumerate(targets)]
        if cond == "control":
            cls = referring_loss(g.logits, torch.cat(ious), "multi")
        else:
            cls = exhaustive_loss(g.logits, ious)
        loc, loc_parts = localization_loss(g, targets)
        loss = loc if cls is None else cls + loc
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if step == 0:
            config["first_step_grad_norms"] = {
                k: float(torch.stack([p.grad.norm() for p in ps if p.grad is not None]).norm()) for k, ps in groups_params.items()}
            config["params_without_grad"] = sum(p.grad is None for p in params)
            print(config["first_step_grad_norms"], "without grad:", config["params_without_grad"], flush=True)
        optimizer.step()
        scheduler.step()
        parts.append({"cls": float("nan") if cls is None else float(cls), **loc_parts})
        if (step + 1) % LOG_EVERY == 0:
            point = {"step": step + 1, **pd.DataFrame(parts[-LOG_EVERY:]).mean().to_dict()}
            curve.append(point)
            print({k: round(v, 4) for k, v in point.items()}, f"{time.perf_counter() - start:.0f}s "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f}GB", flush=True)
    config["train_seconds"] = time.perf_counter() - start
    state = {n: p.detach().cpu() for n, p in model.model.named_parameters() if "lora_" in n}
    torch.save({"config": config, "state": state}, RUNS_DIR / f"{name}.pt")

    dev = dev_expressions()
    if eval_limit is not None:
        dev = dev[dev["image_id"].isin(np.sort(dev["image_id"].unique())[:eval_limit])]
    records = evaluate(model, coco, dev)
    records.to_parquet(RUNS_DIR / f"{name}.parquet")
    out_path.write_text(json.dumps({**config, "curve": curve, "eval_images": eval_limit}))
    print(table(records).to_string())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("baseline", "probe", "train", "report"))
    parser.add_argument("--cond", choices=CONDITIONS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--eval-images", type=int, help="learning-rate check: only the first N dev images")
    parser.add_argument("--name")
    args = parser.parse_args()
    if args.command == "train":
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        train(args.cond, args.seed, args.lr, args.steps, args.eval_images, args.name or f"{args.cond}_s{args.seed}")
    elif args.command == "report":
        from spatial_sam3.experiments.second_model_report import report

        report(RUNS_DIR, RESULTS_DIR)
    else:
        {"baseline": baseline, "probe": probe}[args.command]()


if __name__ == "__main__":
    main()
