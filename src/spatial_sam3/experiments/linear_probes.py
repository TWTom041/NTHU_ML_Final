"""Linear probes: at which stage is the referent still identifiable among the
same-category candidates, and does SAM3's own score use that information?

Expressions: dev spatial expressions whose image has >= 2 non-crowd COCO instances of the
referent's category. Candidates are those instances; the label is the referent. Each
candidate is matched to a SAM3 query by box IoU (expressions whose referent is not matched
are excluded: that is a detection failure, not a ranking failure).

Per candidate features:
  vision    backbone features pooled over the instance mask   (prompt-free, before fusion)
  memory    fusion-encoder output pooled over the instance mask
  query     matched decoder query embedding, before scoring
  top_query the same for the highest-scoring query on the instance
  geometry  normalized box cx, cy, w, h, area
and per expression the pooled scoring prompt p.

Probes (softmax over an expression's candidates, trained on 70% of dev images, tested on
the rest): linear(f) and low-rank bilinear f^T W p + linear(f).

SAM3's own ranking gives each candidate the highest score of any query on it (box IoU
>= 0.5, each query counted for the candidate it overlaps most). The score of the best-box
query alone is also reported, but it understates SAM3: several queries can lie on one
object, and SAM3 usually gives only one of them a high score.

    GPUS=1 scripts/art2 uv run python -m spatial_sam3.experiments.linear_probes extract
    scripts/art2 uv run python -m spatial_sam3.experiments.linear_probes probe
"""

import json
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from pycocotools.coco import COCO

from spatial_sam3.data import refcoco, splits
from spatial_sam3.masks import box_iou_xyxy
from spatial_sam3.paths import DATA_ROOT, ML_ROOT, RESULTS_DIR
from spatial_sam3.sam3_runner import Sam3Runner

SEED = 0
BATCH = 8
MATCH_IOU = 0.5
FEATURES_PATH = ML_ROOT / "features/b1b_dev.npz"
META_PATH = ML_ROOT / "features/b1b_dev_meta.parquet"
OUT_JSON = RESULTS_DIR / "linear_probes.json"
OUT_MD = RESULTS_DIR / "linear_probes.md"
GRID = 72  # fusion-encoder token grid (1008 / 14)


def region_pool(grid_feats: torch.Tensor, mask: np.ndarray) -> torch.Tensor:
    """(HW, C) token features, HxW bool mask -> (C,) mask-weighted mean on the token grid."""
    m = torch.as_tensor(mask, dtype=torch.float32, device=grid_feats.device)[None, None]
    w = F.adaptive_avg_pool2d(m, GRID).flatten()  # fraction of each token covered
    if w.sum() == 0:
        w = torch.ones_like(w)
    return (grid_feats * w[:, None]).sum(0) / w.sum()


def extract() -> None:
    df = refcoco.load_expressions()
    dev = df[(df["split"] == "train") & df["image_id"].isin(splits.read_split("dev")) & df["relation"].notna()]
    coco = COCO(str(DATA_ROOT / "coco/annotations/instances_train2014.json"))
    runner = Sam3Runner(amp_dtype=torch.float16)

    rows, feats = [], {k: [] for k in ("vision", "memory", "query", "top_query", "geometry", "sam3_logit", "sam3_best_box_logit", "prompt")}
    num_exprs = 0
    groups = list(dev.groupby("image_id"))
    for gi, (image_id, exprs) in enumerate(groups):
        first = exprs.iloc[0]
        h, w = int(first.height), int(first.width)
        anns_by_cat: dict[int, list] = {}
        for a in coco.loadAnns(coco.getAnnIds(imgIds=[int(image_id)], iscrowd=False)):
            anns_by_cat.setdefault(a["category_id"], []).append(a)
        exprs = exprs[[len(anns_by_cat.get(c, [])) >= 2 for c in exprs["category_id"]]]
        exprs = exprs[[r.ann_id in {a["id"] for a in anns_by_cat[r.category_id]} for r in exprs.itertuples()]]
        if exprs.empty:
            continue
        image = Image.open(refcoco.image_path(first.file_name)).convert("RGB")
        image_features = runner.encode_image(image)
        vision_grid = image_features["backbone_fpn"][-1][0].flatten(1).T.float()  # (HW, C)
        masks = {a["id"]: coco.annToMask(a).astype(bool) for anns in anns_by_cat.values() for a in anns}
        vision_cache: dict[int, torch.Tensor] = {}

        for start in range(0, len(exprs), BATCH):
            chunk = exprs.iloc[start : start + BATCH]
            g = runner.ground(image_features, list(chunk["sentence"]), capture=True)
            for p, r in enumerate(chunk.itertuples(index=False)):
                cands = anns_by_cat[r.category_id]
                boxes = torch.tensor(
                    [[x / w, y / h, (x + bw) / w, (y + bh) / h] for x, y, bw, bh in (a["bbox"] for a in cands)],
                    device=runner.device,
                )
                iou = box_iou_xyxy(boxes, g.boxes_xyxy[p])  # (candidates, queries)
                best_iou, best_q = iou.max(1)
                on_cand = (iou >= MATCH_IOU) & (iou == iou.max(0).values)
                # Candidates without a query get a very low logit: SAM3 did not find them.
                max_logit, top_q = torch.where(on_cand, g.logits[p][None], -1e4).max(1)
                top_q = torch.where(on_cand.any(1), top_q, best_q)
                ref = [a["id"] for a in cands].index(r.ann_id)
                if best_iou[ref] < MATCH_IOU:
                    continue
                expr_idx = num_exprs
                num_exprs += 1
                for k, a in enumerate(cands):
                    if a["id"] not in vision_cache:
                        vision_cache[a["id"]] = region_pool(vision_grid, masks[a["id"]])
                    q = int(best_q[k])
                    bx = boxes[k]
                    rows.append(
                        {
                            "expr": expr_idx,
                            "sent_id": int(r.sent_id),
                            "image_id": int(image_id),
                            "dataset": r.dataset,
                            "relation": r.relation,
                            "is_referent": k == ref,
                            "matched": bool(best_iou[k] >= MATCH_IOU),
                            "num_candidates": len(cands),
                        }
                    )
                    feats["vision"].append(vision_cache[a["id"]].cpu())
                    feats["memory"].append(region_pool(g.stages["fused_memory"][p], masks[a["id"]]).cpu())
                    feats["query"].append(g.stages["queries"][p, q].cpu())
                    feats["top_query"].append(g.stages["queries"][p, int(top_q[k])].cpu())
                    feats["geometry"].append(
                        torch.stack(
                            [(bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2, bx[2] - bx[0], bx[3] - bx[1],
                             (bx[2] - bx[0]) * (bx[3] - bx[1])]
                        ).cpu()
                    )
                    logit = g.logits[p, q] if best_iou[k] >= MATCH_IOU else torch.tensor(-1e4)
                    feats["sam3_best_box_logit"].append(logit.reshape(1).cpu())
                    feats["sam3_logit"].append(max_logit[k].reshape(1).cpu())
                    feats["prompt"].append(g.stages["pooled_prompt"][p].cpu())
        if gi % 200 == 0:
            print(f"{gi}/{len(groups)} images, {len(rows)} candidate rows", flush=True)

    FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(FEATURES_PATH, **{k: torch.stack(v).float().numpy() for k, v in feats.items()})
    pd.DataFrame(rows).to_parquet(META_PATH)
    print(f"saved {len(rows)} rows for {pd.DataFrame(rows)['expr'].nunique()} expressions")


class Probe(torch.nn.Module):
    def __init__(self, dim: int, prompt_dim: int, bilinear: bool, rank: int = 32):
        super().__init__()
        self.linear = torch.nn.Linear(dim, 1)
        self.bilinear = bilinear
        if bilinear:
            self.u = torch.nn.Linear(dim, rank, bias=False)
            self.v = torch.nn.Linear(prompt_dim, rank, bias=False)

    def forward(self, f: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        s = self.linear(f).squeeze(-1)
        if self.bilinear:
            s = s + (self.u(f) * self.v(p)).sum(-1)
        return s


def group_softmax_loss(scores: torch.Tensor, expr: torch.Tensor, label: torch.Tensor, n_expr: int) -> torch.Tensor:
    # log-sum-exp per expression, minus the referent's score
    mx = torch.zeros(n_expr).scatter_reduce(0, expr, scores, reduce="amax", include_self=False)
    lse = torch.log(torch.zeros(n_expr).index_add(0, expr, torch.exp(scores - mx[expr]))) + mx
    return (lse - torch.zeros(n_expr).index_add(0, expr, scores * label)).mean()


def top1_correct(scores: np.ndarray, meta: pd.DataFrame) -> pd.Series:
    m = meta.assign(score=scores)
    best = m.loc[m.groupby("expr")["score"].idxmax()]
    return best.set_index("expr")["is_referent"]


def train_probe(x: np.ndarray, p: np.ndarray, meta: pd.DataFrame, train: np.ndarray, bilinear: bool) -> np.ndarray:
    torch.manual_seed(SEED)
    mu, sd = x[train].mean(0), x[train].std(0) + 1e-6
    xt = torch.as_tensor((x - mu) / sd, dtype=torch.float32)
    pm, ps = p[train].mean(0), p[train].std(0) + 1e-6
    pt = torch.as_tensor((p - pm) / ps, dtype=torch.float32)
    expr_codes = pd.factorize(meta.loc[train, "expr"])[0]
    expr = torch.as_tensor(expr_codes)
    label = torch.as_tensor(meta.loc[train, "is_referent"].to_numpy(), dtype=torch.float32)
    model = Probe(x.shape[1], p.shape[1], bilinear)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    n_expr = int(expr.max()) + 1
    for _ in range(300):
        opt.zero_grad()
        loss = group_softmax_loss(model(xt[train], pt[train]), expr, label, n_expr)
        loss.backward()
        opt.step()
    with torch.no_grad():
        return model(xt, pt).numpy()


def paired_interval(table: pd.DataFrame, a: str, b: str, draws: int = 5000) -> list[float]:
    """Mean of a - b with a 95% bootstrap interval, resampling images."""
    per_image = (table[a] - table[b]).groupby(table["image_id"]).agg(["sum", "size"]).to_numpy()
    idx = np.random.default_rng(SEED).integers(0, len(per_image), (draws, len(per_image)))
    total = per_image[idx].sum(1)
    lo, hi = np.percentile(total[:, 0] / total[:, 1], [2.5, 97.5])
    return [float((table[a] - table[b]).mean()), float(lo), float(hi)]


def compare_with_sam3sp(table: pd.DataFrame, meta: pd.DataFrame) -> dict[str, list[float]]:
    """SAM3-Sp's correct answers minus each probe's, on all test expressions and where both SAM3
    and SAM3-Sp land on an instance of the category, so that finding it plays no part."""
    ids = pd.MultiIndex.from_frame(meta.groupby("expr")[["dataset", "sent_id"]].first().loc[table.index])
    buckets = {}
    for model in ("baseline_dev", "sam3sp_control"):
        saved = json.loads((RESULTS_DIR / f"{model}.json").read_text())
        records = pd.DataFrame(saved["records"] if isinstance(saved, dict) else saved).set_index(["dataset", "sent_id"])
        buckets[model] = records.loc[ids, "top1_bucket"].to_numpy()
    both = np.logical_and(*(np.isin(b, ["correct", "wrong instance"]) for b in buckets.values()))
    table = table.assign(**{"SAM3-Sp": (buckets["sam3sp_control"] == "correct").astype(float)})
    return {
        f"{name}, {label} ({len(rows)})": paired_interval(rows, "SAM3-Sp", name)
        for name in ("query, linear", "memory, linear")
        for label, rows in (("all", table), ("both models on the category", table[both]))
    }


def probe() -> None:
    data = np.load(FEATURES_PATH)
    meta = pd.read_parquet(META_PATH).reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    images = meta["image_id"].unique()
    train_images = set(rng.choice(images, size=int(0.7 * len(images)), replace=False).tolist())
    train = meta["image_id"].isin(train_images).to_numpy()
    test = ~train
    test_meta = meta[test]
    prompt = data["prompt"]

    results: dict[str, pd.Series] = {
        "chance": test_meta.groupby("expr")["num_candidates"].first().rdiv(1.0),
        "SAM3 score": top1_correct(data["sam3_logit"][test, 0], test_meta).astype(float),
        "SAM3 score, best-box query only": top1_correct(data["sam3_best_box_logit"][test, 0], test_meta).astype(float),
    }
    probes = [
        ("geometry, linear", "geometry", False),
        ("geometry x prompt", "geometry", True),
        ("vision, linear", "vision", False),
        ("vision x prompt", "vision", True),
        ("memory, linear", "memory", False),
        ("memory x prompt", "memory", True),
        ("query, linear", "query", False),
        ("query x prompt", "query", True),
        ("top query, linear", "top_query", False),
    ]
    for name, key, bilinear in probes:
        scores = train_probe(data[key], prompt, meta, train, bilinear)
        results[name] = top1_correct(scores[test], test_meta).astype(float)
        print(name, f"{results[name].mean():.3f}", flush=True)

    rel = test_meta.groupby("expr")["relation"].first()
    table = pd.DataFrame({k: v for k, v in results.items()})
    table["relation"] = rel
    table["image_id"] = test_meta.groupby("expr")["image_id"].first()
    summary = {
        "test_expressions": int(len(table)),
        "train_expressions": int(meta.loc[train, "expr"].nunique()),
        "overall": table.drop(columns=["relation", "image_id"]).mean().to_dict(),
        "by_relation": {r: g.drop(columns=["relation", "image_id"]).mean().to_dict() for r, g in table.groupby("relation")},
        "n_by_relation": table["relation"].value_counts().to_dict(),
        "probe - SAM3 score": {
            f"{p}, {c}": paired_interval(g, p, "SAM3 score")
            for p in ("query, linear", "top query, linear", "memory, linear")
            for c, g in [("overall", table), *table.groupby("relation")]
        },
        "SAM3-Sp - probe": compare_with_sam3sp(table, test_meta),
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    cols = ["overall", *sorted(summary["by_relation"])]
    lines = [
        "| top-1 among same-category candidates | " + " | ".join(cols) + " |",
        "|---|" + "---:|" * len(cols),
        "| test expressions | "
        + " | ".join([str(summary["test_expressions"])] + [str(summary["n_by_relation"][c]) for c in cols[1:]])
        + " |",
    ]
    for method in summary["overall"]:
        vals = [summary["overall"][method]] + [summary["by_relation"][c][method] for c in cols[1:]]
        lines.append(f"| {method} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
    lines += ["", "probe minus SAM3 score [95% interval, resampling images]:", ""]
    lines += [f"- {c}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]" for c, (m, lo, hi) in summary["probe - SAM3 score"].items()]
    lines += ["", "SAM3-Sp (top query, correct if mask IoU >= 0.5) minus probe:", ""]
    lines += [f"- {c}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]" for c, (m, lo, hi) in summary["SAM3-Sp - probe"].items()]
    OUT_MD.write_text("# Linear probes — referent identification, dev split\n\n" + "\n".join(lines) + "\n")
    print(OUT_MD.read_text())


if __name__ == "__main__":
    {"extract": extract, "probe": probe}[sys.argv[1]]()
