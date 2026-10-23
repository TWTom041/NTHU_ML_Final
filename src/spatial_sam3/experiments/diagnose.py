"""SPEC E4 / §5.2 steps 1-3: failure attribution, slices, and failure galleries on dev.

Every failing dev expression (IoU < 0.5) of a method is assigned to exactly one bucket, tested
in pipeline order; buckets are counted overall and per slice (relation type, number of
same-category COCO instances, GT mask area, dataset, expression length), and a gallery of the
largest bucket is rendered.

Track B (one prediction = union of the method's selected masks; COCO instances of the image):
  Miss            nothing returned                                        (sub: "nothing returned")
  Over-selection  the referent AND >= 1 other instance of its category are covered (>= 50% of
                  their area); sub: all instances / some instances
  Wrong instance  the prediction lands on another instance of the referent's category, not on
                  the referent ("lands on" = covers >= 50% of it, or >= 50% of the prediction is
                  inside it)
  Mask quality    the prediction lands on the referent (or overlaps it most, IoU >= 0.1), IoU < 0.5
  Miss            otherwise: the referent is not detected (sub: other category / background)
  Teacher noise   training labels only: no deployed model trains on SAM3 Agent labels (LOG
                  2026-10-19, G2), so it is 0 for every method; the Agent's own disagreement with
                  GT is reported separately on the dev225 run.
  Views: plain SAM3 top-1 (the SPEC baseline prediction) and thresholded (Sam3Processor's score
  > 0.5 set, SAM3's native output); `final` (CLI default).

Track A (selector over SAM3 target-phrase candidates, $ML_ROOT/lv/dev/candidates.jsonl: score >=
0.3, dedup box IoU 0.7, <= 20; 4,217 dev expressions = all ordinal + relative + 1,000 absolute):
  Parser            parse wrong on the hand-checked subset (data/parser_gold.csv, parser_eval.judge)
  Candidate recall  no candidate with IoU >= 0.5 (sub: no candidates / the referent is among the
                    candidates but no mask reaches 0.5 / the referent is not among them)
  Selection         a correct candidate exists; the selector picked one not on the referent, or
                    did not pick (rule unresolved -> SAM3 fallback)
  Threshold         correct candidate ranked top but cut by the selector's score cutoff: every
                    evaluated selector is an argmax without cutoff, so 0 by construction
  Mask quality      the picked candidate lands on the referent, IoU < 0.5
  Selectors: rules (rules_dev), LV-zs (lv_zs_dev), LV-ft (lv_ft_dev dim-full-fp32head), SAM3
  top-score candidate (reference); and `final`'s NEAR-routed relative expressions (geometry
  rules over SAM3-Sp candidates).

Subcommands:
  dump     GPU. Masks of plain SAM3 (top-1 and > 0.5 set) and of `final` for all 9,865
           `baseline_dev` expressions (one image encoding shared; resumable per image)
           -> $ML_ROOT/runs/diagnose/masks.jsonl. The per-expression records of baseline_dev /
           final_select store IoU only, no masks, so instance matching needs this re-run.
  analyze  CPU. Buckets, slices, consistency with the stored records, Agent teacher noise,
           galleries -> results/diagnose/{plain_sam3,final,track_a}.md, diagnose.json,
           buckets.csv, gallery_*.jpg. Text below the OBSERVATIONS marker of an existing .md is
           kept (hand-written §5.2 step 3 observations).

    CPUS=8 MEM=48G TIME=180 scripts/gpu_slot uv run python -W ignore -m spatial_sam3.experiments.diagnose dump
    CPUS=8 MEM=32G TIME=60 scripts/art2 uv run python -m spatial_sam3.experiments.diagnose analyze
"""

import argparse
import json
import textwrap

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO

from spatial_sam3.data import refcoco
from spatial_sam3.experiments import baseline_dev
from spatial_sam3.experiments.lv_candidates import DEV_DIR as LV_DIR
from spatial_sam3.parser import parse
from spatial_sam3.paths import DATA_ROOT, ML_ROOT, RESULTS_DIR

RUN_DIR = ML_ROOT / "runs/diagnose"
MASKS = RUN_DIR / "masks.jsonl"
OUT_DIR = RESULTS_DIR / "diagnose"
FAIL_IOU = 0.5
COVER = 0.5  # an instance is covered / landed on at >= 50%
PARTIAL_IOU = 0.1
SELECT_THRESHOLD = baseline_dev.SELECT_THRESHOLD
MAX_SELECTED = baseline_dev.MAX_SELECTED
LV_FT_RUN = "dim-full-fp32head"
GALLERY_N = 24
GALLERY_COLS = 6
GALLERY_SIDE = 300
SEED = 0
OBSERVATIONS = "<!-- OBSERVATIONS: hand-written text below this line is kept on regeneration -->"

TRACK_B = ("over-selection", "wrong instance", "miss", "mask quality")
TRACK_A = ("parser", "candidate recall", "selection", "threshold", "mask quality")
VIEWS = {  # view -> (title, file stem)
    "sam3-top1": ("plain SAM3, top-1 query (SPEC baseline prediction)", "plain_sam3"),
    "sam3-thr": ("plain SAM3, thresholded > 0.5 (Sam3Processor output)", "plain_sam3"),
    "final": ("final (SAM3-Sp + rules over SAM3-Sp candidates for NEAR relations; CLI default)", "final"),
}
SELECTORS = ("rules", "LV-zs", "LV-ft", "top-score")


# ----------------------------------------------------------------------------- masks / RLE


def rle(mask: np.ndarray) -> str:
    return mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))["counts"].decode()


def unrle(counts: str, h: int, w: int) -> np.ndarray:
    return mask_utils.decode({"size": [h, w], "counts": counts.encode()}).astype(bool)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = int((a | b).sum())
    return int((a & b).sum()) / union if union else 0.0


# ----------------------------------------------------------------------------- dump (GPU)


def _dump_image(final, plain, rows: pd.DataFrame) -> list[dict]:
    from spatial_sam3 import methods
    from spatial_sam3.masks import upsample_mask_logits

    first = rows.iloc[0]
    h, w = int(first.height), int(first.width)
    image = Image.open(refcoco.image_path(first.file_name)).convert("RGB")
    sentences = list(rows["sentence"])
    sp = final.runner
    with torch.inference_mode():
        features = sp.encode_image(image)
        sp.encode_image = lambda _image: features  # one encoding, shared with plain SAM3 (same vision weights)
        try:
            preds = final.predict_batch(image, sentences)
        finally:
            del sp.encode_image
        top1, thr = [], []
        for s in range(0, len(sentences), methods.SAM3_BATCH):
            chunk = sentences[s : s + methods.SAM3_BATCH]
            g = plain.ground(features, chunk)
            for p in range(len(chunk)):
                scores = g.scores[p]
                top = int(scores.argmax())
                sel = torch.nonzero(scores > SELECT_THRESHOLD).flatten()
                sel = sel[scores[sel].argsort(descending=True)][:MAX_SELECTED]
                masks = upsample_mask_logits(g.mask_logits[p, torch.cat([torch.tensor([top], device=sel.device), sel])], h, w)
                masks = masks.cpu().numpy()
                top1.append((masks[0], float(scores[top])))
                thr.append((masks[1:].any(0), [float(v) for v in scores[sel]]))
    out = []
    for j, r in enumerate(rows.itertuples(index=False)):
        gt = refcoco.decode_mask(r.segmentation, h, w)
        fmask = preds[j].union().cpu().numpy()
        out.append({
            "dataset": r.dataset, "sent_id": int(r.sent_id), "image_id": int(r.image_id), "height": h, "width": w,
            "sam3_top1": {"rle": rle(top1[j][0]), "score": top1[j][1], "iou": _iou(top1[j][0], gt)},
            "sam3_thr": {"rle": rle(thr[j][0]), "scores": thr[j][1], "iou": _iou(thr[j][0], gt)},
            "final": {"rle": rle(fmask), "route": preds[j].route, "n": len(preds[j].masks),
                      "scores": [float(v) for v in preds[j].scores], "iou": _iou(fmask, gt)},
        })
    return out


def dump(limit: int | None) -> None:
    from spatial_sam3 import methods

    expressions = baseline_dev.dev_expressions()
    groups = list(expressions.groupby("image_id"))
    path = MASKS
    if limit:
        groups, path = groups[:limit], RUN_DIR / "masks_smoke.jsonl"
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    done = set()
    if path.exists():
        done = {json.loads(line)["image_id"] for line in path.read_text().splitlines() if line.strip()}
    final = methods.build("final")
    plain = methods.plain_sam3_runner()
    methods.assert_shared_vision(final.runner, plain)
    todo = [(i, g) for i, g in groups if int(i) not in done]
    print(f"{len(done)} images done, {len(todo)} to go", flush=True)
    with path.open("a") as fh:
        for k, (_, rows) in enumerate(todo):
            fh.write("".join(json.dumps(r) + "\n" for r in _dump_image(final, plain, rows)))
            fh.flush()
            if k % 100 == 0:
                print(f"{k}/{len(todo)} images", flush=True)


# ----------------------------------------------------------------------------- bucket rules


class ImageInstances:
    """COCO instances of one image: masks (I, H, W), ids, categories."""

    def __init__(self, coco: COCO, image_id: int):
        anns = coco.loadAnns(coco.getAnnIds(imgIds=[image_id]))
        self.ids = [a["id"] for a in anns]
        self.cats = np.array([a["category_id"] for a in anns])
        self.masks = np.stack([coco.annToMask(a).astype(bool) for a in anns])
        self.areas = self.masks.reshape(len(anns), -1).sum(1)

    def overlap(self, pred: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per instance: coverage |P∩I|/|I|, precision |P∩I|/|P|, IoU."""
        inter = (self.masks & pred[None]).reshape(len(self.ids), -1).sum(1)
        area = max(int(pred.sum()), 1)
        return inter / np.maximum(self.areas, 1), inter / area, inter / np.maximum(self.areas + area - inter, 1)


def lands(cov: np.ndarray, prec: np.ndarray) -> np.ndarray:
    return (cov >= COVER) | (prec >= COVER)


def track_b_bucket(pred: np.ndarray, inst: ImageInstances, ref_id: int, ref_cat: int) -> tuple[str, str]:
    if not pred.any():
        return "miss", "nothing returned"
    cov, prec, iou = inst.overlap(pred)
    r = inst.ids.index(ref_id)
    same = np.flatnonzero((inst.cats == ref_cat) & (np.arange(len(inst.ids)) != r))
    on = lands(cov, prec)
    if cov[r] >= COVER and (cov[same] >= COVER).any():
        return "over-selection", "all instances" if (cov[same] >= COVER).all() else "some instances"
    if not on[r] and on[same].any():
        return "wrong instance", ""
    if on[r] or (iou[r] >= PARTIAL_IOU and iou[r] >= iou.max()):
        return "mask quality", "mask too large" if cov[r] >= COVER else "partial mask"
    other = np.flatnonzero(inst.cats != ref_cat)
    return "miss", "other category" if on[other].any() else "background / unannotated"


# ----------------------------------------------------------------------------- loading


def read_jsonl(path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_results(name: str):
    return json.loads((RESULTS_DIR / name).read_text())


ANCHOR_KINDS = ["anchor repeats the target noun / other / another", "different anchor", "no anchor parsed"]
_NOT_NOUNS = {
    "white", "black", "red", "blue", "green", "yellow", "brown", "gray", "grey", "orange", "pink", "purple", "dark", "light",
    "big", "small", "little", "large", "left", "right", "top", "bottom", "front", "back", "middle", "center", "with", "and",
    "his", "her", "their", "its", "shirt", "half", "partially", "only", "very",
}


def anchor_kind(sentence: str) -> str:
    """Relative expressions: does the parsed anchor phrase name the same kind of object as the target
    ("another cow", "the guy with red" for target "guy")? Word overlap minus colours/positions."""
    p = parse(sentence)
    if p.relation != "relative" or not p.anchor:
        return "no anchor parsed"
    anchor = set(p.anchor.split())
    if anchor & {"other", "another", "others"} or (set(p.target.split()) - _NOT_NOUNS) & anchor:
        return ANCHOR_KINDS[0]
    return ANCHOR_KINDS[1]


def dev_frame() -> pd.DataFrame:
    dev = baseline_dev.dev_expressions().copy()
    dev["sent_id"] = dev["sent_id"].astype(int)
    dev["n_words"] = dev["sentence"].str.split().str.len()
    dev["anchor_kind"] = dev["sentence"].map(anchor_kind)
    base = pd.DataFrame(load_results("baseline_dev.json"))[["dataset", "sent_id", "num_same_category", "iou_top", "top1_bucket", "thresholded_bucket"]]
    dev = dev.merge(base, on=["dataset", "sent_id"], how="left", validate="one_to_one")
    fs = load_results("final_select_dev.json")["records"]
    fs = pd.DataFrame({"dataset": fs["dataset"], "sent_id": fs["sent_id"], "near": fs["near"],
                       "final_record_iou": fs["sp+rulesSp-near:iou"], "sam3sp_record_iou": fs["sam3sp:iou"]})
    return dev.merge(fs, on=["dataset", "sent_id"], how="left", validate="one_to_one")


def parser_gold() -> pd.DataFrame:
    from spatial_sam3.experiments import parser_eval

    j = parser_eval.judge()
    j["sent_id"] = j["sent_id"].astype(int)
    return j[["dataset", "sent_id", "parse_ok", "target_ok", "relation_ok", "anchor_ok"]]


# ----------------------------------------------------------------------------- slices


def area_bin(frac: float) -> str:
    """GT mask area as a fraction of the image; cut points ≈ tertiles of the dev spatial set (0.054 / 0.097).
    COCO's absolute small/medium cut points (32², 96² px) put 7,487 of 7,865 dev referents in "large"."""
    return "small (< 5%)" if frac < 0.05 else "medium (5-10%)" if frac < 0.10 else "large (≥ 10%)"


def same_bin(n: int) -> str:
    return "1" if n <= 1 else "2" if n == 2 else "3-4" if n <= 4 else "5+"


def length_bin(n: int) -> str:
    return "1-2" if n <= 2 else "3-4" if n <= 4 else "5-7" if n <= 7 else "8+"


def cand_bin(n: int) -> str:
    return "0" if n == 0 else "1" if n == 1 else "2-3" if n <= 3 else "4-6" if n <= 6 else "7+"


SLICES = {  # column -> (title, value order); Track A only: cand_bin (frames with `n_candidates`)
    "relation": ("relation type", ["absolute", "ordinal", "relative", "non-spatial"]),
    "same_bin": ("same-category COCO instances in the image (≥ 2 for every RefCOCO-family referent)", ["2", "3-4", "5+"]),
    "cand_bin": ("number of candidates (target-phrase queries, score ≥ 0.3, dedup 0.7)", ["0", "1", "2-3", "4-6", "7+"]),
    "area_bin": ("GT mask area (share of the image)", ["small (< 5%)", "medium (5-10%)", "large (≥ 10%)"]),
    "dataset": ("dataset", ["refcoco", "refcoco+", "refcocog"]),
    "length_bin": ("expression length (words)", ["1-2", "3-4", "5-7", "8+"]),
}


def add_slices(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["same_bin"] = df["num_same_category"].map(same_bin)
    df["area_bin"] = df["gt_frac"].map(area_bin)
    df["length_bin"] = df["n_words"].map(length_bin)
    if "n_candidates" in df:
        df["cand_bin"] = df["n_candidates"].astype(int).map(cand_bin)
    return df


def bucket_table(df: pd.DataFrame, col: str | None, order: list[str], buckets: tuple[str, ...]) -> tuple[list[str], list[dict]]:
    """Markdown rows + JSON rows: n, failures, failure rate, count (share of failures) per bucket."""
    head = ["| " + (col or "") + " | n | fail | fail rate | " + " | ".join(buckets) + " |",
            "|---|---:|---:|---:|" + "---:|" * len(buckets)]
    lines, rows = head, []
    groups = [("all", df)] if col is None else [(v, df[df[col] == v]) for v in order if (df[col] == v).any()]
    for value, g in groups:
        fail = g[g["fail"]]
        counts = {b: int((fail["bucket"] == b).sum()) for b in buckets}
        n_fail = len(fail)
        rows.append({"slice": col or "all", "value": value, "n": len(g), "fail": n_fail, **counts})
        cells = [f"{counts[b]} ({100 * counts[b] / n_fail:.0f}%)" if n_fail else "0" for b in buckets]
        rate = f"{n_fail / len(g):.3f}"
        lines.append(f"| {value} | {len(g)} | {n_fail} | {rate} | " + " | ".join(cells) + " |")
    return lines, rows


def sub_table(df: pd.DataFrame, buckets: tuple[str, ...]) -> list[str]:
    fail = df[df["fail"]]
    lines = ["| bucket | sub-bucket | count | share of failures |", "|---|---|---:|---:|"]
    for b in buckets:
        g = fail[fail["bucket"] == b]
        for sub, n in g["sub"].value_counts().items():
            lines.append(f"| {b} | {sub or '—'} | {n} | {n / max(len(fail), 1):.3f} |")
    return lines


def slice_section(df: pd.DataFrame, buckets: tuple[str, ...], spatial_only: bool = True) -> tuple[list[str], list[dict]]:
    lines, rows = [], []
    base = df[df["relation"] != "non-spatial"] if spatial_only else df
    for col, (title, order) in SLICES.items():
        if col not in df:
            continue
        data = df if col == "relation" else base
        t, r = bucket_table(data, col, order, buckets)
        lines += [f"**By {title}**" + ("" if col == "relation" or not spatial_only else " (spatial expressions)") + ":", "", *t, ""]
        rows += r
    return lines, rows


# ----------------------------------------------------------------------------- gallery


def _font(size: int):
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _edge(mask: np.ndarray, width: int) -> np.ndarray:
    m = Image.fromarray(mask.astype(np.uint8) * 255)
    k = 2 * width + 1
    return (np.asarray(m.filter(ImageFilter.MaxFilter(k))) > 0) & ~(np.asarray(m.filter(ImageFilter.MinFilter(k))) > 0)


def render_tile(image: Image.Image, gt: np.ndarray, pred: np.ndarray, others: list[np.ndarray], caption: str, info: str,
                 others_color: tuple[int, int, int] = (255, 220, 0)) -> Image.Image:
    """GT green outline, prediction red fill + outline, `others` thin outlines (default yellow)."""
    scale = GALLERY_SIDE / max(image.size)
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    small = lambda m: np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize(size, Image.NEAREST)) > 0
    rgb = np.asarray(image.resize(size, Image.BILINEAR), dtype=np.float32)
    p = small(pred)
    rgb[p] = 0.55 * rgb[p] + 0.45 * np.array([255, 30, 30])
    for o in others:
        rgb[_edge(small(o), 1)] = others_color
    rgb[_edge(p, 1)] = [255, 30, 30]
    rgb[_edge(small(gt), 1)] = [0, 230, 0]
    font = _font(12)
    lines = textwrap.wrap(caption, 44)[:3] + [info]
    tile = Image.new("RGB", (GALLERY_SIDE, size[1] + 16 * len(lines) + 6), "white")
    tile.paste(Image.fromarray(rgb.round().astype(np.uint8)), ((GALLERY_SIDE - size[0]) // 2, 0))
    draw = ImageDraw.Draw(tile)
    for k, line in enumerate(lines):
        draw.text((4, size[1] + 3 + 16 * k), line, fill="black" if k < len(lines) - 1 else (90, 90, 90), font=font)
    return tile


def contact_sheet(tiles: list[Image.Image], title: str, path) -> None:
    cols = GALLERY_COLS
    rows_ = [tiles[i : i + cols] for i in range(0, len(tiles), cols)]
    heights = [max(t.height for t in row) + 6 for row in rows_]
    title_lines = textwrap.wrap(title, 170)
    top = 10 + 20 * len(title_lines)
    sheet = Image.new("RGB", (cols * (GALLERY_SIDE + 6) + 6, top + sum(heights)), (235, 235, 235))
    draw = ImageDraw.Draw(sheet)
    for k, line in enumerate(title_lines):
        draw.text((8, 6 + 20 * k), line, fill="black", font=_font(16))
    for i, row in enumerate(rows_):
        for j, t in enumerate(row):
            sheet.paste(t, (6 + j * (GALLERY_SIDE + 6), top + sum(heights[:i])))
    sheet.save(path, quality=80, optimize=True)


def gallery(rows: pd.DataFrame, mask_col: str, coco: COCO, title: str, path) -> None:
    """Track B: the method's prediction; other COCO instances of the GT category in yellow."""
    tiles = []
    for r in rows.itertuples(index=False):
        h, w = int(r.height), int(r.width)
        image = Image.open(refcoco.image_path(r.file_name)).convert("RGB")
        gt = refcoco.decode_mask(r.segmentation, h, w)
        anns = coco.loadAnns(coco.getAnnIds(imgIds=[int(r.image_id)]))
        others = [coco.annToMask(a).astype(bool) for a in anns if a["category_id"] == r.category_id and a["id"] != r.ann_id]
        pred = unrle(getattr(r, mask_col), h, w)
        info = f"{r.dataset} · {r.relation} · IoU {r.iou:.2f} · {r.sub or r.bucket}"
        tiles.append(render_tile(image, gt, pred, others, f'"{r.sentence}"', info))
    contact_sheet(tiles, title, path)


def lv_picks(run: str) -> dict:
    """(dataset, sent_id) -> index of the argmax-P(true) candidate (ties by logit margin, as in lv_zs_dev)."""
    out = {}
    for rec in read_jsonl(LV_DIR / f"scores_ft-{run}_fp16.jsonl"):
        best = max(rec["scores"], key=lambda s: (s["p_true"], s["margin"]))
        out[(rec["dataset"], int(rec["sent_id"]))] = int(best["k"])
    return out


def gallery_track_a(rows: pd.DataFrame, cands: dict, picks: dict, masks: dict, title: str, path) -> None:
    """Track A: every stored candidate (cyan outline), the selector's pick (red; plain-SAM3 top-1
    fallback when there is no candidate), GT (green)."""
    tiles = []
    for r in rows.itertuples(index=False):
        key = (r.dataset, int(r.sent_id))
        h, w = int(r.height), int(r.width)
        image = Image.open(refcoco.image_path(r.file_name)).convert("RGB")
        gt = refcoco.decode_mask(r.segmentation, h, w)
        c = cands[key]
        cl = c["candidates"]
        cmasks = [unrle(k["rle"]["counts"] if isinstance(k["rle"], dict) else k["rle"], h, w) for k in cl]
        if cl:
            pred, what = cmasks[picks[key]], f"{len(cl)} cand (best {max(k['iou'] for k in cl):.2f})"
        else:
            pred, what = unrle(masks[key]["sam3_top1"]["rle"], h, w), "0 cand → SAM3 top-1"
        info = f"{r.dataset} · {r.relation[:3]} · IoU {r.iou:.2f} · {what}"
        tiles.append(render_tile(image, gt, pred, cmasks, f'"{r.sentence}" → target "{c["target"]}"', info, others_color=(0, 200, 255)))
    contact_sheet(tiles, title, path)


# ----------------------------------------------------------------------------- analyze


def track_b_frame(dev: pd.DataFrame, masks: dict, coco: COCO) -> pd.DataFrame:
    """One row per (expression, view) with IoU, failure flag, bucket, sub-bucket, mask RLE."""
    out = []
    for image_id, rows in dev.groupby("image_id"):
        inst = None
        for r in rows.itertuples(index=False):
            m = masks[(r.dataset, int(r.sent_id))]
            h, w = m["height"], m["width"]
            for view, key in (("sam3-top1", "sam3_top1"), ("sam3-thr", "sam3_thr"), ("final", "final")):
                rec = m[key]
                fail = rec["iou"] < FAIL_IOU
                bucket = sub = ""
                if fail:
                    if inst is None:
                        inst = ImageInstances(coco, int(image_id))
                    bucket, sub = track_b_bucket(unrle(rec["rle"], h, w), inst, int(r.ann_id), int(r.category_id))
                out.append({"dataset": r.dataset, "sent_id": int(r.sent_id), "view": view, "iou": rec["iou"], "fail": fail,
                            "bucket": bucket, "sub": sub, "rle": rec["rle"], "route": rec.get("route", "sam3")})
    return pd.DataFrame(out)


def consistency(dev: pd.DataFrame, tb: pd.DataFrame) -> dict:
    """Dumped masks vs the stored per-expression records (baseline_dev, final_select)."""
    out = {}
    for view, col in (("sam3-top1", "iou_top"), ("final", "final_record_iou")):
        x = tb[tb["view"] == view].merge(dev[["dataset", "sent_id", col]], on=["dataset", "sent_id"])
        d = (x["iou"] - x[col]).abs()
        out[view] = {"n": len(x), "max |Δ IoU| vs record": float(d.max()), "share |Δ| > 0.01": float((d > 0.01).mean()),
                     "pass/fail flips": int(((x["iou"] >= FAIL_IOU) != (x[col] >= FAIL_IOU)).sum()),
                     "gIoU dump / record": [float(x["iou"].mean()), float(x[col].mean())]}
    return out


def candidate_landing(inst: ImageInstances, cands: list[dict], h: int, w: int, ref_id: int, ref_cat: int) -> list[tuple[bool, bool]]:
    """Per candidate mask: (lands on the referent, lands on another instance of its category)."""
    ri = inst.ids.index(ref_id)
    same = np.flatnonzero((inst.cats == ref_cat) & (np.arange(len(inst.ids)) != ri))
    out = []
    for k in cands:
        counts = k["rle"]["counts"] if isinstance(k["rle"], dict) else k["rle"]
        cov, prec, iou = inst.overlap(unrle(counts, h, w))
        on = lands(cov, prec)
        out.append((bool(on[ri] or (iou[ri] >= PARTIAL_IOU and iou[ri] >= iou.max())), bool(on[same].any())))
    return out


def track_a_frame(dev: pd.DataFrame, coco: COCO, gold: pd.DataFrame, cands: dict, ft_picks: dict) -> tuple[pd.DataFrame, dict]:
    """`cands`: lv_candidates records by (dataset, sent_id); `ft_picks`: LV-ft's pick per expression."""
    ft = pd.DataFrame(load_results(f"lv_ft_dev_{LV_FT_RUN}.json")["records"])
    zs = pd.DataFrame(load_results("lv_zs_dev.json")["records"])[["dataset", "sent_id", "lv_pick"]]
    ru = pd.DataFrame(load_results("rules_dev.json")["records"])[["dataset", "sent_id", "resolved"]]
    df = ft.merge(zs, on=["dataset", "sent_id"], validate="one_to_one").merge(ru, on=["dataset", "sent_id"], validate="one_to_one")
    df = df.merge(dev[["dataset", "sent_id", "ann_id", "category_id", "image_id", "num_same_category", "gt_frac", "n_words"]],
                  on=["dataset", "sent_id"], validate="one_to_one")
    gold_bad = {(d, s) for d, s, ok in zip(gold["dataset"], gold["sent_id"], gold["parse_ok"]) if not ok}
    gold_keys = set(zip(gold["dataset"], gold["sent_id"]))
    out, stats = [], {"rules pick matched by IoU": 0, "rules pick not in candidate set": 0}
    for image_id, rows in df.groupby("image_id"):
        inst = None
        for r in rows.to_dict("records"):
            key = (r["dataset"], int(r["sent_id"]))
            c = cands[key]
            cl = c["candidates"]
            land = []  # per candidate: (lands on the referent, lands on another same-category instance)
            if cl and any(float(r[sel][0]) < FAIL_IOU for sel in SELECTORS):
                if inst is None:
                    inst = ImageInstances(coco, int(image_id))
                land = candidate_landing(inst, cl, int(c["height"]), int(c["width"]), int(r["ann_id"]), int(r["category_id"]))

            for sel in SELECTORS:
                iou = float(r[sel][0])
                row = {"dataset": key[0], "sent_id": key[1], "selector": sel, "iou": iou, "fail": iou < FAIL_IOU, "bucket": "", "sub": ""}
                out.append(row)
                if not row["fail"]:
                    continue
                # the candidate the selector picked (None = no pick, plain SAM3 fallback)
                pick = None
                if cl:
                    nearest = min(range(len(cl)), key=lambda k: abs(cl[k]["iou"] - iou))
                    if sel == "top-score":
                        pick = 0
                    elif sel == "LV-zs":
                        pick = int(r["lv_pick"])
                    elif sel == "LV-ft":
                        pick = ft_picks[key]
                        assert abs(cl[pick]["iou"] - iou) < 1e-6, f"LV-ft pick of {key} does not match its record"
                    elif sel == "rules" and r["resolved"]:
                        matched = abs(cl[nearest]["iou"] - iou) < 1e-3
                        pick = nearest if matched else "outside"
                        stats["rules pick matched by IoU" if matched else "rules pick not in candidate set"] += 1
                if key in gold_bad:
                    bucket, sub = "parser", ""
                elif not r["recall"]:
                    if not cl:
                        bucket, sub = "candidate recall", "no candidates"
                    elif any(a for a, _ in land):
                        bucket, sub = "candidate recall", "referent among candidates, best IoU < 0.5"
                    else:
                        bucket, sub = "candidate recall", "referent not among candidates"
                elif pick is None:
                    bucket, sub = "selection", "rule unresolved -> SAM3 fallback" if sel == "rules" else "no pick -> SAM3 fallback"
                elif pick == "outside":
                    bucket, sub = "selection", "rule pick outside the stored candidate set"
                elif land[pick][0]:
                    bucket, sub = "mask quality", ""
                else:
                    bucket, sub = "selection", "picked another same-category instance" if land[pick][1] else "picked another object"
                row.update(bucket=bucket, sub=sub)
    ta = pd.DataFrame(out).merge(df[["dataset", "sent_id", "relation", "num_same_category", "gt_frac", "n_words", "n_candidates"]],
                                 on=["dataset", "sent_id"], validate="many_to_one")
    ta["gold"] = [(d, s) in gold_keys for d, s in zip(ta["dataset"], ta["sent_id"])]
    return ta, stats


def near_track_a(dev: pd.DataFrame, tb: pd.DataFrame, gold: pd.DataFrame) -> pd.DataFrame:
    """`final`'s NEAR-routed relative expressions (rules over SAM3-Sp candidates), Track A buckets."""
    fs = pd.DataFrame(read_jsonl(ML_ROOT / "runs/final_select/records.jsonl"))
    fs = fs[fs["near"]].rename(columns={"lv-target:recall": "sp_recall", "lv-target:n_cands": "sp_n_cands"})
    x = tb[tb["view"] == "final"].merge(fs[["dataset", "sent_id", "sp_recall", "sp_n_cands"]], on=["dataset", "sent_id"], validate="one_to_one")
    gold_bad = {(d, s) for d, s, ok in zip(gold["dataset"], gold["sent_id"], gold["parse_ok"]) if not ok}
    buckets, subs = [], []
    for r in x.itertuples(index=False):
        if not r.fail:
            b, s = "", ""
        elif (r.dataset, r.sent_id) in gold_bad:
            b, s = "parser", ""
        elif not r.sp_recall:
            b, s = "candidate recall", "no candidates" if r.sp_n_cands == 0 else "no candidate IoU ≥ 0.5"
        elif r.route != "rules":
            b, s = "selection", "rule unresolved -> SAM3-Sp fallback"
        elif r.bucket == "mask quality":
            b, s = "mask quality", ""
        else:
            b, s = "selection", f"rule picked: {r.bucket}"
        buckets.append(b)
        subs.append(s)
    x = x.assign(bucket=buckets, sub=subs, n_candidates=x["sp_n_cands"].astype(int))
    return x.merge(dev[["dataset", "sent_id", "relation", "num_same_category", "gt_frac", "n_words"]], on=["dataset", "sent_id"])


def agent_noise(dev: pd.DataFrame, tb: pd.DataFrame, coco: COCO) -> tuple[list[str], dict]:
    """SAM3 Agent (dev225) vs GT: teacher precision, Track B buckets of its failures, overlap with
    the failures of plain SAM3 and `final` on the same expressions."""
    recs = pd.DataFrame(load_results("agent_dev_dev225.json")["records"])
    recs["sent_id"] = recs["sent_id"].astype(int)
    recs = recs.merge(dev[["dataset", "sent_id", "image_id", "ann_id", "category_id", "height", "width"]], on=["dataset", "sent_id"], validate="one_to_one")
    rows = []
    for r in recs.itertuples(index=False):
        b = s = ""
        if r.iou < FAIL_IOU:
            if r.status != "ok":
                b, s = "agent error", "malformed MLLM output (no prediction)"
            else:
                final = json.loads((ML_ROOT / "agent_runs/dev225" / r.dataset / str(r.sent_id) / "final.json").read_text())
                h, w = int(final["orig_img_h"]), int(final["orig_img_w"])
                pred = np.zeros((h, w), bool)
                for c in final["pred_masks"]:
                    pred |= unrle(c, h, w)
                b, s = track_b_bucket(pred, ImageInstances(coco, int(r.image_id)), int(r.ann_id), int(r.category_id))
        rows.append({"dataset": r.dataset, "sent_id": r.sent_id, "relation": r.relation, "agent_iou": r.iou, "agent_bucket": b, "agent_sub": s})
    a = pd.DataFrame(rows)
    for view in ("sam3-top1", "final"):
        v = tb[tb["view"] == view][["dataset", "sent_id", "iou"]].rename(columns={"iou": f"{view} iou"})
        a = a.merge(v, on=["dataset", "sent_id"])
    ok = a["agent_iou"] >= FAIL_IOU
    lines = [f"Teacher precision (Agent IoU ≥ 0.5 vs GT): {ok.mean():.3f} (n = {len(a)}); teacher noise = {int((~ok).sum())} expressions.", "",
             "| relation | n | teacher precision | noise: agent error | over-selection | wrong instance | miss | mask quality |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for rel in ("absolute", "ordinal", "relative", "all"):
        g = a if rel == "all" else a[a["relation"] == rel]
        c = g["agent_bucket"].value_counts()
        lines.append(f"| {rel} | {len(g)} | {(g['agent_iou'] >= FAIL_IOU).mean():.3f} | " +
                     " | ".join(str(int(c.get(b, 0))) for b in ("agent error",) + TRACK_B) + " |")
    lines += ["", "Agent correctness × method correctness on the same 225 expressions (IoU ≥ 0.5):", "",
              "| | Agent correct | Agent wrong (teacher noise) |", "|---|---:|---:|"]
    js = {"teacher precision": float(ok.mean()), "n": len(a), "buckets": a["agent_bucket"].value_counts().to_dict()}
    for view in ("sam3-top1", "final"):
        m = a[f"{view} iou"] >= FAIL_IOU
        for state, mm in (("correct", m), ("wrong", ~m)):
            lines.append(f"| {view} {state} | {int((ok & mm).sum())} | {int((~ok & mm).sum())} |")
        js[view] = {"both wrong": int((~ok & ~m).sum()), "method wrong": int((~m).sum())}
    lines += ["", f"Of `final`'s {js['final']['method wrong']} failures here, {js['final']['both wrong']} are also Agent failures; "
              "none can be teacher noise in the bucket sense, because SAM3-Sp and LV-ft train on GT only (Agent labels were never used)."]
    return lines, js


def keep_observations(path, text: str) -> str:
    old = path.read_text() if path.exists() else ""
    tail = old.split(OBSERVATIONS, 1)[1] if OBSERVATIONS in old else "\n"
    return text.rstrip() + "\n\n" + OBSERVATIONS + tail


def analyze() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev = dev_frame()
    masks = {(m["dataset"], m["sent_id"]): m for m in read_jsonl(MASKS)}
    missing = [k for k in zip(dev["dataset"], dev["sent_id"]) if k not in masks]
    if missing:
        raise SystemExit(f"{len(missing)} expressions missing from {MASKS}; run `dump` first (resumable)")
    dev["gt_frac"] = [float(refcoco.decode_mask(s, h, w).mean()) for s, h, w in zip(dev["segmentation"], dev["height"], dev["width"])]
    coco = COCO(str(DATA_ROOT / "coco/annotations/instances_train2014.json"))
    gold = parser_gold()

    tb = track_b_frame(dev, masks, coco)
    meta_cols = ["dataset", "sent_id", "relation", "num_same_category", "gt_frac", "n_words", "image_id", "file_name", "height",
                 "width", "sentence", "segmentation", "ann_id", "category_id", "top1_bucket", "thresholded_bucket", "near", "anchor_kind"]
    tbm = add_slices(tb.merge(dev[meta_cols], on=["dataset", "sent_id"], validate="many_to_one"))
    cons = consistency(dev, tb)
    js = {"config": {"fail_iou": FAIL_IOU, "cover": COVER, "partial_iou": PARTIAL_IOU, "masks": str(MASKS),
                     "expressions": len(dev), "spatial": int((dev["relation"] != "non-spatial").sum())},
          "consistency": cons, "track_b": {}, "track_a": {}}

    # -- Track B: plain SAM3 (two views) and final
    rng = np.random.default_rng(SEED)
    galleries = {}
    for stem in ("plain_sam3", "final"):
        lines = [f"# §5.2 failure attribution on dev — {'plain SAM3' if stem == 'plain_sam3' else '`final`'} (Track B buckets)", "",
                 "Generated by `spatial_sam3.experiments.diagnose analyze` from the masks of `diagnose dump` "
                 f"(`{MASKS}`). Failure = IoU < {FAIL_IOU} vs GT (prediction = union of the returned masks). Buckets in pipeline "
                 "order (module docstring): miss (nothing returned) → over-selection (referent and ≥ 1 other same-category "
                 f"instance each ≥ {COVER:.0%} covered) → wrong instance (lands on another same-category instance, not on the referent) "
                 "→ mask quality (on the referent, IoU < 0.5) → miss (referent not detected). Teacher noise = 0 for every "
                 "deployed model (trained on GT only; see the Agent section of `track_a.md`). Shares are of the failures in the row.", ""]
        for view in [v for v, (_, s) in VIEWS.items() if s == stem]:
            d = tbm[tbm["view"] == view]
            spatial = d[d["relation"] != "non-spatial"]
            t_all, r_all = bucket_table(spatial, None, [], TRACK_B)
            sl, r_sl = slice_section(d, TRACK_B)
            lines += [f"## {VIEWS[view][0]}", "", f"Spatial dev expressions (n = {len(spatial)}), gIoU {spatial['iou'].mean():.3f}:", "",
                      *t_all, "", "Sub-buckets (spatial):", "", *sub_table(spatial, TRACK_B), "", *sl]
            t_anchor, r_anchor = bucket_table(d[d["relation"] == "relative"], "anchor_kind", ANCHOR_KINDS, TRACK_B)
            lines += ["**By anchor phrase** (relative expressions; parser anchor vs target phrase, a proxy for a same-category anchor):", "",
                      *t_anchor, ""]
            r_sl += r_anchor
            if view == "final":
                t_route, _ = bucket_table(spatial.assign(route_s=spatial["route"]), "route_s", ["sam3", "rules"], TRACK_B)
                lines += ["**By route** (`rules` = NEAR relative expression resolved by the geometry rule; `sam3` = SAM3-Sp top-1):", "", *t_route, ""]
            if view == "sam3-top1":
                x = spatial[spatial["fail"]]
                ct = pd.crosstab(x["top1_bucket"], x["bucket"])
                lines += ["Check against `baseline_dev.json`'s top-1 buckets (rows; on-GPU instance matching at IoU ≥ 0.5) for the same failures:", "",
                          "| baseline_dev top-1 bucket | " + " | ".join(ct.columns) + " |", "|---|" + "---:|" * len(ct.columns)]
                lines += [f"| {i} | " + " | ".join(str(int(v)) for v in row) + " |" for i, row in ct.iterrows()] + [""]
            js["track_b"][view] = {"gIoU spatial": float(spatial["iou"].mean()), "all": r_all, "slices": r_sl,
                                   "sub": spatial[spatial["fail"]].groupby(["bucket", "sub"]).size().reset_index().values.tolist()}
        # gallery of the largest bucket (top-1 view for plain SAM3)
        view = "final" if stem == "final" else "sam3-top1"
        d = tbm[(tbm["view"] == view) & tbm["fail"] & (tbm["relation"] != "non-spatial")]
        largest = d["bucket"].value_counts().idxmax()
        pool = d[d["bucket"] == largest]
        pick = pool.iloc[np.sort(rng.choice(len(pool), size=min(GALLERY_N, len(pool)), replace=False))]
        name = f"gallery_{stem}_{largest.replace(' ', '_')}.jpg"
        gallery(pick, "rle", coco, f"{VIEWS[view][0]} — largest bucket: {largest} ({len(pool)} of {len(d)} spatial failures); "
                f"{len(pick)} random (seed {SEED}). Green = GT, red = prediction, yellow = other instances of the GT category.", OUT_DIR / name)
        galleries[stem] = {"bucket": largest, "file": name, "n_bucket": len(pool), "items": pick[["dataset", "sent_id"]].values.tolist()}
        lines += ["## Gallery (§5.2 step 3)", "",
                  (f"Largest bucket of {VIEWS[view][0]}: **{largest}** ({len(pool)} of {len(d)} spatial failures). "
                   f"`{name}`: {len(pick)} random members (seed {SEED}); green = GT outline, red = prediction, yellow = other COCO "
                   "instances of the GT category."), "", f"![gallery]({name})", "",
                  "Consistency of the dumped masks with the stored records: " +
                  "; ".join(f"{v}: max |Δ IoU| {c['max |Δ IoU| vs record']:.4f}, pass/fail flips {c['pass/fail flips']}, "
                            f"gIoU {c['gIoU dump / record'][0]:.4f} vs {c['gIoU dump / record'][1]:.4f}"
                            for v, c in cons.items() if VIEWS[v][1] == stem) + "."]
        path = OUT_DIR / f"{stem}.md"
        path.write_text(keep_observations(path, "\n".join(lines)))
    js["galleries"] = galleries

    # -- Track A selectors
    cands = {(c["dataset"], int(c["sent_id"])): c for c in read_jsonl(LV_DIR / "candidates.jsonl")}
    ft_picks = lv_picks(LV_FT_RUN)
    ta, ta_stats = track_a_frame(dev, coco, gold, cands, ft_picks)
    ta = add_slices(ta)
    na = add_slices(near_track_a(dev, tb, gold))
    lines = ["# §5.2 failure attribution on dev — Track A selectors", "",
             "Generated by `spatial_sam3.experiments.diagnose analyze`. Candidates: plain-SAM3 queries for the parsed target phrase "
             f"(`{LV_DIR / 'candidates.jsonl'}`; score ≥ 0.3, dedup at box IoU 0.7, ≤ 20) on the 4,217 `lv_candidates` dev expressions "
             "(all ordinal + relative, 1,000 absolute). Buckets in pipeline order: parser (wrong parse on the hand-checked "
             "`data/parser_gold.csv` rows only) → candidate recall (no candidate IoU ≥ 0.5) → selection (a correct candidate exists; "
             "the pick is not on the referent, or no pick → SAM3 fallback) → threshold (0 by construction: every selector is an "
             "argmax without score cutoff) → mask quality (pick on the referent, IoU < 0.5). Shares are of the failures in the row.", "",
             f"Parser on the hand-checked subset: {int(gold['parse_ok'].sum())} / {len(gold)} correct "
             f"(target {gold['target_ok'].mean():.3f}, relation {gold['relation_ok'].mean():.3f}, anchor {gold['anchor_ok'].mean():.3f}).", ""]
    lines += ["## Overall (4,217 expressions)", "", "| selector | gIoU | " + " | ".join(f"{b}" for b in TRACK_A) + " | fail |",
              "|---|---:|" + "---:|" * (len(TRACK_A) + 1)]
    for sel in SELECTORS:
        d = ta[ta["selector"] == sel]
        f = d[d["fail"]]
        lines.append(f"| {sel} | {d['iou'].mean():.3f} | " + " | ".join(f"{int((f['bucket'] == b).sum())} ({(f['bucket'] == b).mean():.0%})" for b in TRACK_A)
                     + f" | {len(f)} |")
        js["track_a"][sel] = {"gIoU": float(d["iou"].mean()), "fail": len(f), **{b: int((f["bucket"] == b).sum()) for b in TRACK_A}}
    lines += ["", f"Rules picks located in the candidate set by IoU: {ta_stats['rules pick matched by IoU']}; "
              f"outside it (rules_dev grounded separately): {ta_stats['rules pick not in candidate set']}.", ""]
    for sel in SELECTORS:
        d = ta[ta["selector"] == sel]
        g = d[d["gold"]]
        sl, r_sl = slice_section(d, TRACK_A)
        lines += [f"## {sel}", "", "Sub-buckets:", "", *sub_table(d, TRACK_A), "",
                  f"Hand-checked subset: {len(g)} rows, {int(g['fail'].sum())} failures, {int((g['bucket'] == 'parser').sum())} attributed to the parser.", "",
                  *sl]
        js["track_a"][sel]["slices"] = r_sl
    # gallery: largest bucket of LV-ft, the Track A selector of the M4 hybrid (`lvft-ordrel`)
    d = ta[(ta["selector"] == "LV-ft") & ta["fail"]]
    largest = d["bucket"].value_counts().idxmax()
    pool = d[d["bucket"] == largest].merge(dev[["dataset", "sent_id", "file_name", "height", "width", "segmentation", "sentence"]],
                                           on=["dataset", "sent_id"], validate="one_to_one")
    pick = pool.iloc[np.sort(np.random.default_rng(SEED).choice(len(pool), size=min(GALLERY_N, len(pool)), replace=False))]
    name = f"gallery_trackA_lvft_{largest.replace(' ', '_')}.jpg"
    gallery_track_a(pick, cands, ft_picks, masks,
                    f"LV-ft over plain-SAM3 target-phrase candidates — largest bucket: {largest} ({len(pool)} of {len(d)} failures); "
                    f"{len(pick)} random (seed {SEED}). Green = GT, cyan = every candidate, red = LV-ft's pick (plain SAM3 top-1 "
                    "fallback when there is no candidate); caption: expression → parsed target phrase.", OUT_DIR / name)
    js["galleries"]["track_a LV-ft"] = {"bucket": largest, "file": name, "n_bucket": len(pool),
                                        "items": pick[["dataset", "sent_id"]].values.tolist(),
                                        "sub": pick["sub"].value_counts().to_dict()}
    lines += ["## Gallery (§5.2 step 3)", "",
              (f"Largest bucket of LV-ft: **{largest}** ({len(pool)} of {len(d)} failures). `{name}`: {len(pick)} random members "
               f"(seed {SEED}; sub-buckets {pick['sub'].value_counts().to_dict()}); green = GT outline, cyan = every stored candidate, "
               "red = LV-ft's pick (plain SAM3 top-1 fallback when there is no candidate)."), "", f"![gallery]({name})", ""]
    d = na[na["relation"] == "relative"]
    t, r_near = bucket_table(d, None, [], TRACK_A)
    lines += ["## `final`: NEAR-routed relative expressions (rules over SAM3-Sp candidates)", "",
              f"{len(d)} relative dev expressions with a NEAR relation phrase; candidates = SAM3-Sp target-phrase queries "
              "(`final_select` records, `lv-target:recall`); pick bucket from the dumped `final` mask.", "", *t, "",
              *sub_table(d, TRACK_A), ""]
    t_c, r_c = bucket_table(d, "cand_bin", SLICES["cand_bin"][1], TRACK_A)
    lines += ["**By number of SAM3-Sp candidates** (`lv-target:n_cands`):", "", *t_c, ""]
    js["track_a"]["final NEAR"] = r_near + r_c
    agent_lines, js["teacher_noise"] = agent_noise(dev, tb, coco)
    lines += ["## Teacher noise: SAM3 Agent (dev225) vs GT", "", *agent_lines, ""]
    path = OUT_DIR / "track_a.md"
    path.write_text(keep_observations(path, "\n".join(lines)))

    keep = ["dataset", "sent_id", "view", "iou", "bucket", "sub"]
    rows = pd.concat([tbm[tbm["fail"]][keep],
                      ta[ta["fail"]].rename(columns={"selector": "view"})[keep],
                      na[na["fail"]].assign(view="final NEAR (Track A)")[keep]])
    rows.to_csv(OUT_DIR / "buckets.csv", index=False, float_format="%.4f")
    (OUT_DIR / "diagnose.json").write_text(json.dumps(js, indent=1, default=str))
    print((OUT_DIR / "final.md").read_text()[:3000])


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--limit", type=int, help="smoke run on N images (separate file)")
    sub.add_parser("analyze")
    args = ap.parse_args()
    dump(args.limit) if args.cmd == "dump" else analyze()


if __name__ == "__main__":
    main()
