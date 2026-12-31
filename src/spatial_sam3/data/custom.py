"""Custom set: assistant-drafted spatial expressions on unused COCO images, verified by the user.

Images: COCO train2014 images used by no RefCOCO/+/g split (data/splits/*_images.txt) and
not in Ref-L4, with image id % 10 == 0 (the template set uses the other unused ids). Ground truth of an
item = the COCO instance mask of its `ann_id`. Only items the user accepted in the review
tool (tools/review/) count; the draft is never evaluated as if it were verified.

Files (format: data/custom/README.md):
  data/custom/annotations.json   COCO subset (images, annotations, categories) of the selected images
  data/custom/draft.json         assistant draft (expressions + target ann_id + confidence)
  data/custom/verified.json      review-tool export, placed here by the user
  tools/review/data/             review-page data (thumbnails + items.js), built by `review-data`

Pipeline (art2):
  CPUS=4 MEM=24G scripts/art2 uv run python -m spatial_sam3.data.custom pool
  CPUS=8 MEM=48G TIME=120 scripts/gpu_slot uv run python -m spatial_sam3.data.custom mine
  CPUS=4 MEM=24G scripts/art2 uv run python -m spatial_sam3.data.custom select --preview-dir DIR
  (draft data/custom/draft.json by looking at the previews)
  CPUS=4 MEM=16G scripts/art2 uv run python -m spatial_sam3.data.custom review-data
  CPUS=8 MEM=48G scripts/gpu_slot uv run python -m spatial_sam3.data.custom check-draft   # selection stats only
  CPUS=2 MEM=8G scripts/art2 uv run python -m spatial_sam3.data.custom status
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

import pandas as pd

from spatial_sam3.data import refcoco, splits
from spatial_sam3.lexicon import LEXICON_PATH, RELATION_TYPES, default_lexicon
from spatial_sam3.paths import COCO_TRAIN2014, DATA_ROOT, DERIVED_DIR, ML_ROOT, REPO_ROOT

COCO_ANNOTATIONS = DATA_ROOT / "coco/annotations/instances_train2014.json"
CUSTOM_DIR = DERIVED_DIR / "custom"
ANNOTATIONS_PATH = CUSTOM_DIR / "annotations.json"
DRAFT_PATH = CUSTOM_DIR / "draft.json"
VERIFIED_PATH = CUSTOM_DIR / "verified.json"
DRAFT_CHECK_PATH = CUSTOM_DIR / "draft_sam3_check.json"
REVIEW_DIR = REPO_ROOT / "tools/review"
REVIEW_DATA_DIR = REVIEW_DIR / "data"
WORK_DIR = ML_ROOT / "custom"
CANDIDATES_PATH = WORK_DIR / "candidates.json"
PROBES_PATH = WORK_DIR / "probes.jsonl"

CUSTOM_MODULUS = 10  # custom set: unused image ids with id % 10 == 0; template set: the rest
MIN_AREA_FRAC = 0.01  # target instances cover >= 1% of the image
MAX_INSTANCES = 6
MAX_SMALL = 2  # extra instances of the category below MIN_AREA_FRAC allowed in a candidate scene
SEP_X, SEP_Y = 0.08, 0.10  # probe GT only when the named instance is separated by this much
FAIL_IOU = 0.5
THUMB_MAX_SIDE = 640
THUMB_QUALITY = 85
REVIEW_STATUSES = ("accepted", "rejected", "pending")
VERIFIED_FORMAT = "spatial_sam3 D2 verified v1"  # written by tools/review/review.js
# COCO category name -> natural noun used in probe prompts
PROMPT_NAMES = {
    "dining table": "table", "potted plant": "plant", "cell phone": "phone", "sports ball": "ball",
    "wine glass": "glass", "hair drier": "hair dryer", "tv": "tv", "teddy bear": "teddy bear",
}


def _load_coco() -> dict:
    with open(COCO_ANNOTATIONS) as f:
        return json.load(f)


def used_image_ids() -> set[int]:
    """Every COCO image of any RefCOCO/+/g split (eval, dev, synth pool = all their images) or Ref-L4."""
    from spatial_sam3.data import refl4

    used = splits.read_split("eval") | splits.read_split("dev") | splits.read_split("synth_pool")
    used |= set(refcoco.load_expressions()["image_id"].astype(int))
    used |= {int(i) for i in refl4.load_expressions()["coco_image_id"].dropna()}
    return used


def is_custom_id(image_id: int) -> bool:
    return image_id % CUSTOM_MODULUS == 0


# ---------------------------------------------------------------- candidate pool (CPU)


def build_pool() -> None:
    """Candidate (image, category) pairs: 2..MAX_INSTANCES non-crowd instances >= 1% of the image,
    no crowd region and at most MAX_SMALL smaller instances of that category (listed, never targets)."""
    coco = _load_coco()
    used = used_image_ids()
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    images = {im["id"]: im for im in coco["images"] if is_custom_id(im["id"]) and im["id"] not in used}
    by_img_cat = defaultdict(list)
    for a in coco["annotations"]:
        if a["image_id"] in images:
            by_img_cat[(a["image_id"], a["category_id"])].append(a)
    out = []
    for (image_id, cat_id), anns in by_img_cat.items():
        im = images[image_id]
        big = [a for a in anns if a["area"] >= MIN_AREA_FRAC * im["width"] * im["height"]]
        if any(a["iscrowd"] for a in anns) or not 2 <= len(big) <= MAX_INSTANCES or len(anns) - len(big) > MAX_SMALL:
            continue
        out.append({
            "image_id": image_id, "file_name": im["file_name"], "width": im["width"], "height": im["height"],
            "category_id": cat_id, "category": cats[cat_id], "n_small": len(anns) - len(big),
            "instances": [{"ann_id": a["id"], "bbox": a["bbox"], "area": a["area"],
                           "segmentation": json.dumps(a["segmentation"])} for a in big],
        })
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    CANDIDATES_PATH.write_text(json.dumps(out))
    n_img = len({c["image_id"] for c in out})
    print(f"custom-set pool: {len(images)} unused images with id % {CUSTOM_MODULUS} == 0; "
          f"{len(out)} (image, category) candidates on {n_img} images -> {CANDIDATES_PATH}")


# ---------------------------------------------------------------- plain-SAM3 probes (GPU)


def probe_prompts(c: dict) -> list[tuple[str, int]]:
    """Simple spatial prompts with an unambiguous geometric referent: (prompt, ann_id)."""
    name = PROMPT_NAMES.get(c["category"], c["category"])
    w, h = c["width"], c["height"]
    inst = c["instances"]
    cx = sorted((a["bbox"][0] + a["bbox"][2] / 2, a["ann_id"]) for a in inst)
    cy = sorted((a["bbox"][1] + a["bbox"][3] / 2, a["ann_id"]) for a in inst)
    out = []
    if cx[1][0] - cx[0][0] >= SEP_X * w:
        out.append((f"the {name} on the left", cx[0][1]))
    if cx[-1][0] - cx[-2][0] >= SEP_X * w:
        out.append((f"the {name} on the right", cx[-1][1]))
    if len(cx) >= 3 and min(cx[1][0] - cx[0][0], cx[2][0] - cx[1][0]) >= SEP_X * w:
        out.append((f"the second {name} from the left", cx[1][1]))
    if cy[1][0] - cy[0][0] >= SEP_Y * h:
        out.append((f"the {name} at the top", cy[0][1]))
    if cy[-1][0] - cy[-2][0] >= SEP_Y * h:
        out.append((f"the {name} at the bottom", cy[-1][1]))
    return out


def _score(pred_mask, gts: dict, target: int) -> dict:
    """IoU with the target and the failure kind of a top-1 SAM3 mask (wrong instance / both / miss)."""
    ious, covers = {}, {}
    for ann_id, gt in gts.items():
        inter = int((pred_mask & gt).sum())
        union = int((pred_mask | gt).sum())
        ious[ann_id] = inter / union if union else 0.0
        covers[ann_id] = inter / max(int(gt.sum()), 1)
    iou = ious[target]
    if iou >= FAIL_IOU:
        kind = "ok"
    elif sum(v >= 0.5 for v in covers.values()) >= 2:
        kind = "both"
    elif max(ious.values()) >= FAIL_IOU:
        kind = "wrong"
    else:
        kind = "miss"
    return {"iou": round(iou, 4), "kind": kind, "chosen": max(ious, key=ious.get)}


def mine() -> None:
    """Plain SAM3 (top-1) on the probe prompts of every candidate; resumable."""
    import torch
    from PIL import Image

    from spatial_sam3 import methods

    cands = json.loads(CANDIDATES_PATH.read_text())
    done = set()
    if PROBES_PATH.exists():
        done = {(r["image_id"], r["category_id"]) for r in map(json.loads, PROBES_PATH.read_text().splitlines())}
    todo = [c for c in cands if (c["image_id"], c["category_id"]) not in done and probe_prompts(c)]
    print(f"{len(cands)} candidates, {len(done)} done, {len(todo)} to probe", flush=True)
    method = methods.build("sam3")
    with open(PROBES_PATH, "a") as f:
        for k, c in enumerate(todo):
            prompts = probe_prompts(c)
            image = Image.open(COCO_TRAIN2014 / c["file_name"]).convert("RGB")
            preds = method.predict_batch(image, [p for p, _ in prompts])
            dev = preds[0].masks.device
            gts = {a["ann_id"]: torch.as_tensor(refcoco.decode_mask(a["segmentation"], c["height"], c["width"]),
                                                device=dev) for a in c["instances"]}
            probes = []
            for (prompt, target), pred in zip(prompts, preds):
                probes.append({"prompt": prompt, "target": target, "score": round(float(pred.scores[0]), 4),
                               **_score(pred.union(), gts, target)})
            f.write(json.dumps({"image_id": c["image_id"], "category_id": c["category_id"], "probes": probes}) + "\n")
            f.flush()
            if k % 200 == 0:
                print(f"  {k}/{len(todo)}", flush=True)


# ---------------------------------------------------------------- selection + drafting previews (CPU)


def _font(size: int):
    from PIL import ImageFont

    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


PALETTE = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 240, 240),
           (240, 50, 230), (210, 245, 60)]


def _polygons(segmentation) -> list[list[float]]:
    seg = json.loads(segmentation) if isinstance(segmentation, str) else segmentation
    return seg if isinstance(seg, list) else []


def render_preview(im: dict, anns: list[dict], target_cat: int, cats: dict[int, str], path: Path) -> list[str]:
    """Drafting aid: target-category instances outlined in colour with labels #0.. (left to right)."""
    from PIL import Image, ImageDraw

    image = Image.open(COCO_TRAIN2014 / im["file_name"]).convert("RGB")
    scale = 900 / max(image.size)
    image = image.resize((round(image.width * scale), round(image.height * scale)))
    draw = ImageDraw.Draw(image)
    font = _font(22)
    targets = sorted((a for a in anns if a["category_id"] == target_cat), key=lambda a: a["bbox"][0] + a["bbox"][2] / 2)
    facts = []
    for k, a in enumerate(targets):
        color = PALETTE[k % len(PALETTE)]
        for poly in _polygons(a["segmentation"]):
            pts = [(x * scale, y * scale) for x, y in zip(poly[::2], poly[1::2])]
            draw.line(pts + pts[:1], fill=color, width=3)
        x, y, w, h = a["bbox"]
        lx, ly = (x + w / 2) * scale, (y + h / 2) * scale
        draw.rectangle([lx - 18, ly - 14, lx + 18, ly + 14], fill=color)
        draw.text((lx - 12, ly - 13), f"{k}", fill=(255, 255, 255), font=font)
        facts.append(f"  #{k} ann {a['id']}: center ({(x + w / 2) / im['width']:.2f}, {(y + h / 2) / im['height']:.2f}) "
                     f"box x {x / im['width']:.2f}-{(x + w) / im['width']:.2f} y {y / im['height']:.2f}-{(y + h) / im['height']:.2f} "
                     f"area {100 * a['area'] / (im['width'] * im['height']):.1f}%")
    image.save(path, quality=88)
    others = Counter(cats[a["category_id"]] for a in anns if a["category_id"] != target_cat and not a["iscrowd"]
                     and a["area"] >= 0.002 * im["width"] * im["height"])
    facts.append("  other objects: " + ", ".join(f"{n} x{c}" for n, c in others.most_common()))
    return facts


def select(n_images: int, preview_dir: Path | None, seed: int = 0) -> None:
    """Pick images where plain SAM3 fails the probes (prefer 2-5 instances, varied categories);
    write data/custom/annotations.json and, optionally, drafting previews + facts."""
    cands = {(c["image_id"], c["category_id"]): c for c in json.loads(CANDIDATES_PATH.read_text())}
    rows = []
    for r in map(json.loads, PROBES_PATH.read_text().splitlines()):
        c = cands[(r["image_id"], r["category_id"])]
        fails = sum(p["kind"] != "ok" for p in r["probes"])
        rows.append({"image_id": r["image_id"], "category_id": r["category_id"], "category": c["category"],
                     "n": len(c["instances"]), "probes": len(r["probes"]), "fails": fails,
                     "frac": fails / len(r["probes"]), "kinds": Counter(p["kind"] for p in r["probes"])})
    df = pd.DataFrame(rows)
    print(f"probed {len(df)} candidates on {df['image_id'].nunique()} images; "
          f"with >= 1 failed probe: {(df['fails'] > 0).sum()}; probe failure rate {df['fails'].sum() / df['probes'].sum():.3f}")
    rng = random.Random(seed)
    df["tie"] = [rng.random() for _ in range(len(df))]
    df["pref_n"] = df["n"].between(2, 5)
    df = df[df["fails"] > 0].sort_values(["pref_n", "fails", "frac", "tie"], ascending=[False, False, False, True])
    cap = {"person": max(12, n_images // 5)}
    chosen, per_cat, seen = [], Counter(), set()
    for r in df.itertuples():
        if r.image_id in seen or per_cat[r.category] >= cap.get(r.category, 5):
            continue
        chosen.append(r)
        seen.add(r.image_id)
        per_cat[r.category] += 1
        if len(chosen) == n_images:
            break
    print(f"selected {len(chosen)} images; categories: {dict(per_cat.most_common())}")
    coco = _load_coco()
    ids = {r.image_id for r in chosen}
    subset = {
        "info": {"description": "COCO train2014 instances of the custom-set images (unused by "
                                "RefCOCO/+/g and Ref-L4, image id % 10 == 0)", "source": "instances_train2014.json"},
        "images": [im for im in coco["images"] if im["id"] in ids],
        "annotations": [a for a in coco["annotations"] if a["image_id"] in ids],
        "categories": coco["categories"],
        "selection": [{"image_id": int(r.image_id), "category_id": int(r.category_id), "n_instances": int(r.n),
                       "probes": int(r.probes), "probe_failures": int(r.fails), "kinds": dict(r.kinds)} for r in chosen],
    }
    CUSTOM_DIR.mkdir(parents=True, exist_ok=True)
    ANNOTATIONS_PATH.write_text(json.dumps(subset))
    print(f"-> {ANNOTATIONS_PATH} ({len(subset['annotations'])} annotations)")
    if preview_dir is None:
        return
    preview_dir.mkdir(parents=True, exist_ok=True)
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    images = {im["id"]: im for im in subset["images"]}
    anns = defaultdict(list)
    for a in subset["annotations"]:
        anns[a["image_id"]].append(a)
    probes = {(r["image_id"], r["category_id"]): r["probes"] for r in map(json.loads, PROBES_PATH.read_text().splitlines())}
    lines = []
    for r in chosen:
        im = images[r.image_id]
        facts = render_preview(im, anns[r.image_id], r.category_id, cats, preview_dir / f"{r.image_id}.jpg")
        lines.append(f"image {r.image_id} ({im['width']}x{im['height']}) target category '{r.category}' x{r.n}")
        lines += facts
        for p in probes[(r.image_id, r.category_id)]:
            lines.append(f"  probe '{p['prompt']}' -> {p['kind']} (IoU {p['iou']:.2f}, target ann {p['target']}, chose ann {p['chosen']})")
        lines.append("")
    (preview_dir / "facts.txt").write_text("\n".join(lines))
    print(f"previews -> {preview_dir}")


# ---------------------------------------------------------------- annotations, draft, review data


@cache
def load_annotations() -> dict:
    return json.loads(ANNOTATIONS_PATH.read_text())


def _ann_index() -> tuple[dict[int, dict], dict[int, dict], dict[int, str]]:
    sub = load_annotations()
    return ({im["id"]: im for im in sub["images"]}, {a["id"]: a for a in sub["annotations"]},
            {c["id"]: c["name"] for c in sub["categories"]})


def validate_items(doc: dict, require_reviewed: bool) -> list[dict]:
    """Structural checks shared by draft.json and verified.json; returns the item list."""
    images, anns, _ = _ann_index()
    items = doc["items"]
    ids = [it["item_id"] for it in items]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate item_id")
    for it in items:
        if not isinstance(it["item_id"], int) or it["item_id"] // 100 != it["image_id"]:
            raise ValueError(f"item_id {it['item_id']!r} must be the int image_id * 100 + k")
        if it["image_id"] not in images or not is_custom_id(it["image_id"]):
            raise ValueError(f"item {it['item_id']}: image {it['image_id']} is not a custom-set image")
        a = anns.get(it["ann_id"])
        if a is None or a["image_id"] != it["image_id"] or a["iscrowd"]:
            raise ValueError(f"item {it['item_id']}: ann {it['ann_id']} is not a non-crowd instance of image {it['image_id']}")
        if not it["sentence"].strip():
            raise ValueError(f"item {it['item_id']}: empty sentence")
        if require_reviewed and it.get("status") not in REVIEW_STATUSES:
            raise ValueError(f"item {it['item_id']}: status {it.get('status')!r} not in {REVIEW_STATUSES}")
    return items


class NotVerifiedError(RuntimeError):
    pass


def load_expressions() -> pd.DataFrame:
    """Accepted, lexicon-spatial items of data/custom/verified.json as benchmark rows.

    Refuses (NotVerifiedError) when the user has not exported a complete review: the draft
    labels are never used as ground truth."""
    if not VERIFIED_PATH.exists():
        raise NotVerifiedError(
            f"custom set is not verified: {VERIFIED_PATH.relative_to(REPO_ROOT)} does not exist. Review the draft in "
            "tools/review/index.html and save its export there (data/custom/README.md). Draft labels are never evaluated.")
    doc = json.loads(VERIFIED_PATH.read_text())
    if doc.get("format") != VERIFIED_FORMAT:
        raise NotVerifiedError(f"{VERIFIED_PATH}: format {doc.get('format')!r} is not {VERIFIED_FORMAT!r} "
                               "(export it with tools/review/index.html)")
    items = validate_items(doc, require_reviewed=True)
    pending = [it["item_id"] for it in items if it["status"] == "pending"]
    if pending:
        raise NotVerifiedError(f"custom set: review incomplete, {len(pending)} pending items (e.g. {pending[:3]}); "
                               "accept or reject every item in tools/review/ and re-export verified.json")
    images, anns, cats = _ann_index()
    lexicon = default_lexicon()
    rows = []
    for it in items:
        if it["status"] != "accepted":
            continue
        im, a = images[it["image_id"]], anns[it["ann_id"]]
        rows.append({
            "dataset": "custom", "split": "test", "item_id": it["item_id"], "image_id": it["image_id"],
            "ann_id": it["ann_id"], "file_name": im["file_name"], "height": im["height"], "width": im["width"],
            "category_id": a["category_id"], "category": cats[a["category_id"]], "sentence": it["sentence"].strip(),
            "relation": lexicon.classify(it["sentence"]), "bbox_xywh": [float(v) for v in a["bbox"]],
            "segmentation": json.dumps(a["segmentation"]),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        raise NotVerifiedError("custom set: verified.json has no accepted items")
    return df


def verification_error() -> str | None:
    """None when verified.json holds a complete review with accepted items, else the reason."""
    try:
        load_expressions()
    except NotVerifiedError as e:
        return str(e)
    return None


def image_path(file_name: str) -> Path:
    return COCO_TRAIN2014 / file_name


def build_review_data() -> None:
    """tools/review/data/: JPEG thumbnails + items.js (instances with polygons, draft items, lexicon)."""
    from PIL import Image

    draft = json.loads(DRAFT_PATH.read_text())
    items = validate_items(draft, require_reviewed=False)
    images, anns, cats = _ann_index()
    by_image = defaultdict(list)
    for a in anns.values():
        if not a["iscrowd"]:
            by_image[a["image_id"]].append(a)
    img_dir = REVIEW_DATA_DIR / "img"
    img_dir.mkdir(parents=True, exist_ok=True)
    for old in img_dir.glob("*.jpg"):
        old.unlink()
    order = list(dict.fromkeys(it["image_id"] for it in items))
    out_images = []
    for image_id in order:
        im = images[image_id]
        thumb = Image.open(COCO_TRAIN2014 / im["file_name"]).convert("RGB")
        thumb.thumbnail((THUMB_MAX_SIDE, THUMB_MAX_SIDE))
        thumb.save(img_dir / f"{image_id}.jpg", quality=THUMB_QUALITY)
        out_images.append({
            "image_id": image_id, "file_name": im["file_name"], "width": im["width"], "height": im["height"],
            "thumb": f"data/img/{image_id}.jpg",
            "instances": [{"ann_id": a["id"], "category": cats[a["category_id"]], "area": round(a["area"]),
                           "bbox": [round(v, 1) for v in a["bbox"]],
                           "polygons": [[round(v, 1) for v in p] for p in _polygons(a["segmentation"])]}
                          for a in sorted(by_image[image_id], key=lambda a: -a["area"])],
        })
    lex = defaultdict(list)
    for line in LEXICON_PATH.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            rel, phrase = line.split("\t")
            lex[rel].append(phrase.strip().lower())
    data = {"draft_version": draft.get("version"), "images": out_images, "items": items,
            "lexicon": {"order": list(RELATION_TYPES), **lex}}
    (REVIEW_DATA_DIR / "items.js").write_text("window.REVIEW_DATA = " + json.dumps(data, separators=(",", ":")) + ";\n")
    size = sum(p.stat().st_size for p in REVIEW_DATA_DIR.rglob("*") if p.is_file())
    print(f"review data: {len(out_images)} images, {len(items)} items, {size / 1e6:.1f} MB -> {REVIEW_DATA_DIR}")


def check_draft() -> None:
    """Plain SAM3 on the drafted expressions, for selection statistics only (not a benchmark result)."""
    import torch
    from PIL import Image

    from spatial_sam3 import methods

    draft = json.loads(DRAFT_PATH.read_text())
    items = validate_items(draft, require_reviewed=False)
    images, anns, _ = _ann_index()
    by_image = defaultdict(list)
    for it in items:
        by_image[it["image_id"]].append(it)
    method = methods.build("sam3")
    per_item = []
    for image_id, its in by_image.items():
        im = images[image_id]
        image = Image.open(COCO_TRAIN2014 / im["file_name"]).convert("RGB")
        preds = method.predict_batch(image, [it["sentence"] for it in its])
        dev = preds[0].masks.device
        cat_ids = {anns[it["ann_id"]]["category_id"] for it in its}
        gts = {a["id"]: torch.as_tensor(refcoco.decode_mask(json.dumps(a["segmentation"]), im["height"], im["width"]),
                                        device=dev)
               for a in anns.values() if a["image_id"] == image_id and not a["iscrowd"] and a["category_id"] in cat_ids}
        for it, pred in zip(its, preds):
            per_item.append({"item_id": it["item_id"], **_score(pred.union(), gts, it["ann_id"])})
    kinds = Counter(r["kind"] for r in per_item)
    out = {"note": "plain SAM3 (top-1) on the UNVERIFIED draft, used for image/item selection only; not a benchmark result",
           "n_items": len(per_item), "failures": len(per_item) - kinds["ok"], "kinds": dict(kinds), "items": per_item}
    DRAFT_CHECK_PATH.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("n_items", "failures", "kinds")}))


def status() -> None:
    draft = json.loads(DRAFT_PATH.read_text())
    items = validate_items(draft, require_reviewed=False)
    lexicon = default_lexicon()
    rel = Counter(lexicon.classify(it["sentence"]) for it in items)
    print(f"draft: {len(items)} items on {len({it['image_id'] for it in items})} images; lexicon relation {dict(rel)}; "
          f"confidence {dict(Counter(it['confidence'] for it in items))}")
    try:
        df = load_expressions()
        print(f"verified: {len(df)} accepted items on {df['image_id'].nunique()} images; "
              f"relation {df['relation'].value_counts(dropna=False).to_dict()}")
    except NotVerifiedError as e:
        print(f"verified: {e}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pool")
    sub.add_parser("mine")
    s = sub.add_parser("select")
    s.add_argument("--n-images", type=int, default=72)
    s.add_argument("--preview-dir", type=Path)
    sub.add_parser("review-data")
    sub.add_parser("check-draft")
    sub.add_parser("status")
    args = ap.parse_args()
    if args.cmd == "pool":
        build_pool()
    elif args.cmd == "mine":
        mine()
    elif args.cmd == "select":
        select(args.n_images, args.preview_dir)
    elif args.cmd == "review-data":
        build_review_data()
    elif args.cmd == "check-draft":
        check_draft()
    else:
        status()


if __name__ == "__main__":
    main()
