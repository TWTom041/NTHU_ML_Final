"""Start-token attention sink in SAM 3's fusion encoder, and the eSAM attention edit.

eSAM (Wang et al., NeurIPS 2026) explains SAM 3's weakness on referring text by an attention
sink: in the fusion encoder the start-of-text token absorbs much of the image-to-text
cross-attention. Three questions:
    measure  how much attention goes to the start token, before and after fine-tuning
    val      how much of the published gain is the edit and how much the readout (when to
             answer, and with which masks): RefCOCO val, nothing is chosen on it
    dev      what the edit adds to plain SAM 3 and to SAM3-Sp under our protocol (best query)

The edit is OUR reimplementation from the paper (Eq. 2-6, Sec. 4.7). The authors' repository
has no licence; none of its code is used here. In the second fusion layer's image-to-text
cross-attention: attention logits -10h for the start token and +5h for the content tokens,
value inputs x0.7 and x1.5, h a 72x72 heatmap. Content = all unmasked text tokens after the
start token, i.e. the words and the end token (that the end token belongs to it is a fact we
took from notes on the released code). The geometry encoder's CLS slot, which SAM 3 always
appends to the text, is left alone.
    clipseg     h = CLIPSeg(image, expression): sigmoid, min-max scaled, bilinear to 72x72 (eSAM)
    uniform     h = 1 everywhere: our reading of "eSAM (no prior)" in the authors' rebuttal
    boost_only  clipseg without the start-token bias (their Table 4, "None")
    start_only  h = 1, only the -10 on the start token: removes the sink and nothing else (ours)

CLIPSeg and spaCy are not in the locked environment: run `prepare` in an environment with
requirements/clipseg.txt (docs/REPRODUCE.md, step 4d), the rest in the project environment.
    ... attention_sink prepare {dev,val}                    heatmaps (GPU) and first nouns
    ... attention_sink measure plain plain@names plain+clipseg control [dir:cond ...]
    ... attention_sink measure plain plain+clipseg --split val     against the published shares
    ... attention_sink {val,dev} <variant> ...              variant = model or model+edit
    ... attention_sink report                               CPU; results/attention_sink.{json,md}
Per-expression output goes to $ML_ROOT/attention_sink/; val and dev resume from there.
"""

import argparse
import json

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from pycocotools.coco import COCO
from scipy.stats import rankdata

from spatial_sam3.data import refcoco
from spatial_sam3.evaluation.dev import dev_expressions, evaluate_image
from spatial_sam3.experiments.sam3sp_mask_probe import load_model
from spatial_sam3.masks import upsample_mask_logits
from spatial_sam3.paths import DATA_ROOT, ML_ROOT, RESULTS_DIR
from spatial_sam3.sam3_runner import Grounding, Sam3Runner

SEED = 0
SAMPLE = {"dev": 1000, "val": 500}
BATCH = 8
GRID = 72  # image tokens per side
TEXT_SLOTS = 32
EDIT_LAYER = 1
# start-token logit bias, content logit bias, start value scale, content value scale
EDITS = {
    "uniform": (-10.0, 5.0, 0.7, 1.5),
    "clipseg": (-10.0, 5.0, 0.7, 1.5),
    "boost_only": (0.0, 5.0, 0.7, 1.5),
    "start_only": (-10.0, 0.0, 1.0, 1.0),
}
WITH_PRIOR = ("clipseg", "boost_only")
ESAM_THRESHOLD = 0.15
THRESHOLDS = (ESAM_THRESHOLD, 0.5)  # eSAM's and Sam3Processor's
MATCHED = f"best query, as many empty as plain > {ESAM_THRESHOLD}"
TOKEN_GROUPS = ("start", "words", "end", "geometry slot")
REGIONS = ("all", "referent", "other instances", "elsewhere")
RELATIONS = {
    "all": ("absolute", "ordinal", "relative", "non-spatial"),
    "absolute": ("absolute",),
    "ordinal": ("ordinal",),
    "relative": ("relative",),
    "ordinal+relative": ("ordinal", "relative"),
    "non-spatial": ("non-spatial",),
}
BOOTSTRAP = 2000
CHECKPOINT_EVERY = 100
STATE = ML_ROOT / "attention_sink"
KEY = ["dataset", "sent_id"]


def load_models(names: list[str]) -> dict[str, Sam3Runner]:
    """Runners by name (`plain`, `<cond>` under ckpt/sam3sp, or `<dir>:<cond>`), all using the
    first one's image encoder, which SAM3-Sp leaves unchanged."""
    runners: dict[str, Sam3Runner] = {}
    for name in names:
        runner = load_model(name if name == "plain" or ":" in name else f"sam3sp:{name}")
        assert not any(p.requires_grad for p in runner.model.backbone.vision_backbone.parameters())
        if runners:
            runner.model.backbone.vision_backbone = next(iter(runners.values())).model.backbone.vision_backbone
            torch.cuda.empty_cache()
        runners[name] = runner
    return runners


def cross_attentions(runner: Sam3Runner) -> list[torch.nn.Module]:
    return [layer.cross_attn_image for layer in runner.model.transformer.encoder.layers]


def open_image(row) -> Image.Image:
    return Image.open(refcoco.image_path(row.file_name)).convert("RGB")


# ---------------------------------------------------------------- 1. measurement


def attention_weights(module, query, key, value, key_padding_mask, attn_bias=None) -> tuple[torch.Tensor, torch.Tensor]:
    """float32 softmax weights (P, heads, HW, S) of a fused-attention module, and the module
    output they imply."""
    with torch.autocast("cuda", enabled=False):
        w_q, w_k, w_v = module.in_proj_weight.chunk(3)
        b_q, b_k, b_v = module.in_proj_bias.chunk(3)

        def heads(x, w, b):
            return F.linear(x.float(), w, b).unflatten(-1, (module.num_heads, -1)).transpose(1, 2)

        q, k, v = heads(query, w_q, b_q), heads(key, w_k, b_k), heads(value, w_v, b_v)
        logits = q @ k.transpose(-2, -1) / q.shape[-1] ** 0.5
        if attn_bias is not None:
            logits = logits + attn_bias.float()
        weights = logits.masked_fill(key_padding_mask[:, None, None], float("-inf")).softmax(-1)
        return weights, module.out_proj((weights @ v).transpose(1, 2).flatten(2))


def token_groups(padding: torch.Tensor) -> torch.Tensor:
    """(P, S, G) one-hot membership of the unmasked prompt tokens."""
    valid = ~padding
    text = valid[:, :TEXT_SLOTS]
    last = TEXT_SLOTS - 1 - text.flip(1).int().argmax(1)  # the end token closes every prompt
    rows = torch.arange(len(valid), device=valid.device)
    out = torch.zeros(*valid.shape, len(TOKEN_GROUPS), device=valid.device)
    out[:, 1:TEXT_SLOTS, 1] = text[:, 1:].float()
    out[rows, last, 1] = 0
    out[:, 0, 0] = 1
    out[rows, last, 2] = 1
    out[:, TEXT_SLOTS:, 3] = valid[:, TEXT_SLOTS:].float()
    return out


def box_tokens(box_xywh, height: int, width: int) -> np.ndarray:
    """(HW,) image tokens whose centre lies in the box; the nearest one if there is none."""
    x, y, w, h = box_xywh
    centre = (np.arange(GRID) + 0.5) / GRID
    cols = (centre >= x / width) & (centre <= (x + w) / width)
    rows = (centre >= y / height) & (centre <= (y + h) / height)
    if not cols.any():
        cols[np.abs(centre - (x + w / 2) / width).argmin()] = True
    if not rows.any():
        rows[np.abs(centre - (y + h / 2) / height).argmin()] = True
    return np.outer(rows, cols).ravel()


def region_masks(row, coco: COCO) -> np.ndarray:
    """(R, HW): all tokens, the referent's box, boxes of other instances of its category
    (outside the referent's box), and everything else."""
    referent = box_tokens(row.bbox_xywh, row.height, row.width)
    others = np.zeros_like(referent)
    for a in coco.loadAnns(coco.getAnnIds(imgIds=[int(row.image_id)], catIds=[int(row.category_id)], iscrowd=False)):
        if a["id"] != row.ann_id:
            others |= box_tokens(a["bbox"], row.height, row.width)
    others &= ~referent
    return np.stack([np.ones_like(referent), referent, others, ~referent & ~others])


class AttentionRecorder:
    """Per layer: attention mass by region and token group, start-token mass by head, and the
    relative error of the module output recomputed from the weights."""

    def __init__(self, runner: Sam3Runner):
        self.layers = cross_attentions(runner)
        self.handles = [m.register_forward_hook(self._hook, with_kwargs=True) for m in self.layers]
        self.regions: torch.Tensor | None = None  # (P, R, HW)
        self.records: list[tuple] = []

    def _hook(self, module, _args, kwargs, output):
        padding = kwargs["key_padding_mask"]
        assert kwargs["attn_mask"] is None
        weights, implied = attention_weights(module, kwargs["query"], kwargs["key"], kwargs["value"], padding, kwargs.get("attn_bias"))
        by_group = weights @ token_groups(padding)[:, None]  # (P, heads, HW, G)
        area = self.regions.sum(-1, keepdim=True)
        mass = self.regions @ by_group.mean(1) / area  # NaN for an empty region
        actual = output[0].float()
        error = (implied - actual).flatten(1).norm(dim=1) / actual.flatten(1).norm(dim=1)
        self.records.append((mass.cpu().numpy(), by_group[..., 0].mean(2).cpu().numpy(), error.cpu().numpy()))

    def pop(self) -> tuple[np.ndarray, ...]:
        assert len(self.records) == len(self.layers)
        out = tuple(np.stack(x, 1) for x in zip(*self.records))  # (P, L, ...)
        self.records = []
        return out

    def close(self) -> None:
        for h in self.handles:
            h.remove()


def sample_expressions(split: str = "dev", limit: int | None = None) -> pd.DataFrame:
    sample = expressions_of(split).sample(n=SAMPLE[split], random_state=SEED)
    if limit is not None:
        sample = sample[sample["image_id"].isin(sample["image_id"].unique()[:limit])]
    return sample.sort_values(["image_id", "dataset", "sent_id"])


@torch.inference_mode()
def measure(names: list[str], split: str, limit: int | None) -> None:
    """`<model>@names`: the same images prompted with the referent's COCO category name, SAM 3's
    intended kind of prompt. `<model>+<edit>`: with the edit applied."""
    coco = COCO(str(DATA_ROOT / "coco/annotations/instances_train2014.json"))
    sample = sample_expressions(split, limit)
    heatmaps = Heatmaps(split) if any("+" in n for n in names) else None
    variants = build_variants(list(dict.fromkeys(n.split("@")[0] for n in names)))
    recorders = {r: AttentionRecorder(r) for r in dict.fromkeys(v.runner for v in variants.values())}
    encoder = next(iter(recorders))
    out: dict[str, list] = {n: [] for n in names}
    fp32_errors: dict[Sam3Runner, list[float]] = {r: [] for r in recorders}
    for i, (_, rows) in enumerate(sample.groupby("image_id")):
        image = open_image(rows.iloc[0])
        features = encoder.encode_image(image)
        regions = torch.as_tensor(np.stack([region_masks(r, coco) for r in rows.itertuples()]), device=encoder.device).float()
        heat = heatmaps.of_image(int(rows.iloc[0].image_id), encoder.device) if heatmaps else {}
        for start in range(0, len(rows), BATCH):
            chunk = rows.iloc[start : start + BATCH]
            for name in names:
                key, _, prompt = name.partition("@")
                variant, recorder = variants[key], recorders[variants[key].runner]
                texts = [coco.cats[int(c)]["name"] for c in chunk["category_id"]] if prompt else list(chunk["sentence"])
                recorder.regions = regions[start : start + BATCH]
                variant.heat = heat
                variant.ground(features, texts)
                out[name].append(recorder.pop())
        if i < 20:  # the same check without fp16 rounding
            for runner, recorder in recorders.items():
                runner.amp_dtype = None
                recorder.regions = regions[:1]
                runner.ground(runner.encode_image(image), list(rows["sentence"][:1]))
                fp32_errors[runner].append(float(recorder.pop()[2].max()))
                runner.amp_dtype = torch.float16
        if i % 100 == 0:
            print(f"measure: image {i}", flush=True)
    suffix = "" if limit is None else ".smoke"
    for name in names:
        mass, heads, error = (np.concatenate(x) for x in zip(*out[name]))
        fp32_error = np.array(fp32_errors[variants[name.split("@")[0]].runner])
        np.savez_compressed(
            STATE / f"measure-{split}_{name.replace(':', '--')}{suffix}.npz", mass=mass, start_by_head=heads, error=error,
            fp32_error=fp32_error, dataset=sample["dataset"].to_numpy(str), sent_id=sample["sent_id"].to_numpy(),
        )
        print(name, "n", len(mass), "start share by layer", mass[:, :, 0, 0].mean(0).round(3), "error fp16 max", error.max(), "fp32 max", fp32_error.max(), flush=True)


# ---------------------------------------------------------------- 2. the edit


class AttentionEdit:
    """Biases and rescales one image-to-text cross-attention while `heat` (P, HW) is set."""

    def __init__(self, runner: Sam3Runner, kind: str):
        self.start_bias, self.content_bias, self.start_scale, self.content_scale = EDITS[kind]
        self.heat: torch.Tensor | None = None
        cross_attentions(runner)[EDIT_LAYER].register_forward_pre_hook(self._hook, with_kwargs=True)

    def _hook(self, module, args, kwargs):
        if self.heat is None:
            return None
        padding, value = kwargs["key_padding_mask"], kwargs["value"]
        content = ~padding
        content[:, 0] = False
        content[:, TEXT_SLOTS:] = False
        bias = self.content_bias * content.float()
        bias[:, 0] = self.start_bias
        scale = torch.where(content, self.content_scale, 1.0)
        scale[:, 0] = self.start_scale
        dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else value.dtype
        bias = (self.heat[:, :, None] * bias[:, None]).to(dtype)
        kwargs["attn_bias"] = bias[:, None].expand(-1, module.num_heads, -1, -1)
        kwargs["value"] = value * scale[..., None].to(value.dtype)
        return args, kwargs


class Variant:
    """A model with an optional edit, usable where `evaluation.dev` expects a runner. The image
    features are computed once per image and shared by all variants."""

    def __init__(self, runner: Sam3Runner, edit: AttentionEdit | None, kind: str | None):
        self.runner, self.edit, self.kind = runner, edit, kind
        self.device = runner.device
        self.features: dict = {}
        self.heat: dict[str, torch.Tensor] = {}  # expression -> (HW,), for the current image

    def encode_image(self, _image) -> dict:
        return self.features

    def ground(self, features: dict, prompts: list[str], expressions: list[str] | None = None) -> Grounding:
        """`expressions`: the texts the heatmaps belong to, if not the prompts themselves."""
        if self.edit is None:
            return self.runner.ground(features, prompts)
        if self.kind in WITH_PRIOR:
            self.edit.heat = torch.stack([self.heat[e] for e in expressions or prompts])
        else:
            self.edit.heat = torch.ones(len(prompts), GRID * GRID, device=self.device)
        try:
            return self.runner.ground(features, prompts)
        finally:
            self.edit.heat = None


def build_variants(names: list[str]) -> dict[str, Variant]:
    runners = load_models(list(dict.fromkeys(n.partition("+")[0] for n in names)))
    out = {}
    for name in names:
        model, _, kind = name.partition("+")
        out[name] = Variant(runners[model], AttentionEdit(runners[model], kind) if kind else None, kind or None)
    return out


def expressions_of(split: str) -> pd.DataFrame:
    if split == "dev":
        return dev_expressions()
    df = refcoco.load_expressions()
    return df[(df["dataset"] == "refcoco") & (df["split"] == "val")]


def smoke_or_all(expressions: pd.DataFrame, limit: int | None) -> list[pd.DataFrame]:
    groups = [g for _, g in expressions.groupby("image_id")]
    return groups if limit is None else groups[:limit]


@torch.inference_mode()
def prepare(split: str) -> None:
    """CLIPSeg heatmap per (image, expression), and the first noun of each expression."""
    import spacy
    from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor

    expressions = expressions_of(split).drop_duplicates(["image_id", "sentence"])
    tagger = spacy.load("en_core_web_sm")
    nouns = {}
    for doc in tagger.pipe(sorted(set(expressions["sentence"]))):
        nouns[doc.text] = next((t.text for t in doc if t.pos_ in ("NOUN", "PROPN")), doc.text)

    processor = CLIPSegProcessor.from_pretrained("CIDAS/clipseg-rd64-refined")
    model = CLIPSegForImageSegmentation.from_pretrained("CIDAS/clipseg-rd64-refined").cuda().eval()
    maps, index = [], []
    for i, rows in enumerate(smoke_or_all(expressions, None)):
        image = open_image(rows.iloc[0])
        texts = list(rows["sentence"])
        for start in range(0, len(texts), 16):
            chunk = texts[start : start + 16]
            inputs = processor(text=chunk, images=[image] * len(chunk), padding=True, truncation=True, return_tensors="pt").to("cuda")
            prob = model(**inputs).logits.reshape(len(chunk), 1, 352, 352).sigmoid()
            low, high = prob.amin((2, 3), keepdim=True), prob.amax((2, 3), keepdim=True)
            heat = F.interpolate((prob - low) / (high - low).clamp(min=1e-6), (GRID, GRID), mode="bilinear", align_corners=False)
            maps.append(heat.flatten(1).half().cpu().numpy())
            index += [[int(rows.iloc[0].image_id), t] for t in chunk]
        if i % 200 == 0:
            print(f"prepare {split}: image {i}", flush=True)
    np.save(STATE / f"heat_{split}.npy", np.concatenate(maps))
    (STATE / f"heat_{split}.json").write_text(json.dumps({"index": index, "nouns": nouns}))


class Heatmaps:
    def __init__(self, split: str):
        self.maps = np.load(STATE / f"heat_{split}.npy", mmap_mode="r")
        meta = json.loads((STATE / f"heat_{split}.json").read_text())
        self.nouns: dict[str, str] = meta["nouns"]
        self.rows: dict[int, dict[str, int]] = {}
        for i, (image_id, text) in enumerate(meta["index"]):
            self.rows.setdefault(image_id, {})[text] = i

    def of_image(self, image_id: int, device) -> dict[str, torch.Tensor]:
        return {t: torch.tensor(self.maps[i], device=device).float() for t, i in self.rows[image_id].items()}


def evaluate_val_image(variant: Variant, rows: pd.DataFrame, nouns: dict[str, str]) -> list[dict]:
    """Per expression: top score, and intersection with the referent and area of the top mask
    and of the union of all masks above each threshold. The same with the first noun as the
    prompt where the top score does not reach the higher threshold."""
    h, w = int(rows.iloc[0].height), int(rows.iloc[0].width)

    def outputs(prompts, expressions, gts):
        g = variant.ground(variant.features, prompts, expressions)
        out = []
        for scores, mask_logits, gt in zip(g.scores, g.mask_logits, gts):
            order = scores.argsort(descending=True)
            order = order[: max(1, int((scores > min(THRESHOLDS)).sum()))]
            masks = upsample_mask_logits(mask_logits[order], h, w)
            answer = {"score": float(scores[order[0]]), "top": masks[0]}
            answer |= {f"union{t}": masks[scores[order] > t].any(0) for t in THRESHOLDS}
            out.append({k: v if k == "score" else [int((v & gt).sum()), int(v.sum())] for k, v in answer.items()})
        return out

    records = []
    for start in range(0, len(rows), BATCH):
        chunk = rows.iloc[start : start + BATCH]
        texts = list(chunk["sentence"])
        gts = torch.as_tensor(np.stack([refcoco.decode_mask(s, h, w) for s in chunk["segmentation"]]), device=variant.device)
        batch = [
            {"sent_id": int(r.sent_id), "image_id": int(r.image_id), "gt_area": int(gts[p].sum()), "first": first, "noun": None}
            for p, (r, first) in enumerate(zip(chunk.itertuples(), outputs(texts, texts, gts)))
        ]
        retry = [p for p, b in enumerate(batch) if b["first"]["score"] <= max(THRESHOLDS)]
        if retry:
            for p, answer in zip(retry, outputs([nouns[texts[p]] for p in retry], [texts[p] for p in retry], gts[retry])):
                batch[p]["noun"] = answer
        records += batch
    return records


@torch.inference_mode()
def evaluate(split: str, names: list[str], limit: int | None) -> None:
    groups = smoke_or_all(expressions_of(split), limit)
    heatmaps = Heatmaps(split)
    coco = COCO(str(DATA_ROOT / "coco/annotations/instances_train2014.json")) if split == "dev" else None
    suffix = "" if limit is None else ".smoke"
    paths = {n: STATE / f"{split}_{n.replace(':', '--')}{suffix}.json" for n in names}
    state = {n: json.loads(p.read_text()) if p.exists() else {"done": 0, "records": []} for n, p in paths.items()}
    variants = build_variants(names)
    encoder = next(iter(variants.values())).runner
    for i in range(min(s["done"] for s in state.values()), len(groups)):
        rows = groups[i]
        features = encoder.encode_image(open_image(rows.iloc[0]))
        heat = heatmaps.of_image(int(rows.iloc[0].image_id), encoder.device)
        for name, variant in variants.items():
            if state[name]["done"] > i:
                continue
            variant.features, variant.heat = features, heat
            records = evaluate_val_image(variant, rows, heatmaps.nouns) if split == "val" else evaluate_image(variant, coco, rows)
            state[name]["records"] += records
            state[name]["done"] = i + 1
        if (i + 1) % CHECKPOINT_EVERY == 0 or i + 1 == len(groups):
            for name, path in paths.items():
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(state[name]))
                tmp.replace(path)
            print(f"{split}: {i + 1}/{len(groups)} images", flush=True)


# ---------------------------------------------------------------- 3. report


class Clusters:
    """Bootstrap weights: images resampled with replacement, the same draws for every statistic."""

    def __init__(self, image_ids: np.ndarray):
        _, self.code = np.unique(image_ids, return_inverse=True)
        n = self.code.max() + 1
        self.counts = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=BOOTSTRAP).astype(np.float64)

    def sums(self, x: np.ndarray) -> np.ndarray:
        return self.counts @ np.bincount(self.code, weights=x, minlength=self.counts.shape[1])

    def mean(self, x: np.ndarray) -> list[float]:
        """Mean over the finite entries, with its 95% interval."""
        ok = np.isfinite(x)
        boots = self.sums(np.where(ok, x, 0.0)) / self.sums(ok.astype(float))
        return interval(x[ok].mean(), boots)

    def ratio(self, num: np.ndarray, den: np.ndarray) -> tuple[float, np.ndarray]:
        return num.sum() / den.sum(), self.sums(num) / self.sums(den)

    def correlation(self, x: np.ndarray, y: np.ndarray, rank: bool) -> list[float]:
        if rank:
            x, y = rankdata(x), rankdata(y)
        x, y = x - x.mean(), y - y.mean()
        s = {k: (v.sum(), self.sums(v)) for k, v in {"n": np.ones_like(x), "x": x, "y": y, "xx": x * x, "yy": y * y, "xy": x * y}.items()}

        def r(j):
            n = s["n"][j]
            cov = s["xy"][j] - s["x"][j] * s["y"][j] / n
            return cov / np.sqrt((s["xx"][j] - s["x"][j] ** 2 / n) * (s["yy"][j] - s["y"][j] ** 2 / n))

        return interval(r(0), r(1))


def rank_residual(x: np.ndarray, given: np.ndarray) -> np.ndarray:
    """Ranks of `x` after removing their linear dependence on the ranks of `given`."""
    x, given = rankdata(x), rankdata(given)
    slope, intercept = np.polyfit(given, x, 1)
    return x - slope * given - intercept


def interval(point: float, boots: np.ndarray) -> list[float]:
    low, high = np.nanquantile(boots, [0.025, 0.975])
    return [float(point), float(low), float(high)]


def text(ci: list[float], signed: bool = False) -> str:
    f = "+.3f" if signed else ".3f"
    return f"{ci[0]:{f}} [{ci[1]:{f}}, {ci[2]:{f}}]"


def table(head: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1), *("| " + " | ".join(r) + " |" for r in rows), ""]


def recorded_iou(model: str) -> pd.Series | None:
    """Best-query mask IoU by (dataset, sent_id) from the stored dev evaluation, if there is one."""
    path = RESULTS_DIR / "baseline_dev.json" if model == "plain" else RESULTS_DIR / f"sam3sp_{model}.json"
    if not path.exists():
        return None
    stored = json.loads(path.read_text())
    records = stored if isinstance(stored, list) else stored["records"]
    return pd.DataFrame(records).set_index(KEY)["iou_top"]


def load_measurements(split: str) -> dict[str, dict[str, np.ndarray]]:
    prefix = f"measure-{split}_"
    paths = [p for p in sorted(STATE.glob(f"{prefix}*.npz")) if not p.name.endswith(".smoke.npz")]
    return {p.stem.removeprefix(prefix).rpartition("--")[2]: dict(np.load(p)) for p in paths}


def report_measure() -> tuple[dict, list[str]]:
    runs = load_measurements("dev")
    sample = sample_expressions()
    clusters = Clusters(sample["image_id"].to_numpy())
    index = pd.MultiIndex.from_frame(sample[KEY])
    plain = runs["plain"]
    layers = plain["mass"].shape[1]
    out: dict = {"n_expressions": len(sample), "n_images": int(sample["image_id"].nunique()), "models": {}}
    words = sample["sentence"].str.split().str.len().to_numpy()
    names = ["plain", *sorted(n for n in runs if n != "plain")]
    for name in names:
        run = runs[name]
        assert (run["sent_id"] == sample["sent_id"].to_numpy()).all() and (run["dataset"] == sample["dataset"].to_numpy(str)).all()
        mass = np.concatenate([run["mass"], run["mass"].mean(1, keepdims=True)], 1)  # + mean of layers
        base = np.concatenate([plain["mass"], plain["mass"].mean(1, keepdims=True)], 1)
        entry: dict = {
            "recomputed_output_relative_error": {"fp16_max": float(run["error"].max()), "fp16_median": float(np.median(run["error"])), "fp32_max": float(run["fp32_error"].max())},
            "share": {}, "change_vs_plain": {},
            "start_share_by_head": run["start_by_head"].mean(0).tolist(),
        }
        for r, region in enumerate(REGIONS):
            entry["share"][region] = {g: [clusters.mean(mass[:, l, r, k]) for l in range(layers + 1)] for k, g in enumerate(TOKEN_GROUPS)}
            entry["change_vs_plain"][region] = {
                g: [clusters.mean(mass[:, l, r, k] - base[:, l, r, k]) for l in range(layers + 1)] for k, g in enumerate(TOKEN_GROUPS)
            }
        stored = recorded_iou(name)
        if stored is not None:
            start = mass[:, :, 0, 0]
            iou = stored.loc[index].to_numpy()
            entry["corr_start_share_vs_iou"] = [clusters.correlation(start[:, l], iou, True) for l in range(layers + 1)]
            entry["corr_start_share_vs_iou_given_length"] = [
                clusters.correlation(rank_residual(start[:, l], words), rank_residual(iou, words), False) for l in range(layers + 1)
            ]
            if name != "plain":
                d_start, d_iou = start - base[:, :, 0, 0], iou - recorded_iou("plain").loc[index].to_numpy()
                entry["mean_iou_change"] = clusters.mean(d_iou)
                entry["corr_change_spearman"] = [clusters.correlation(d_start[:, l], d_iou, True) for l in range(layers + 1)]
                entry["corr_change_pearson"] = [clusters.correlation(d_start[:, l], d_iou, False) for l in range(layers + 1)]
        out["models"][name] = entry

    start = np.concatenate([plain["mass"], plain["mass"].mean(1, keepdims=True)], 1)[:, :, 0, 0]
    out["plain_start_share_by_words"] = {
        label: {"n": int(sel.sum()), "share": [clusters.mean(np.where(sel, start[:, l], np.nan)) for l in range(layers + 1)]}
        for label, sel in {"1-2 words": words <= 2, "3-5 words": (words > 2) & (words <= 5), "6+ words": words > 5}.items()
    }
    val_runs = load_measurements("val")
    out["refcoco_val_500"] = {
        n: {g: [float(x) for x in (*r["mass"][:, :, 0, k].mean(0), r["mass"][:, :, 0, k].mean())] for k, g in enumerate(TOKEN_GROUPS)} for n, r in val_runs.items()
    }

    columns = [f"layer {l + 1}" for l in range(layers)] + ["mean"]
    lines = ["## 1. How much attention goes to the start token", "",
             f"{out['n_expressions']} random development expressions (seed {SEED}) in {out['n_images']} images. Share of each image token's "
             "image-to-text attention, averaged over 8 heads and image tokens. Brackets: 95% bootstrap intervals, resampling images. "
             "`plain@names`: plain SAM 3 prompted with the referent's category name instead of the expression. `+clipseg`: with the eSAM edit. "
             "Padding is masked and gets exactly zero.", "",
             "Start-token share, all image tokens:", ""]
    models = out["models"]
    lines += table(["model", *columns], [[n, *(text(c) for c in m["share"]["all"]["start"])] for n, m in models.items()])
    lines += ["Plain SAM 3 by length of the expression:", ""]
    lines += table(["length", "n", *columns], [[k, str(v["n"]), *(text(c) for c in v["share"])] for k, v in out["plain_start_share_by_words"].items()])
    lines += ["Check against eSAM's Figures 2-3 (500 RefCOCO val expressions; ours are a random 500, not the same ones). Published start-token share: 38, 48, 59, 55, 68, 61% "
              "by layer (order of the bars read from the figure), 54.8% on average; in layer 2, start 47.5% -> 27.1% and content 27.8% -> 42.8% with the edit.", ""]
    lines += table(["model, tokens", *columns], [[f"{n}, {g}", *(f"{x:.3f}" for x in v)] for n, r in out["refcoco_val_500"].items() for g, v in r.items()])
    lines += ["Change of the start-token share against plain SAM 3 (paired):", ""]
    lines += table(["model", *columns], [[n, *(text(c, True) for c in m["change_vs_plain"]["all"]["start"])] for n, m in models.items() if n != "plain"])
    for g in TOKEN_GROUPS[1:]:
        lines += [f"Share of `{g}`, all image tokens:", ""]
        lines += table(["model", *columns], [[n, *(f"{c[0]:.3f}" for c in m["share"]["all"][g])] for n, m in models.items()])
    lines += ["Start-token share by image region (tokens in the referent's box; in boxes of other instances of its category, where there are any; elsewhere):", ""]
    lines += table(["model, region", *columns], [[f"{n}, {r}", *(f"{c[0]:.3f}" for c in m["share"][r]["start"])] for n, m in models.items() for r in REGIONS[1:]])
    lines += ["Its change against plain SAM 3, by region:", ""]
    lines += table(["model, region", *columns], [[f"{n}, {r}", *(text(c, True) for c in m["change_vs_plain"][r]["start"])] for n, m in models.items() if n != "plain" for r in REGIONS[1:3]])
    lines += ["Over expressions: Spearman correlation of the change in start-token share with the change in IoU, both against plain SAM 3 "
              "(the sink account predicts negative values):", ""]
    lines += table(["model", "mean IoU change", *columns], [[n, text(m["mean_iou_change"], True), *(text(c, True) for c in m["corr_change_spearman"])] for n, m in models.items() if "mean_iou_change" in m])
    lines += ["Within a model: Spearman correlation of start-token share with IoU:", ""]
    lines += table(["model", *columns], [[n, *(text(c, True) for c in m["corr_start_share_vs_iou"])] for n, m in models.items() if "corr_start_share_vs_iou" in m])
    lines += ["The same with the number of words partialled out (short expressions have both a larger start-token share and a higher IoU):", ""]
    lines += table(["model", *columns], [[n, *(text(c, True) for c in m["corr_start_share_vs_iou_given_length"])] for n, m in models.items() if "corr_start_share_vs_iou" in m])
    lines += ["Check: relative L2 error of the module output recomputed from the explicit weights, worst expression and layer (fp32: 20 images):", ""]
    lines += table(["model", "fp16 median", "fp16 max", "fp32 max"], [[n, *(f"{m['recomputed_output_relative_error'][k]:.1e}" for k in ("fp16_median", "fp16_max", "fp32_max"))] for n, m in models.items()])
    return out, lines


def load_split(split: str) -> dict[str, pd.DataFrame]:
    """Complete evaluations by variant name."""
    total = expressions_of(split)["image_id"].nunique()
    out = {}
    for path in sorted(STATE.glob(f"{split}_*.json")):
        if path.name.endswith(".smoke.json"):
            continue
        state = json.loads(path.read_text())
        if state["done"] == total:
            out[path.stem.removeprefix(f"{split}_").replace("--", ":")] = pd.DataFrame(state["records"])
        else:
            print(f"skipping {path.name}: {state['done']}/{total} images")
    return dict(sorted(out.items(), key=lambda x: (x[0].partition("+")[0] != "plain", x[0])))


def readouts(records: list[dict], matched_empty: float) -> dict[str, np.ndarray]:
    """(E, 3) intersection, answer area, answered (0/1) per way of turning SAM 3's queries into
    one mask. An unanswered expression has an empty mask. The last one leaves the
    `matched_empty` least confident expressions unanswered, whatever their scores are."""

    def answer(output: dict | None, key: str, threshold: float) -> list[int]:
        return [*output[key], 1] if output is not None and output["score"] > threshold else [0, 0, 0]

    out = {"best query, always": [answer(r["first"], "top", -1) for r in records]}
    for t in THRESHOLDS[::-1]:
        for key, label in (("top", f"best query > {t}"), (f"union{t}", f"union of all > {t}")):
            first = [answer(r["first"], key, t) for r in records]
            out[label] = first
            out[f"{label}, noun retry"] = [a if a[2] else answer(r["noun"], key, t) for a, r in zip(first, records)]
    cut = np.quantile([r["first"]["score"] for r in records], matched_empty)
    out[MATCHED] = [answer(r["first"], "top", cut) for r in records]
    return {k: np.array(v, dtype=float) for k, v in out.items()}


def report_val() -> tuple[dict, list[str]]:
    published = {"plain": (47.23, 46.72), "plain+uniform": (51.95, None), "plain+clipseg": (53.62, 58.56), "plain+boost_only": (53.55, 58.53)}
    runs = load_split("val")
    if not runs:
        return {}, []
    first = next(iter(runs.values()))
    clusters = Clusters(first["image_id"].to_numpy())
    out: dict = {"n_expressions": len(first), "published": published, "variants": {}, "gain_over_plain": {}}
    scored: dict[tuple[str, str], tuple] = {}
    plain_empty = np.mean([r["score"] <= ESAM_THRESHOLD for r in runs["plain"]["first"]])
    for name, d in runs.items():
        assert (d["sent_id"] == first["sent_id"]).all()
        out["variants"][name] = {}
        for label, x in readouts(d.to_dict("records"), plain_empty).items():
            inter, union = x[:, 0], x[:, 1] + d["gt_area"].to_numpy(float) - x[:, 0]
            point, boots = clusters.ratio(100 * inter, union)
            scored[name, label] = point, boots, 100 * inter / union
            out["variants"][name][label] = {"oIoU": interval(point, boots), "mIoU": clusters.mean(100 * inter / union), "empty": 1 - x[:, 2].mean()}
    labels = list(out["variants"]["plain"])
    for name in runs:
        if name != "plain":
            out["gain_over_plain"][name] = {
                l: {"oIoU": interval(scored[name, l][0] - scored["plain", l][0], scored[name, l][1] - scored["plain", l][1]),
                    "mIoU": clusters.mean(scored[name, l][2] - scored["plain", l][2])}
                for l in labels
            }

    def pct(ci, signed=False):
        f = "+.2f" if signed else ".2f"
        return f"{ci[0]:{f}} [{ci[1]:{f}}, {ci[2]:{f}}]"

    lines = ["## 2a. The edit or the readout? RefCOCO val", "",
             f"All {out['n_expressions']} expressions; nothing was chosen on this split. oIoU / mIoU in %, share of empty answers in brackets. "
             f"eSAM's protocol is `best query > {ESAM_THRESHOLD}, noun retry`. The last row gives every variant the same number of empty answers (its least confident ones). Published (oIoU / mIoU): "
             + "; ".join(f"{k} {v[0]}" + (f" / {v[1]}" if v[1] else "") for k, v in published.items()) + ".", ""]
    lines += table(["readout", *runs], [[l, *(f"{e[l]['oIoU'][0]:.2f} / {e[l]['mIoU'][0]:.2f} ({e[l]['empty']:.1%})" for e in out["variants"].values())] for l in labels])
    for metric in ("oIoU", "mIoU"):
        lines += [f"Gain in {metric} over plain SAM 3 under the same readout (paired 95% intervals, resampling images):", ""]
        lines += table(["readout", *out["gain_over_plain"]], [[l, *(pct(g[l][metric], True) for g in out["gain_over_plain"].values())] for l in labels])
    a, b = scored["plain", "best query, always"], scored["plain+clipseg", f"best query > {ESAM_THRESHOLD}, noun retry"]
    out["plain_always_minus_esam_protocol"] = {"oIoU": interval(a[0] - b[0], a[1] - b[1]), "mIoU": clusters.mean(a[2] - b[2])}
    lines += ["Plain SAM 3 with the best query always, minus the edit under eSAM's protocol: "
              + ", ".join(f"{k} {pct(v, True)}" for k, v in out["plain_always_minus_esam_protocol"].items()) + ".", ""]
    return out, lines


def report_dev() -> tuple[dict, list[str]]:
    runs = load_split("dev")
    if not runs:
        return {}, []
    first = next(iter(runs.values()))
    for d in runs.values():
        assert (d[KEY] == first[KEY]).all().all()
    clusters = Clusters(first["image_id"].to_numpy())
    relation = first["relation"].to_numpy()

    def choice(d, sel):
        correct = (d["top1_bucket"] == "correct").to_numpy() & sel
        return clusters.ratio(correct.astype(float), (correct | ((d["top1_bucket"] == "wrong instance").to_numpy() & sel)).astype(float))

    def entry(d, sel):
        point, boots = choice(d, sel)
        iou = d["iou_top"].to_numpy()
        return {"gIoU": clusters.mean(np.where(sel, iou, np.nan)), "instance_choice": interval(point, boots),
                "gIoU_threshold_0.15": clusters.mean(np.where(sel, iou * (d["score_top"] > ESAM_THRESHOLD), np.nan))}

    def difference(d, ref, sel):
        (p, b), (p0, b0) = choice(d, sel), choice(ref, sel)
        return {"gIoU": clusters.mean(np.where(sel, d["iou_top"].to_numpy() - ref["iou_top"].to_numpy(), np.nan)), "instance_choice": interval(p - p0, b - b0)}

    selections = {k: np.isin(relation, v) for k, v in RELATIONS.items()}
    out: dict = {"n": {k: int(s.sum()) for k, s in selections.items()}, "variants": {}, "differences": {}}
    for name, d in runs.items():
        out["variants"][name] = {k: entry(d, s) for k, s in selections.items()}
    pairs = []
    for name in runs:
        if name == "plain":
            continue
        model = name.partition("+")[0]
        pairs += [(name, ref) for ref in dict.fromkeys((model, "plain", "control")) if ref in runs and ref != name]
    for a, b in pairs:
        out["differences"][f"{a} - {b}"] = {k: difference(runs[a], runs[b], s) for k, s in selections.items()}
    out["agreement_with_stored_runs"] = {
        n: float(np.abs(recorded_iou(n).loc[pd.MultiIndex.from_frame(d[KEY])].to_numpy() - d["iou_top"].to_numpy()).mean())
        for n, d in runs.items() if n in ("plain", "control")
    }

    head = [f"{k} (n={n})" for k, n in out["n"].items()]
    lines = ["## 2b and 3. The edit under our protocol: all development expressions, best query", "",
             "Paired 95% bootstrap intervals, resampling images. `control` is SAM3-Sp, seed 0.", ""]
    for metric, title in (("gIoU", "gIoU"), ("instance_choice", "Instance choice"), ("gIoU_threshold_0.15", "gIoU if a best score below 0.15 counts as an empty mask (no noun retry)")):
        lines += [f"{title}:", "", *table(["variant", *head], [[n, *(f"{e[k][metric][0]:.3f}" for k in RELATIONS)] for n, e in out["variants"].items()])]
    for metric, title in (("gIoU", "Differences in gIoU"), ("instance_choice", "Differences in instance choice")):
        lines += [f"{title}:", "", *table(["comparison", *head], [[n, *(text(e[k][metric], True) for k in RELATIONS)] for n, e in out["differences"].items()])]
    lines += ["Mean absolute IoU difference between this rerun and the stored evaluation: "
              + ", ".join(f"{k} {v:.4f}" for k, v in out["agreement_with_stored_runs"].items()) + ".", ""]
    return out, lines


def report() -> None:
    parts = {"measure": report_measure(), "refcoco_val": report_val(), "dev": report_dev()}
    (RESULTS_DIR / "attention_sink.json").write_text(json.dumps({k: v[0] for k, v in parts.items()}, indent=1))
    body = "\n".join(line for _, lines in parts.values() for line in lines)
    head = ("# The start-token attention sink and the eSAM edit\n\nThe edit is our own reimplementation from its published description "
            "(second fusion layer; start token -10h and values x0.7, words and end token +5h and values x1.5). `+uniform`: h = 1, our reading of "
            "\"eSAM (no prior)\". `+clipseg`: h from CLIPSeg (eSAM). `+boost_only`: the same without the start-token bias. `+start_only`: h = 1 and only the -10 on the start token. "
            "Published settings, no tuning.\n\n")
    (RESULTS_DIR / "attention_sink.md").write_text(head + body)
    print(head + body)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "measure", "val", "dev", "report"))
    parser.add_argument("names", nargs="*")
    parser.add_argument("--split", choices=tuple(SAMPLE), default="dev", help="for `measure`")
    parser.add_argument("--limit", type=int, help="first images only (smoke run)")
    args = parser.parse_args()
    STATE.mkdir(parents=True, exist_ok=True)
    if args.command == "prepare":
        for split in args.names:
            prepare(split)
    elif args.command == "measure":
        measure(args.names, args.split, args.limit)
    elif args.command == "report":
        report()
    else:
        evaluate(args.command, args.names, args.limit)


if __name__ == "__main__":
    main()
