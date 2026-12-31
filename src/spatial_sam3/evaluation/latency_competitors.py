"""Same-GPU latency and accuracy of SAM3, SAM3-Sp and published SAM-based RES models.

Sample and protocol of `evaluation/latency.py`: `data/latency_sample.csv` (300 spatial val
expressions), one expression at a time from image path to the bool mask on the host at the
original resolution; model load and WARMUP expressions excluded; CUDA synchronized at stage
boundaries; no caching across expressions. Stages:

  load        image decode
  preprocess  the model's own resizing / normalization, incl. transfer to the GPU
  encode      image encoder(s) whose output does not depend on the expression
  rest        everything else (text, fusion, mask decoder, upsampling)
  output      mask to the host

After each timed expression, a second expression on the same image is timed with the
preprocessed image and the encoder output reused (`extra`: rest + output).

`--sample val` instead takes 200 random expressions from each whole RefCOCO/+/g val split
(non-spatial included, seed 0), to check each setup against the published val accuracy.

Third-party code and weights are not part of this repository; they are read from
$ML_ROOT/competitors: SSP-SAM/ and EVF-SAM/ (git clones), ssp/ (CLIP Surgery weights, the
non-CLIP weights of each checkpoint, the shared SAM ViT-H image encoder), evf-sam/, evf-sam2/
(Hugging Face snapshots), SAM3-I/ and checkpoint_model.pt (evaluation/sam3i.py). SAM3 and SAM3-I
run in the project environment, the others in one with requirements/competitors.txt
(docs/REPRODUCE.md, step 5c, also for the downloads).

    python -m spatial_sam3.evaluation.latency_competitors run sam3sp [--precision fp32] [--sample val] [--limit 5]
    python -m spatial_sam3.evaluation.latency_competitors report
"""

import argparse
import contextlib
import json
import os
import platform
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from spatial_sam3.data import refcoco
from spatial_sam3.evaluation.latency import WARMUP, _stats, load_sample
from spatial_sam3.methods import StageTimer
from spatial_sam3.paths import ML_ROOT, RESULTS_DIR

ROOT = ML_ROOT / "competitors"
OUT_JSON = RESULTS_DIR / "latency_competitors.json"
OUT_MD = RESULTS_DIR / "latency_competitors.md"
STAGES = ("load", "preprocess", "encode", "rest", "output")
BOOTSTRAP = 10_000
CHECK_PER_DATASET = 200


def _autocast(precision: str):
    return torch.autocast("cuda", dtype=torch.float16) if precision == "fp16" else contextlib.nullcontext()


class Adapter:
    """encode(image, timer) -> reusable image state; segment(state, sentence) -> (H, W) bool mask on the GPU."""

    attention: str
    model: torch.nn.Module

    def prepare(self, dataset: str) -> None:
        """Called (untimed) before the expressions of `dataset`."""

    def encode(self, image: Image.Image, timer: StageTimer): ...

    def segment(self, state, sentence: str) -> torch.Tensor: ...


class Sam3(Adapter):
    attention = "PyTorch SDPA"

    def __init__(self, name: str, precision: str):
        from spatial_sam3 import methods

        self.runner = methods.build(name).runner
        self.runner.amp_dtype = torch.float16 if precision == "fp16" else None
        self.model = self.runner.model

    def encode(self, image, timer):
        # Sam3Runner.encode_image, split into its two steps.
        from torchvision.transforms import v2

        with timer.stage("preprocess"):
            pixels = self.runner.transform(v2.functional.to_image(image).to(self.runner.device))
        with timer.stage("encode"), self.runner._autocast():
            return image, self.model.backbone.forward_image(pixels.unsqueeze(0))

    def segment(self, state, sentence):
        from spatial_sam3.methods import sam3_top1

        image, features = state
        return sam3_top1(self.runner, features, image, [sentence], None)[0].union()


class SspSam(Adapter):
    """SSP-SAM test path (test.py, datasets/dataset.py) with the SAM image encoder run online:
    the authors' loader reads SAM image embeddings from disk."""

    attention = "SAM ViT-H: explicit matmul; CLIP: SDPA, last 6 vision blocks explicit matmul"

    def __init__(self, size: int, precision: str):
        repo = ROOT / "SSP-SAM"
        sys.path[:0] = [str(repo), str(repo / "segment-anything")]
        import importlib

        module = importlib.import_module(f"models.ssp_sam_{size}")
        from clip.clip import tokenize
        from datasets.transforms import PIL_TRANSFORMS

        self.size, self.precision, self.tokenize = size, precision, tokenize
        module.sam_checkpoint = None  # SAM weights come from the SSP-SAM checkpoint
        clip_name = {336: "CS-ViT-L-14-336px.pt", 224: "CS-ViT-B-16.pt"}[size]
        self.model = module.SSP_SAM(str(ROOT / "ssp" / clip_name), SimpleNamespace(is_pretrain=False), device="cpu")
        self._load(torch.load(ROOT / "ssp/sam_image_encoder.pt"), "sam.image_encoder.")
        self.model.cuda().eval()
        self.clip_transforms = [
            PIL_TRANSFORMS["RandomResize"](sizes=[size], record_resize_info=True),
            PIL_TRANSFORMS["ToTensor"](keys=[]),
            PIL_TRANSFORMS["NormalizeAndPad"](size=size, center_place=True),
        ]
        self.sam_transform = PIL_TRANSFORMS["SAMResize"]()
        self.encode_clip = self.model.encoder.encode_image

    def _load(self, state: dict, prefix: str | None = None) -> None:
        """Load `state`; it must be exactly the non-CLIP weights minus / limited to the SAM image encoder."""
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        expected = [k for k in self.model.state_dict() if not k.startswith("encoder.")
                    and k.startswith("sam.image_encoder.") == (prefix is not None)]
        lacking = sorted(set(expected) & set(missing))
        if unexpected or lacking:
            raise RuntimeError(f"checkpoint mismatch: unexpected {unexpected[:5]}, missing {lacking[:5]}")

    def prepare(self, dataset):
        name = {"refcocog": "refcocog_umd"}.get(dataset, dataset)
        self._load(torch.load(ROOT / f"ssp/{name}_{self.size}.pt"))

    def encode(self, image, timer):
        with timer.stage("preprocess"):
            target = {"bbox": torch.zeros(4)}
            sam_pixels = self.sam_transform(np.array(image))[None].cuda()
            pixels = image
            for transform in self.clip_transforms:
                pixels, target = transform(pixels, target)
            pixels = pixels[None].cuda()
            sizes = {k: target[k][None].cuda() for k in ("size", "ratio", "orig_size", "dxdy")}
        with timer.stage("encode"), _autocast(self.precision):
            sam_embedding = self.model.sam.image_encoder(sam_pixels)
            clip_features = self.encode_clip(pixels)
        return image.size, pixels, sizes, sam_embedding, clip_features

    def segment(self, state, sentence):
        (w, h), pixels, sizes, sam_embedding, clip_features = state
        words = self.tokenize([f"{sentence.lower().strip()}."]).long().cuda()
        self.model.encoder.encode_image = lambda _pixels: clip_features  # computed in encode()
        with _autocast(self.precision):
            out = self.model(pixels, None, words, None, sam_embedding, sizes["orig_size"].int(), sizes)
        # 512 x 512 logits over the padded 1024 square -> original resolution, as SAM's postprocess_masks.
        scale = 1024 / max(h, w)
        rows, cols = int(h * scale + 0.5), int(w * scale + 0.5)
        logits = F.interpolate(out["pred_masks"].float(), (1024, 1024), mode="bilinear", align_corners=False)
        return F.interpolate(logits[..., :rows, :cols], (h, w), mode="bilinear", align_corners=False)[0, 0] > 0


class EvfSam(Adapter):
    """EVF-SAM inference.py. BEiT-3 fuses image and text from its first layer, so only the SAM
    image encoder is reusable across expressions.

    The evf-sam and evf-sam2 checkpoints belong to the code before commit 9d00853 (README). For
    evf-sam that code is equivalent to the current one; for evf-sam2 it decodes a single mask and
    resizes in two steps (longest side to 1024, then stretched to a square), as done here."""

    def __init__(self, kind: str, precision: str):
        sys.path.insert(0, str(ROOT / "EVF-SAM"))
        from inference import init_models, sam_preprocess, beit3_preprocess
        from model.segment_anything.utils.transforms import ResizeLongestSide

        self.resize = ResizeLongestSide(1024)
        self.kind, self.precision = kind, precision
        self.sam_preprocess, self.beit3_preprocess = sam_preprocess, beit3_preprocess
        self.attention = "BEiT-3: explicit matmul; " + (
            "SAM ViT-H: explicit matmul" if kind == "ori" else "SAM 2 Hiera-L: SDPA (no flash kernel on V100)")
        self.tokenizer, self.model = init_models(SimpleNamespace(
            version=str(ROOT / {"ori": "evf-sam", "sam2": "evf-sam2"}[kind]), precision=precision,
            load_in_4bit=False, load_in_8bit=False, model_type=kind))
        visual = self.model.visual_model
        # `inference` calls the image encoder itself; hand it the output computed in encode().
        if kind == "ori":
            self.encode_sam = visual.image_encoder.forward
            visual.image_encoder.forward = lambda _pixels: self.embedding
        else:
            self.encode_sam = visual.forward_image
            visual.forward_image = lambda _pixels: self.embedding

    def encode(self, image, timer):
        with timer.stage("preprocess"):
            pixels = np.array(image)
            beit = self.beit3_preprocess(pixels, 224).to(dtype=self.model.dtype, device="cuda")[None]
            sam_input = self.resize.apply_image(pixels) if self.kind == "sam2" else pixels
            sam, resized = self.sam_preprocess(sam_input, model_type=self.kind)
            sam = sam.to(dtype=self.model.dtype, device="cuda")[None]
        with timer.stage("encode"), _autocast(self.precision):
            embedding = self.encode_sam(sam)
        return pixels.shape[:2], beit, sam, resized, embedding

    def segment(self, state, sentence):
        shape, beit, sam, resized, self.embedding = state
        ids = self.tokenizer(sentence, return_tensors="pt")["input_ids"].cuda()
        with _autocast(self.precision):
            logits = self.model.inference(sam, beit, ids, resize_list=[resized], original_size_list=[shape],
                                          multimask_output=False)
        return logits[0] > 0


class Sam3I(Adapter):
    """SAM3-I (evaluation/sam3i.py)."""

    attention = "PyTorch SDPA"

    def __init__(self, precision: str):
        from spatial_sam3.evaluation import sam3i

        self.sam3i, self.precision, self.model = sam3i, precision, sam3i.build_model(ROOT)

    def encode(self, image, timer):
        with timer.stage("preprocess"):
            pixels = self.sam3i.preprocess(image)
        with timer.stage("encode"), _autocast(self.precision):
            return image.size, self.model.backbone.forward_image(pixels)

    def segment(self, state, sentence):
        size, features = state
        with _autocast(self.precision):
            return self.sam3i.ground(self.model, features, size, [sentence])[1][0]


MODELS = {
    # name: (label, builder, trained parameters as published)
    "sam3": ("SAM 3", lambda p: Sam3("sam3", p), "–"),
    "sam3sp": ("SAM3-Sp (ours)", lambda p: Sam3("sam3sp", p), "0.50M"),
    "sam3i": ("SAM3-I", Sam3I, "≈312M [3]"),
    "ssp-sam-336": ("SSP-SAM-336", lambda p: SspSam(336, p), "18.73M [1]"),
    "ssp-sam-224": ("SSP-SAM-224", lambda p: SspSam(224, p), "18.37M [1]"),
    "evf-sam": ("EVF-SAM", lambda p: EvfSam("ori", p), "≈678M [2]"),
    "evf-sam2": ("EVF-SAM2", lambda p: EvfSam("sam2", p), "≈674M [2]"),
}


PUBLISHED_VAL = {
    "ssp-sam-336": "gIoU .794, .712, .723; cIoU .771, .660, .683 [1]",
    "ssp-sam-224": "gIoU .779, .691, .697; cIoU .751, .639, .653 [1]",
    "evf-sam": "cIoU .821, .752, .768 [2]",
    "evf-sam2": "cIoU .827, .763, .770 [2]",
}


def gpu_state() -> dict:
    query = "name,driver_version,memory.used,utilization.gpu,clocks.sm,clocks.max.sm,power.limit,temperature.gpu"
    smi = lambda *a: subprocess.run(["nvidia-smi", *a], capture_output=True, text=True, check=True).stdout.strip()  # noqa: E731
    return {"gpu": smi(f"--query-gpu={query}", "--format=csv"),
            "processes": smi("--query-compute-apps=pid,name,used_memory", "--format=csv"), "own_pid": os.getpid()}


def second_sentences(sample: pd.DataFrame, expressions: pd.DataFrame) -> list[str]:
    """For each sample row, another expression on the same image (same dataset if it has one);
    the row's own expression if the image has no other."""
    by_image = {i: g for i, g in expressions[expressions["image_id"].isin(sample["image_id"])].groupby("image_id")}
    out = []
    for r in sample.itertuples(index=False):
        g = by_image[r.image_id]
        other = g[g["sentence"] != r.sentence]
        same = other[other["dataset"] == r.dataset]
        out.append(next((c.iloc[0]["sentence"] for c in (same, other) if len(c)), r.sentence))
    return out


def run_one(adapter: Adapter, path, sentence: str):
    timer = StageTimer()
    torch.cuda.synchronize()
    start = time.perf_counter()
    with timer.stage("load"):
        image = Image.open(path).convert("RGB")
    state = adapter.encode(image, timer)
    with timer.stage("rest"):
        mask = adapter.segment(state, sentence)
    with timer.stage("output"):
        mask = mask.cpu().numpy()
    return time.perf_counter() - start, dict(timer.seconds), mask, state


def run_extra(adapter: Adapter, state, sentence: str) -> float:
    torch.cuda.synchronize()
    start = time.perf_counter()
    adapter.segment(state, sentence).cpu().numpy()
    return time.perf_counter() - start


def select_sample(which: str, expressions: pd.DataFrame) -> pd.DataFrame:
    if which == "val":
        val = expressions[expressions["split"] == "val"]
        return pd.concat([val[val["dataset"] == d].sample(n=CHECK_PER_DATASET, random_state=0) for d in refcoco.EVAL_SPLITS])
    return load_sample().merge(expressions[["dataset", "sent_id", "segmentation"]], on=["dataset", "sent_id"],
                               how="left", validate="one_to_one")


@torch.inference_mode()
def run(name: str, precision: str, which: str, limit: int | None) -> None:
    before = gpu_state()
    expressions = refcoco.load_expressions()
    sample = select_sample(which, expressions)
    sample["second"] = second_sentences(sample, expressions)
    if limit:
        sample = sample.groupby("dataset", sort=False).head(-(-limit // sample["dataset"].nunique())).head(limit)
    adapter = MODELS[name][1](precision)
    rows, warm = [], sample.head(WARMUP)
    adapter.prepare(sample.iloc[0]["dataset"])
    for r in warm.itertuples(index=False):
        *_, state = run_one(adapter, refcoco.image_path(r.file_name), r.sentence)
        run_extra(adapter, state, r.second)
    del state
    torch.cuda.reset_peak_memory_stats()
    during = gpu_state()
    dataset = sample.iloc[0]["dataset"]
    for r in sample.itertuples(index=False):
        if r.dataset != dataset:
            dataset = r.dataset
            adapter.prepare(dataset)
        total, stages, mask, state = run_one(adapter, refcoco.image_path(r.file_name), r.sentence)
        extra = run_extra(adapter, state, r.second)
        del state
        gt = refcoco.decode_mask(r.segmentation, r.height, r.width).astype(bool)
        inter, union = int((mask & gt).sum()), int((mask | gt).sum())
        rows.append({"dataset": r.dataset, "sent_id": int(r.sent_id), "relation": r.relation, "total": total,
                     **stages, "extra": extra, "inter": inter, "union": union, "iou": inter / union})
    df = pd.DataFrame(rows)
    result = {
        "model": name, "precision": precision, "sample": which, "n": len(df), "warmup": len(warm),
        "accuracy": {"all": accuracy(df), **{d: accuracy(g) for d, g in df.groupby("dataset", sort=False)}},
        "total": _stats(df["total"]), "extra": _stats(df["extra"]), "stages": {s: _stats(df[s]) for s in STAGES},
        "peak_memory_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_memory_reserved_bytes": torch.cuda.max_memory_reserved(),
        "parameters": sum(p.numel() for p in adapter.model.parameters()),
        "parameters_by_module": {n: sum(p.numel() for p in m.parameters()) for n, m in adapter.model.named_children()},
        "attention": adapter.attention, "torch": torch.__version__, "pillow": Image.__version__,
        "host": platform.node(), "slurm_job": os.environ.get("SLURM_JOB_ID"), "cpus": len(os.sched_getaffinity(0)),
        "finished": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "gpu_before_load": before, "gpu_after_warmup": during, "gpu_after_run": gpu_state(),
        "records": df.round(6).to_dict(orient="records"),
    }
    print(json.dumps({k: v for k, v in result.items() if k != "records"}, indent=1))
    if not limit:
        everything = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
        everything[f"{name}/{precision}" + ("/val" if which == "val" else "")] = result
        OUT_JSON.write_text(json.dumps(everything, indent=1))


def accuracy(df: pd.DataFrame) -> dict:
    return {"n": len(df), "gIoU": float(df["iou"].mean()), "cIoU": float(df["inter"].sum() / df["union"].sum())}


def report() -> None:
    """Rewrite the tables of the .md; the hand-written '## Caveats' section between them is kept.
    Needs the expressions table, so run it on art2."""
    results = json.loads(OUT_JSON.read_text())
    ours = pd.DataFrame(results["sam3sp/fp16"]["records"]).set_index(["dataset", "sent_id"])["iou"]
    expressions = refcoco.load_expressions()
    train_images = set(expressions.loc[expressions["split"] == "train", "image_id"])
    images = expressions.set_index(["dataset", "sent_id"])["image_id"].reindex(ours.index)
    unseen = ~images.isin(train_images).to_numpy()
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(ours), (BOOTSTRAP, len(ours)))
    ms = lambda s: f"{1000 * s:.0f}"  # noqa: E731
    per_dataset = lambda acc: [f"{acc[d]['gIoU']:.3f} / {acc[d]['cIoU']:.3f}" for d in refcoco.EVAL_SPLITS]  # noqa: E731
    main_rows, stage_rows, set_rows, check_rows = [], [], [], []
    for name, (label, _, trained) in MODELS.items():
        check = results.get(f"{name}/fp16/val")
        if check is not None:
            check_rows.append([label, *per_dataset(check["accuracy"]), PUBLISHED_VAL.get(name, "–")])
        for precision in ("fp16", "fp32"):
            r = results.get(f"{name}/{precision}")
            if r is None:
                continue
            acc, tag = r["accuracy"], label if precision == "fp16" else f"{label}, fp32"
            if precision == "fp16":
                main_rows.append([
                    label, f"{acc['all']['gIoU']:.3f}", f"{acc['all']['cIoU']:.3f}", ms(r["total"]["median"]),
                    ms(r["total"]["p90"]), ms(r["extra"]["median"]), f"{r['peak_memory_allocated_bytes'] / 2**30:.1f}",
                    f"{r['parameters'] / 1e6:.0f}M", trained, precision])
            stage_rows.append([tag, ms(r["total"]["mean"]), *(f"{1000 * r['stages'][s]['median']:.1f}" for s in STAGES)])
            iou = pd.DataFrame(r["records"]).set_index(["dataset", "sent_id"])["iou"].reindex(ours.index)
            delta = (ours - iou).to_numpy()
            lo, hi = np.percentile(delta[draws].mean(1), [2.5, 97.5])
            set_rows.append([tag, *per_dataset(acc), f"{iou.to_numpy()[unseen].mean():.3f}",
                             "–" if f"{name}/{precision}" == "sam3sp/fp16" else f"{delta.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"])

    def table(header: list[str], rows: list[list[str]]) -> str:
        return "\n".join("| " + " | ".join(r) + " |" for r in [header, ["---"] * len(header), *rows])

    old = OUT_MD.read_text() if OUT_MD.exists() else ""
    caveats = old[old.index("## Caveats"):old.index("## Details")].strip() if "## Caveats" in old else "## Caveats"
    text = "\n\n".join([
        "# Same-GPU comparison with published RES models",
        table(["model", "gIoU", "cIoU", "median ms", "p90 ms", "extra ms per additional expression", "peak memory (GiB)",
               "total params", "trained params", "precision"], main_rows),
        caveats,
        "## Details",
        "Median time per stage (ms), and mean total:",
        table(["model", "mean total", *STAGES], stage_rows),
        "gIoU / cIoU per dataset (100 expressions each); gIoU on the expressions whose image is in no RefCOCO/+/g train "
        "split; gIoU of SAM3-Sp minus the model's on all 300 (95% paired bootstrap):",
        table(["model", *refcoco.EVAL_SPLITS, f"gIoU, image in no train split (n = {unseen.sum()})", "SAM3-Sp minus model"],
              set_rows),
        f"Setup check: gIoU / cIoU on {CHECK_PER_DATASET} random expressions from each whole val split (non-spatial "
        "included), next to the published whole-split numbers:",
        table(["model", *refcoco.EVAL_SPLITS, "published val (RefCOCO, RefCOCO+, RefCOCOg)"], check_rows),
    ])
    OUT_MD.write_text(text + "\n")
    print(text)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("model", choices=list(MODELS))
    p.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    p.add_argument("--sample", choices=("spatial", "val"), default="spatial")
    p.add_argument("--limit", type=int, help="smoke test on this many expressions; nothing is written")
    sub.add_parser("report")
    args = ap.parse_args()
    if args.command == "run":
        run(args.model, args.precision, args.sample, args.limit)
    else:
        report()


if __name__ == "__main__":
    main()
