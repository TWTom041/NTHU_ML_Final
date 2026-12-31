"""Command-line interface (SPEC P2).

    uv run spatial-sam3 segment img.jpg "the tree on the left" -o mask.png [--overlay overlay.png] [--device cpu]
"""

import argparse
import sys
import time

import numpy as np
from PIL import Image, ImageFilter

from spatial_sam3 import methods

OVERLAY_COLOR = np.array([255, 40, 40], dtype=np.float32)
OVERLAY_ALPHA = 0.5


def overlay(image: Image.Image, mask: np.ndarray) -> Image.Image:
    """Image with the mask tinted red and outlined."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    out = rgb.copy()
    out[mask] = (1 - OVERLAY_ALPHA) * rgb[mask] + OVERLAY_ALPHA * OVERLAY_COLOR
    m = Image.fromarray(mask.astype(np.uint8) * 255)
    edge = (np.asarray(m.filter(ImageFilter.MaxFilter(5))) > 0) & ~(np.asarray(m.filter(ImageFilter.MinFilter(5))) > 0)
    out[edge] = OVERLAY_COLOR
    return Image.fromarray(out.round().astype(np.uint8))


def segment(args: argparse.Namespace) -> int:
    image = Image.open(args.image).convert("RGB")
    method = methods.build(args.method, args.device)
    start = time.perf_counter()
    pred = method.predict(image, args.prompt)
    mask = pred.union().cpu().numpy()
    seconds = time.perf_counter() - start
    Image.fromarray(mask.astype(np.uint8) * 255).save(args.output)
    if args.overlay:
        overlay(image, mask).save(args.overlay)
    scores = ", ".join(f"{float(s):.3f}" for s in pred.scores)
    print(
        f"method={args.method} route={pred.route} masks={len(pred.masks)} scores=[{scores}] "
        f"area={int(mask.sum())}px time={seconds:.3f}s -> {args.output}",
        file=sys.stderr,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="spatial-sam3", description="Spatially grounded SAM3 segmentation.")
    sub = parser.add_subparsers(dest="command", required=True)
    seg = sub.add_parser(
        "segment",
        help="segment the object(s) a prompt refers to",
        description="Write the selected mask (union if several) as a binary PNG.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="methods:\n" + "\n".join(f"  {name:<10} {spec.description}" for name, spec in methods.REGISTRY.items()),
    )
    seg.add_argument("image", help="input image path")
    seg.add_argument("prompt", help='referring expression, e.g. "the tree on the left"')
    seg.add_argument("-o", "--output", required=True, help="output mask PNG (255 = selected)")
    seg.add_argument("--overlay", help="optional overlay PNG (mask tinted red on the image)")
    seg.add_argument(
        "--method",
        choices=list(methods.REGISTRY),
        default=methods.DEFAULT_METHOD,
        help=f"pipeline (default: {methods.DEFAULT_METHOD}, the declared final pipeline, "
        "selected on dev in results/final_select_dev.md)",
    )
    seg.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda",
        help="cuda: fp16 on an NVIDIA GPU (default); cpu: fp32, slow, and not for the methods with a reranker",
    )
    args = parser.parse_args(argv)
    if args.command == "segment":
        return segment(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
