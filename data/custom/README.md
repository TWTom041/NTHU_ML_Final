# D2 custom set (SPEC D2)

Spatial referring expressions on multi-instance COCO scenes where plain SAM3 fails. The assistant drafted them, and the **user verifies them** in a local review tool. Only user-verified items count. The benchmark `custom` refuses to run until `verified.json` holds a complete review, and it never falls back to draft labels.

**Status: VERIFIED** (2026-10-21). The user reviewed the draft and confirmed that all 211 drafted items on 72 images are correct; `verified.json` (all accepted, none edited or rejected) was written from `draft.json` on that confirmation.

## Sources

- **Images**: COCO train2014 images used by no RefCOCO/+/g split (`data/splits/{eval,dev,synth_pool}_images.txt` and every RefCOCO/+/g image id) and not in Ref-L4, with **image id % 10 == 0**. D3 (`geosynth`) uses the other unused ids. Disjointness from all training, dev and evaluation images, and from D3, is asserted by `spatial_sam3.data.splits.check_leakage`.
- **Ground truth**: the COCO `instances_train2014` mask of the item's `ann_id`, copied for the selected images into `annotations.json`.
- **Selection** (`spatial_sam3.data.custom`, `pool` → `mine` → `select`):
  1. The pool has 5,075 unused D2 images. A candidate is an (image, category) pair with 2–6 non-crowd instances that each cover ≥ 1% of the image, no crowd region of that category, and at most 2 smaller instances of it. That gives 402 candidates on 376 images.
  2. Plain SAM3 (top-1, the SPEC §1 baseline, fp16) was run on simple probe prompts with an unambiguous geometric referent: `the X on the left/right`, `the second X from the left`, `the X at the top/bottom`. 378 candidates had probes (357 images). The probe failure rate was 0.281, and 197 candidates failed at least one probe (`wrong` instance / `both` / `miss`).
  3. 74 images were selected. Each has at least one failed probe. Selection prefers 2–5 instances and more failures, with a per-category cap of 14 person images (12 were selected) and 5 images for every other category (37 categories in total).
- **Expressions**: drafted by the assistant (Claude) from previews in which the instances were outlined and numbered, plus box/area facts. The drafting rules:
  - Every expression contains a lexicon-v1 spatial term.
  - Left and right mean the viewer's left and right.
  - An expression must be unambiguous even when the visible look-alikes that COCO did not annotate are counted.
  - Wording is natural and varied, and attributes are allowed, but the spatial phrase has to be needed to pick out the target.
  - Each item records a confidence and a note.

  Two images were skipped because their COCO masks cover whole piles of fruit: 449510 and 275970.

Selection statistic only, not a D2 result: plain SAM3 (top-1) misses 103 of the 211 drafted items at IoU < 0.5. By relation type that is absolute 30/70, ordinal 27/61 and relative 46/80, and by failure kind wrong instance 54, miss 37 and both 12. At least one item fails on 60 of the 72 images (`draft_sam3_check.json`).

Draft counts (lexicon v1 relation type): absolute 70, ordinal 61, relative 80. Confidence: high 104, medium 99, low 8.

## Files

| file | content |
|---|---|
| `annotations.json` | COCO subset of the 74 selected images: `images`, `annotations` (all instances, polygons), `categories`, and `selection` (probe statistics per image) |
| `draft.json` | the assistant's draft, **never evaluated** (format below) |
| `draft_sam3_check.json` | plain SAM3 on the unverified draft, used for selection statistics only and not a D2 result |
| `verified.json` | the review-tool export, which **you** place here. It is the only file the benchmark reads |

### `draft.json`

```json
{"version": "2026-10-21", "status": "DRAFT ...", "images": [{"image_id": 67420, "file_name": "...", "width": 606, "height": 640,
  "probe_category": "donut", "probe_failures": 3, "probes": 3}], "skipped_images": [...],
 "items": [{"item_id": 6742000, "image_id": 67420, "ann_id": 2118761, "category": "donut",
            "sentence": "second cinnamon swirl from the left", "style": "ordinal", "relation": "ordinal",
            "confidence": "medium", "note": "5 roll slices visible, only 3 annotated; ..."}]}
```

- `item_id = image_id * 100 + k`. Drafted items use k < 50 and items added in the review tool use k ≥ 50. Join results on `item_id`, which is stable and unique.
- `style` is the drafter's intended relation type. `relation` is `spatial_sam3.lexicon` applied to the sentence, which is what the evaluation uses.

### `verified.json` (written by the review tool)

```json
{"format": "spatial_sam3 D2 verified v1", "draft_version": "2026-10-21", "exported_at": "...", "reviewer": "...",
 "counts": {"accepted": 0, "rejected": 0, "pending": 0},
 "items": [{"item_id": 6742000, "image_id": 67420, "ann_id": 2118761, "sentence": "...", "status": "accepted|rejected|pending",
            "note": "", "source": "draft|user", "relation_lexicon": "ordinal", "style": "ordinal", "confidence": "medium",
            "draft": {"sentence": "...", "ann_id": 2118761}, "edited": false}]}
```

`spatial_sam3.data.custom.load_expressions()` reads this file and enforces the following:
- **Refuses** (`NotVerifiedError`) if the file is missing, has the wrong `format`, still contains `pending` items, or has no accepted items.
- Checks that each `ann_id` is a non-crowd instance of its image, that the image is a D2 image, and that item ids are unique.
- Keeps only `accepted` items whose (possibly edited) sentence is spatial under lexicon v1.

## Review instructions (for the user)

1. **Get the page onto your machine.** `tools/review/` is self-contained (about 6 MB: `index.html`, `review.js`, `review.css`, `data/items.js`, and `data/img/*.jpg` thumbnails with a 640 px longest side):

   ```bash
   scp -r art1:/home/twtom/hw/ml_final/tools/review ./d2_review
   ```

2. **Open** `d2_review/index.html` in Chrome, Firefox or Edge by double-clicking it (a `file://` URL). It needs no server and no network. If your browser blocks local files, serve the folder instead with `python3 -m http.server 8765 -d d2_review` and open http://127.0.0.1:8765/.
3. **Review each item.** The filled yellow region is the drafted target, and its COCO mask is the ground truth. Other instances of the same category are outlined and numbered. Tick *outline all categories* to see every instance.
   - **Accept** (A) if the expression singles out exactly that instance for a human looking at the image.
   - **Pick another instance** (P), then click the correct outline or a row of the instance table, then **Accept**, if the expression is fine but the target is wrong. A re-targeted item goes back to *pending* until you accept it.
   - **Edit** the text and then **Accept** (Ctrl+Enter in the text box) if the wording is slightly off. A live line under the text shows whether the edited sentence is still spatial under lexicon v1. Accepted non-spatial items are excluded.
   - **Reject** (R) if the item is ambiguous, wrong, or has a bad mask. You can add a note.
   - **Add expression on this image** (N) adds an expression of your own for the current target.
   - Navigate with ←/→ (or K/J). Space jumps to the next pending item. The filter menu lists pending, accepted, rejected, or edited items.
   - Low and medium confidence items and the draft notes point at known doubts, such as COCO annotations that miss look-alike objects.
4. **Save.** Progress is stored in the browser's localStorage automatically. **Export verified.json** downloads the current state at any time. **Import…** reloads an export to resume, for example in another browser.
5. **Hand back** the final export, with no pending items:

   ```bash
   scp ~/Downloads/verified.json art1:/home/twtom/hw/ml_final/data/custom/verified.json
   ```

6. **Check and run** (on art1, from the repo):

   ```bash
   CPUS=2 MEM=8G scripts/art2 uv run python -m spatial_sam3.data.custom status    # verified counts
   CPUS=4 MEM=16G scripts/art2 uv run python -m spatial_sam3.data.prepare          # includes the leakage check
   scripts/eval_official.sh custom sam3,sam3sp,rules-rel,lvft-ordrel
   ```

   `eval_official.sh all ...` skips `custom`, with a message, until the review is complete.

## Rebuilding

```bash
CPUS=4 MEM=24G scripts/art2 uv run python -m spatial_sam3.data.custom pool
CPUS=8 MEM=48G TIME=60 scripts/gpu_slot uv run python -m spatial_sam3.data.custom mine
CPUS=4 MEM=24G scripts/art2 uv run python -m spatial_sam3.data.custom select --n-images 74 --preview-dir DIR
CPUS=4 MEM=16G scripts/art2 uv run python -m spatial_sam3.data.custom review-data      # tools/review/data from draft.json
CPUS=8 MEM=48G TIME=60 scripts/gpu_slot uv run python -m spatial_sam3.data.custom check-draft
```

`select` is deterministic (seed 0). `review-data` rewrites `tools/review/data/`. Changing `draft.json` requires a new `version`, because the browser's saved progress is keyed by it.
