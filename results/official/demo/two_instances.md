# Demo check — two same-category instances, `the <X> on the left/right`

30 dev images (seed 0) with exactly two non-crowd instances of one COCO category (each ≥ 2% of the image, boxes horizontally disjoint). Pass = union-mask IoU ≥ 0.5 with the named instance and < 10% of the other instance covered.

| method | side | cases | pass_rate | mean_iou |
|---|---|---:|---:|---:|
| sam3 | left | 30 | 0.867 | 0.760 |
| rules | left | 30 | 0.767 | 0.655 |
| rules-rel | left | 30 | 0.867 | 0.760 |
| sam3sp | left | 30 | 0.900 | 0.812 |
| lvft-ordrel | left | 30 | 0.867 | 0.760 |
| final | left | 30 | 0.900 | 0.812 |
| sam3 | right | 30 | 0.967 | 0.838 |
| rules | right | 30 | 0.833 | 0.749 |
| rules-rel | right | 30 | 0.967 | 0.838 |
| sam3sp | right | 30 | 0.967 | 0.871 |
| lvft-ordrel | right | 30 | 0.967 | 0.838 |
| final | right | 30 | 0.967 | 0.871 |

## Demo case (first sampled): COCO image 552354 (`COCO_train2014_000000552354.jpg`), category `chair`

Overlays: `demo_<method>_<side>.png`, GT `demo_gt_<side>.png`; first 8 cases (`on the left`, GT + every method): `gallery_left.png`.

| method | prompt | route | iou | other_cover | pass |
|---|---|---|---:|---:|---|
| sam3 | the chair on the left | sam3 | 0.506 | 0.000 | True |
| rules | the chair on the left | rules | 0.503 | 0.000 | True |
| rules-rel | the chair on the left | sam3 | 0.506 | 0.000 | True |
| sam3sp | the chair on the left | sam3 | 0.813 | 0.000 | True |
| lvft-ordrel | the chair on the left | sam3 | 0.506 | 0.000 | True |
| final | the chair on the left | sam3 | 0.813 | 0.000 | True |
| sam3 | the chair on the right | sam3 | 0.801 | 0.000 | True |
| rules | the chair on the right | rules | 0.801 | 0.000 | True |
| rules-rel | the chair on the right | sam3 | 0.801 | 0.000 | True |
| sam3sp | the chair on the right | sam3 | 0.812 | 0.000 | True |
| lvft-ordrel | the chair on the right | sam3 | 0.801 | 0.000 | True |
| final | the chair on the right | sam3 | 0.812 | 0.000 | True |
