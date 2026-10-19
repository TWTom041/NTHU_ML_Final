# Plain SAM3 on Ref-L4 val (fp16, prediction = top-1 query, full caption as prompt)

Ref-L4 GT is a box: **box** metrics compare the top-1 query's box with the GT box on every row; **mask** metrics compare the top-1 mask with the COCO instance mask on COCO-sourced rows only (`n mask`). Acc@0.5 counts IoU ≥ 0.5; mAcc@.5:.95 follows Ref-L4 (IoU > t).

## By relation type and image source

| source | subset | n | box gIoU | box cIoU | box Acc@0.5 | box mAcc@.5:.95 | n mask | mask gIoU | mask cIoU | mask Acc@0.5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | spatial | 10202 | 0.607 | 0.408 | 0.628 | 0.543 | 6852 | 0.573 | 0.459 | 0.638 |
| all | relative | 6081 | 0.578 | 0.348 | 0.593 | 0.510 | 3953 | 0.530 | 0.406 | 0.588 |
| all | ordinal | 570 | 0.525 | 0.469 | 0.535 | 0.454 | 425 | 0.487 | 0.347 | 0.534 |
| all | absolute | 3551 | 0.671 | 0.496 | 0.702 | 0.614 | 2474 | 0.658 | 0.557 | 0.735 |
| all | non-spatial | 3218 | 0.667 | 0.538 | 0.702 | 0.599 | 1631 | 0.617 | 0.543 | 0.689 |
| coco | spatial | 6852 | 0.631 | 0.526 | 0.647 | 0.566 | 6852 | 0.573 | 0.459 | 0.638 |
| coco | relative | 3953 | 0.590 | 0.480 | 0.598 | 0.519 | 3953 | 0.530 | 0.406 | 0.588 |
| coco | ordinal | 425 | 0.536 | 0.400 | 0.541 | 0.463 | 425 | 0.487 | 0.347 | 0.534 |
| coco | absolute | 2474 | 0.712 | 0.618 | 0.743 | 0.657 | 2474 | 0.658 | 0.557 | 0.735 |
| coco | non-spatial | 1631 | 0.693 | 0.643 | 0.720 | 0.624 | 1631 | 0.617 | 0.543 | 0.689 |
| o365 | spatial | 3350 | 0.558 | 0.349 | 0.590 | 0.496 | 0 | — | — | — |
| o365 | relative | 2128 | 0.555 | 0.284 | 0.586 | 0.492 | 0 | — | — | — |
| o365 | ordinal | 145 | 0.491 | 0.504 | 0.517 | 0.426 | 0 | — | — | — |
| o365 | absolute | 1077 | 0.574 | 0.433 | 0.607 | 0.513 | 0 | — | — | — |
| o365 | non-spatial | 1587 | 0.639 | 0.513 | 0.684 | 0.573 | 0 | — | — | — |

## Spatial subset slices (all sources)

| slice | subset | n | box gIoU | box cIoU | box Acc@0.5 | box mAcc@.5:.95 | n mask | mask gIoU | mask cIoU | mask Acc@0.5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| truncated at 32 tokens | False | 6097 | 0.601 | 0.381 | 0.626 | 0.534 | 3219 | 0.574 | 0.449 | 0.640 |
| truncated at 32 tokens | True | 4105 | 0.616 | 0.482 | 0.631 | 0.555 | 3633 | 0.573 | 0.468 | 0.637 |
| relation term in SAM3 context | yes | 9907 | 0.605 | 0.408 | 0.626 | 0.540 | 6592 | 0.571 | 0.455 | 0.636 |
| relation term in SAM3 context | no | 295 | 0.676 | 0.408 | 0.712 | 0.630 | 260 | 0.625 | 0.558 | 0.700 |
| size | small | 1999 | 0.507 | 0.182 | 0.536 | 0.444 | 484 | 0.455 | 0.195 | 0.488 |
| size | medium | 5613 | 0.593 | 0.356 | 0.611 | 0.527 | 4602 | 0.544 | 0.359 | 0.607 |
| size | large | 2590 | 0.715 | 0.441 | 0.735 | 0.654 | 1766 | 0.682 | 0.616 | 0.759 |
