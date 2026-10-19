# Track A rules-only vs plain SAM3 — dev

| dataset | relation | method | n | gIoU | cIoU | Acc@0.5 | rules used |
|---|---|---|---:|---:|---:|---:|---:|
| refcoco | absolute | rules | 3961 | 0.603 | 0.564 | 0.669 | 0.736 |
| refcoco | absolute | rules abs+ord | 3961 | 0.603 | 0.564 | 0.669 | 0.736 |
| refcoco | absolute | SAM3 | 3961 | 0.660 | 0.608 | 0.739 | 0.000 |
| refcoco | non-spatial | rules | 449 | 0.596 | 0.573 | 0.657 | 0.000 |
| refcoco | non-spatial | rules abs+ord | 449 | 0.596 | 0.573 | 0.657 | 0.000 |
| refcoco | non-spatial | SAM3 | 449 | 0.596 | 0.573 | 0.657 | 0.000 |
| refcoco | ordinal | rules | 771 | 0.471 | 0.382 | 0.514 | 0.703 |
| refcoco | ordinal | rules abs+ord | 771 | 0.471 | 0.382 | 0.514 | 0.703 |
| refcoco | ordinal | SAM3 | 771 | 0.497 | 0.353 | 0.547 | 0.000 |
| refcoco | relative | rules | 497 | 0.373 | 0.272 | 0.414 | 0.372 |
| refcoco | relative | rules abs+ord | 497 | 0.361 | 0.251 | 0.402 | 0.000 |
| refcoco | relative | SAM3 | 497 | 0.361 | 0.251 | 0.402 | 0.000 |
| refcoco+ | absolute | rules | 62 | 0.415 | 0.453 | 0.452 | 0.629 |
| refcoco+ | absolute | rules abs+ord | 62 | 0.415 | 0.453 | 0.452 | 0.629 |
| refcoco+ | absolute | SAM3 | 62 | 0.399 | 0.423 | 0.452 | 0.000 |
| refcoco+ | non-spatial | rules | 1004 | 0.525 | 0.462 | 0.552 | 0.000 |
| refcoco+ | non-spatial | rules abs+ord | 1004 | 0.525 | 0.462 | 0.552 | 0.000 |
| refcoco+ | non-spatial | SAM3 | 1004 | 0.525 | 0.462 | 0.552 | 0.000 |
| refcoco+ | ordinal | rules | 33 | 0.340 | 0.234 | 0.303 | 0.515 |
| refcoco+ | ordinal | rules abs+ord | 33 | 0.340 | 0.234 | 0.303 | 0.515 |
| refcoco+ | ordinal | SAM3 | 33 | 0.173 | 0.152 | 0.152 | 0.000 |
| refcoco+ | relative | rules | 755 | 0.325 | 0.245 | 0.362 | 0.352 |
| refcoco+ | relative | rules abs+ord | 755 | 0.267 | 0.197 | 0.298 | 0.000 |
| refcoco+ | relative | SAM3 | 755 | 0.267 | 0.197 | 0.298 | 0.000 |
| refcocog | absolute | rules | 625 | 0.594 | 0.497 | 0.666 | 0.725 |
| refcocog | absolute | rules abs+ord | 625 | 0.594 | 0.497 | 0.666 | 0.725 |
| refcocog | absolute | SAM3 | 625 | 0.656 | 0.584 | 0.739 | 0.000 |
| refcocog | non-spatial | rules | 547 | 0.662 | 0.601 | 0.750 | 0.000 |
| refcocog | non-spatial | rules abs+ord | 547 | 0.662 | 0.601 | 0.750 | 0.000 |
| refcocog | non-spatial | SAM3 | 547 | 0.662 | 0.601 | 0.750 | 0.000 |
| refcocog | ordinal | rules | 89 | 0.567 | 0.483 | 0.640 | 0.719 |
| refcocog | ordinal | rules abs+ord | 89 | 0.567 | 0.483 | 0.640 | 0.719 |
| refcocog | ordinal | SAM3 | 89 | 0.556 | 0.503 | 0.640 | 0.000 |
| refcocog | relative | rules | 1072 | 0.506 | 0.393 | 0.573 | 0.431 |
| refcocog | relative | rules abs+ord | 1072 | 0.482 | 0.369 | 0.537 | 0.000 |
| refcocog | relative | SAM3 | 1072 | 0.482 | 0.369 | 0.537 | 0.000 |
