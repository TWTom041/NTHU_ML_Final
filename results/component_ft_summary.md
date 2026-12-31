# LoRA on one component at a time (multi-positive loss, budget 262,144, best lr per component)

| method | lr | rank / params | ord+rel gIoU | ord+rel instance choice | refcoco abs | refcoco ord | refcoco rel | refcoco non | refcoco+ abs | refcoco+ ord | refcoco+ rel | refcoco+ non | refcocog abs | refcocog ord | refcocog rel | refcocog non |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| plain SAM3 | — | — | 0.415 | 0.600 | 0.660 | 0.497 | 0.361 | 0.596 | 0.399 | 0.173 | 0.267 | 0.525 | 0.656 | 0.556 | 0.482 | 0.662 |
| text | 0.0003 | 1 / 247,040 | 0.497 | 0.640 | 0.753 | 0.621 | 0.436 | 0.644 | 0.458 | 0.196 | 0.332 | 0.548 | 0.706 | 0.624 | 0.549 | 0.673 |
| fusion | 0.001 | 9 / 248,832 | 0.486 | 0.646 | 0.740 | 0.601 | 0.430 | 0.636 | 0.558 | 0.214 | 0.344 | 0.566 | 0.681 | 0.549 | 0.532 | 0.654 |
| decoder | 0.001 | 8 / 260,296 | 0.447 | 0.620 | 0.693 | 0.548 | 0.377 | 0.607 | 0.451 | 0.173 | 0.293 | 0.541 | 0.672 | 0.541 | 0.517 | 0.666 |
| scoring | 0.001 | 46 / 259,072 | 0.444 | 0.613 | 0.693 | 0.544 | 0.366 | 0.626 | 0.428 | 0.212 | 0.319 | 0.549 | 0.678 | 0.554 | 0.495 | 0.661 |
