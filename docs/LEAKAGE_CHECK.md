# Scene Leakage Check

Written 2026-11-25 before the rerun below.

**Concern.** The 228 Zenodo tiles come from about 13 satellite scenes, but folds use 63 inferred groups,
so tiles from one scene may sit in training and test. That would make whale recall optimistic.

**Evidence, before the rerun.** File numbers partly follow scenes: neighbouring-numbered tiles differ in
median water colour by 10 (0-255 units) against 21 for random pairs, and 46% are within 8 against 11%.
Of 221 neighbouring pairs, 109 fall in different folds, and 19 of those are within 8 in colour.

**Stricter groups** (`data/processed/strict_groups.json`): the 63 groups, also joined when
neighbouring file numbers in one folder are within 8 in median water colour. Result: 44 groups (largest
54, 45, 28, 24, 17 tiles).

**Rerun.** Version C, seed 42, every other setting unchanged, five folds built from the stricter groups
(`--groups`). Detector settings and candidates are re-chosen on each new training set.

**How to read it.** Compare whales found and false alarms with the detector alone on the same folds, and
with the original C runs (223–230 whales, 7–12 false alarms). A clearly lower recall would mean the
original numbers were inflated by shared scenes. Folds differ, so a few whales either way is noise.

## Results (2026-11-25, Colab T4, seed 42)
| | Original folds (3 runs) | Stricter folds |
| --- | --- | --- |
| Detector alone: whales found, false alarms | 233, 53 | 229, 50 |
| Version C: whales found, of 242 | 223–230 | **224** |
| Version C: false alarms | 7–12 | **9** |
| Boats called whale, of 245 | 6–14 | 10 |
| Transplanted whales recognized, of 242 | 228–238 | 237 |

Per fold (stricter): whales 46/56, 48/49, 44/46, 43/46, 43/45.

**Reading:** with likely same-scene tiles kept together, C found 224 whales, inside the range of the
original runs, and kept 224 of the 229 whales the detector found (98%). Shared scenes did not visibly
inflate the results. Limit: groups come from file numbers and water colour, not true scene IDs, and the
stricter run is a single seed. A Mac run of the same check was stopped unfinished; it is not used.
