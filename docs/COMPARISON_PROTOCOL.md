# Detector vs Detector + CNN: Protocol

Written 2026-11-24, **before** any comparison run. Changes after the first run must be listed
at the bottom.

**Question:** Can a deep-learning classifier reduce the detector's false positives while
preserving whale recall?

## Data
- The 228 labeled 128×128 right whale images in `data/README.md` (242 whale boxes).
- 5-fold grouped cross-validation over the inferred groups, seed 42. Each image is tested
  exactly once. For fold i: test = i, validation = i+1, train = the other three.
- The earlier fixed test set is not used as a separate set, because it has been viewed.

## Stage 1: detector
- Candidate settings: kernel 31, 51, 81; pooled quantile 0.98, 0.99, 0.995, 0.998, 0.999;
  minimum area 4 or 9 px. The cutoff is the pooled quantile of the **train** anomaly maps and
  is applied as a fixed threshold, so an image may have no candidates.
- Choose on train only: fewest candidates among settings with whale recall ≥ 0.95; if none,
  the highest recall, then fewest candidates.
- A candidate is a whale (1) when its center is within 24 px of a whale box center, using
  `label_candidates()`; otherwise non-whale (0).

## Stage 2: CNN
- `BaselineCNN`, Adam, learning rate 0.001, batch 16, 15 epochs, cross-entropy, train-only
  augmentation, 64 px crops, default pixel normalization. Best epoch by `fit()` on validation.
- Trained on the train folds' annotated whale crops, background crops, and detector candidates.
  Validated on validation-fold candidates only.
- Threshold: `select_threshold_for_min_recall(min_recall=0.90)` on validation candidates.
- Seeds 42, 0 and 1. All three are reported; none is selected.

## Comparisons, on the same test candidates
1. Detector alone.
2. Detector + anomaly-score filter: the cutoff on `anomaly_score` is chosen on validation with
   the same 0.90 recall rule. This checks whether a CNN is needed at all.
3. Detector + CNN.

## Reported
Whales found (boxes with at least one kept candidate) of 242, false alarms (kept non-whale
candidates), pooled over folds, plus per-fold values. Whales the detector never flagged count
as missed in every row.

## Known limits
Small, mostly calm tiles; every tile contains a whale, unlike a real scene; inferred groups, so
scenes may cross folds; incomplete labels; seven pairs of images share a whale; images not
confirmed as original satellite crops.

## Results (2026-11-24)
| Method | Whales found of 242 | False alarms |
| --- | ---: | ---: |
| Detector alone | 233 | 53 |
| Detector + score filter | 224 | 40 |
| Detector + CNN, seed 42 | 188 | 27 |
| Detector + CNN, seed 0 | 189 | 32 |
| Detector + CNN, seed 1 | 194 | 29 |

The small CNN removed false alarms but lost too many whales, mostly in test group 1
(11, 14 and 17 of 49). It did not clearly help.

## Changes after the first run
None.
