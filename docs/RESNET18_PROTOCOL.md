# Experiment 2: Pretrained ResNet-18 Protocol

Written 2026-11-24 **after** seeing Experiment 1 (`COMPARISON_PROTOCOL.md`) and **before** any
ResNet-18 run. The same images were tested in Experiment 1, so this is a follow-up, not an
independent test.

**Question:** Does a pretrained ResNet-18 keep more whales than the small CNN, especially in
group 1, and does it beat the simple score filter?

## Kept identical to Experiment 1
Images, groups, folds, detector selection, candidates, training rows, 64 px crops, pixel
normalization, augmentation, batch 16, 15 epochs, best epoch by `fit()` on validation, the 0.90
validation-recall threshold rule, and seeds 42, 0, 1.

The script stops unless the detector and score-filter totals equal Experiment 1 (233 whales and
53 false alarms; 224 and 40).

## Changed
- Model: `build_resnet18(pretrained=True)`, all layers trained.
- Learning rate 0.0001 instead of 0.001, a common fine-tuning value. Not tuned.
- Runs on a GPU.
- If no threshold reaches 0.90 validation recall, every candidate is kept (threshold 0).

Crops are already centered near 0 with water variation near 1, so ImageNet mean/std scaling is
**not** added.

## Arms
1. **Primary:** pretrained ResNet-18.
2. **Secondary:** the same network without pretrained weights. This separates "pretrained" from
   "bigger". Run only if time allows, and report it if it is run.
3. **Two-stage (secondary):** added 2026-11-24, after the primary script was set up and before any
   ResNet-18 result had been seen. Run with `compare_two_stage.py`. Pretrained weights; everything
   else as in arm 1 except:
   - Stage 1, "head only": every layer frozen except the new last layer, BatchNorm statistics held
     fixed, 5 epochs, learning rate 0.001.
   - Stage 2, "fine-tuned": starts from the best stage 1 epoch, all layers trained, BatchNorm
     updating, 10 epochs, learning rate 0.0001. A new Adam optimizer is used.
   - Each stage keeps its own best validation-F1 epoch, chooses its own threshold, and is tested
     on every fold. Both are reported; the better one is not selected.

Arm 1 stays the primary result. Arms 2 and 3 use the same "helps" rule, and more arms means more
chances to pass by luck, so a pass in only a secondary arm is reported as exploratory.

## Decided in advance
- ResNet-18 **helps** only if, for **all three seeds**, pooled whales found ≥ 224 **and** pooled
  false alarms < 40. That means beating the score filter on false alarms without losing whales.
- Otherwise report that it did not clearly help, with the numbers.
- Also report group 1 separately (small CNN: 11, 14 and 17 of 49).
- All seeds and folds are reported. No setting is changed and rerun after seeing results.

## Limits
The same as Experiment 1. In particular, there are only 53 detector false alarms, every tile
contains a whale, and the images are small and mostly calm.

## Changes after the first run
Arm 1 finished on 2026-11-25 UTC: 228, 230 and 225 whales found with 9, 9 and 8 false alarms
(seeds 42, 0, 1). It met the "helps" rule.

- **Score saving.** Both scripts now also save each test candidate's whale probability. Training,
  thresholds and counts are unchanged. Arm 1 ran before this, so its scores were not saved.
- **Diagnosis (exploratory).** `diagnose.py` retrains arm 1 with the same settings to see which
  detector false alarms are removed, grouped by how much of a marked whale box lies inside the
  crop: none, under half, or at least half. Planned after seeing arm 1 and after finding that 46
  of the 53 false-alarm crops touch a whale box. The reported arm 1 result does not change, and
  the rerun's totals may differ slightly on a GPU.

  Diagnosis result: the rerun found 230, 230 and 228 whales with 13, 15 and 9 false alarms
  (seeds 42, 0, 1), so it also met the rule. **Across both runs: 225 to 230 whales and 8 to 15
  false alarms.** False alarms removed (seeds 42, 0, 1):

  | Whale box inside the crop | Total | Removed |
  | --- | ---: | --- |
  | None | 7 | 7, 7, 7 |
  | Under half | 27 | 25, 25, 26 |
  | At least half | 19 | 8, 6, 11 |
