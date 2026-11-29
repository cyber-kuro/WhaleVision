# Stress Test: Boats, Foam and Calm Water

Written 2026-11-25 **before** any model scored these patches. The patches had been viewed, and
Experiment 2 arm 1 and its diagnosis had been seen.

**Question:** On real ocean imagery from other scenes, how often does the fine-tuned ResNet-18
call a boat, foam or plain water a whale?

## Data: test only
- The 53 patches in `data/hard_negatives.csv` (PR #26): 21 boats, 12 "whitecaps", 20 calm. Rebuilt
  from the public Maxar Open Data tiles (CC BY-NC 4.0) at the listed pixel positions.
- All 53 are treated as non-whale. No patch is used for training, validation or choosing a
  threshold.

## Models
- Arm 1 settings, unchanged: pretrained ResNet-18, all layers trained, learning rate 0.0001,
  batch 16, 15 epochs, best validation-F1 epoch.
- Five models: one per Experiment 1 fold, seed 42. Each uses its own validation threshold (the
  0.90 recall rule) and its own detector settings. The models are saved.

## Measured, per model and category
1. **Primary:** patches whose center 64 px crop scores at or above the threshold.
2. **Pipeline:** patches where the detector makes at least one candidate, and patches where
   ResNet-18 keeps at least one of them.

Every model is reported, with the range. The model's whales found on its own held-out fold is
reported beside it. There is no pass mark. Nothing is tuned or rerun after seeing the scores.

## Limits
- No whales in these scenes, so recall cannot be measured. A low count may only mean the model
  rejects unfamiliar imagery.
- 3 acquisitions and 5 tiles. Every boat is from one Maui acquisition.
- Most "whitecaps" look like shoreline surf, and two patches overlap, so this does not test
  open-ocean whitecaps.
- Whale absence was judged by eye by one person.
- Sensor processing and pixel size differ from the training images, whose pixel size is unknown.

## Results (2026-11-25, Colab T4)
| Model (fold) | Threshold | Own whales found | Boats, of 21 | "Whitecaps", of 12 | Calm, of 20 |
| --- | ---: | --- | ---: | ---: | ---: |
| 0 | 0.80 | 47 of 49 | 0 | 1 | 0 |
| 1 | 0.80 | 44 of 49 | 21 | 9 | 6 |
| 2 | 0.70 | 48 of 48 | 6 | 4 | 0 |
| 3 | 0.55 | 47 of 48 | 0 | 3 | 0 |
| 4 | 0.95 | 43 of 48 | 15 | 2 | 2 |

Columns 4 to 6 count center crops called whale (primary measure).

| Pipeline, models 0 to 4 | Detector flagged | Kept by ResNet-18 |
| --- | --- | --- |
| Boats, of 21 | 21, 21, 18, 18, 21 | 0, 21, 5, 0, 13 |
| "Whitecaps", of 12 | 9, 9, 8, 8, 9 | 0, 8, 0, 0, 0 |
| Calm, of 20 | 18, 17, 16, 16, 17 | 0, 6, 0, 0, 2 |

Boats were not reliably rejected: 0 to 21 of 21, depending on the model. All five are reported;
the models with 0 must not be selected. The detector also flagged most calm patches here.
