# WhaleVision Experiment Log

| Run | Date | Model / Method | Data Split | Key Settings | Val Recall | Val Precision | Val F1 | Notes |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- |
| 001 | TBD | Statistical baseline | TBD | TBD | - | - | - | Not run yet |
| 002 | TBD | Small CNN | TBD | TBD | - | - | - | Not run yet |
| 003 | TBD | Transfer learning | TBD | TBD | - | - | - | Not run yet |

For every important training run, record:
- Git commit SHA;
- dataset version/split;
- random seed;
- image size;
- model architecture;
- pretrained weights if any;
- optimizer;
- learning rate;
- batch size;
- epochs;
- augmentation;
- loss function;
- best validation metric;
- checkpoint filename;
- error-analysis notes.


## Mock Pipeline Verification — 2026-11-23

Purpose: verify Dev 1's complete training/evaluation software stack before real whale data are available.

```text
Test suite: 19 passed in 6.41s
Manual runner: python -m src.experiments.mock_experiment
Data: synthetic random tensors/labels
Model: baseline CNN
```

Observed mock output included:

```text
TP = 1
FP = 3
FN = 0
TN = 0
Precision = 0.25
Recall = 1.00
F1 = 0.40
```

These values **must not be reported as whale-detection performance**. They are random-data smoke-test outputs only.

Verified artifact types:
- best_model.pt
- predictions.csv
- metrics.json
- config.json
- history.json
- confusion_matrix.png
- loss_history.png
- f1_history.png


## Dev 2 Toy Demo: Calm vs Whitecaps — 2026-11-24

Purpose: show detector behavior on drawn scenes. **Illustration, not a benchmark.**

| Setting | Value |
| --- | --- |
| Commit | `2bc803d` |
| Command | `python -m src.anomaly_detection.toy_demo` |
| Data | 900×900 drawn scenes, 6 whales each, seeds 7, 1, 2, 3, 4 |
| Detector | kernel 51, quantile 0.999, minimum area 6 px, epsilon 1e-8 |
| Match rule | whale counts as found if any candidate is within 40 px |
| Tests | 53 passed |

| Condition | Whales found | Unmatched candidates per scene |
| --- | ---: | ---: |
| Calm | 20 of 30 | 25.2 |
| 70 whitecaps | 6 of 30 | 57.2 |

Notes:
- The 40 px rule is lenient: a whitecap beside a whale can count as a find.
- The first scene design drew objects at 0.3 m/px (about 48 px whales in a 51 px window) and
  found 0 of 6 calm whales at this quantile. Objects were redrawn at 0.5 m/px; the quantile
  was not changed. The other quantiles tried were not used.
- A quantile cutoff is relative to each scene, so whitecaps use up the kept pixels.


## Generic Real-Data Runner Verification — 2026-11-23

Purpose: verify that Dev 1's software can accept arbitrary compatible train/validation/test DataLoaders and calculate the combined-system candidate-filtering comparison.

```text
Test suite: 21 passed in 8.40s
Data used for verification: synthetic fixtures
Scientific whale results: none yet
```

Newly verified:
- generic experiment runner;
- full standard artifact bundle;
- candidate count before/after filtering;
- candidate reduction fraction;
- false positives before/after filtering;
- false-positive reduction fraction;
- candidate-level whale recall after classifier filtering.

These are software-verification results only. Final scientific metrics require real held-out whale data.


## Threshold Evaluation Verification — 2026-11-23

Purpose: verify validation-only threshold selection before real whale data arrive.

```text
Test suite: 25 passed in 6.23s
Scientific whale results: none yet
```

Verified software behavior:
- probability threshold application;
- hand-calculated threshold sweep;
- minimum-recall threshold selection;
- precision/recall/F1 threshold curves;
- precision-recall curve;
- frozen threshold support in the experiment runner.

These remain software-verification results until real validation/test data are available.


## Gate A: Dev 3 Crops Through the Dev 1 Runner — 2026-11-24

Purpose: verify the Dev 3 → Dev 1 integration and get a first baseline CNN result.

| Setting | Value |
| --- | --- |
| Commit | `cb42200` |
| Data | Zenodo 18776518, right whale `real`/val/test images (see `data/README.md`) |
| Split | `build_dataset` seed 42: train 145/168, val 49/54, test 48/64 (whale/non-whale) |
| Input | 64×64 crop resized to 224×224 |
| Pixel scaling | subtract per-channel crop median, divide by 0.015 |
| Model | `baseline_cnn`, no pretrained weights |
| Optimizer / loss | Adam, learning rate 0.001, batch size 16 / cross-entropy |
| Epochs / seed | 10 / 42, best checkpoint by the runner's validation metric |
| Augmentation | training only: flips, quarter turns, ±10% brightness |
| Threshold | 0.50 (not tuned) |
| Tests | 60 passed |

Held-out test results (48 whales, 64 non-whales):

| Method | TP | FP | FN | TN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One-number contrast rule, cutoff from train | 48 | 26 | 0 | 38 | 0.649 | 1.000 | 0.787 |
| CNN, raw [0, 1] pixels, torch 2.11.0 | 0 | 0 | 48 | 64 | 0.000 | 0.000 | 0.000 |
| CNN, scaled pixels, torch 2.11.0 | 46 | 3 | 2 | 61 | 0.939 | 0.958 | 0.948 |

History:
- The first raw-pixel run (before commit, torch 2.15.0) gave TP 3, FP 0, FN 45, TN 64.
- Three pixel scalings were then compared on **validation data only**, seeds 0–2. Best
  validation F1 per seed: raw 0.51/0.30/0.15; train mean/std 0.67/0.70/0.63;
  crop median 0.98/0.98/0.96. That comparison script was not committed.
- The scaled CNN was first tested under torch 2.15.0 and gave the same TP/FP/FN/TN.
- The test set was therefore viewed for two configurations. Nothing was changed after the
  scaled result.

Do not over-read these numbers:
- Negatives are mostly plain water, so this is **not** evidence that the classifier removes
  anomaly-detector false positives. That needs Dev 2 candidates.
- The images are likely original satellite crops, not confirmed by the authors.
- Scene IDs are inferred. The paper reports 13 scenes and we infer 63 groups, so some scenes
  are in more than one split.
- The three test false positives (`whale0021_b0`, `whale0064_b0`, `whale0073_b0`) are plain,
  sometimes patchy, water. Both missed whales (`whale0100_w0`, `whale0153_w0`) are visible and
  scored just under the threshold (0.48 and 0.45).
- Correction: an earlier version of this entry suggested `whale0064_b0` might be an unlabeled
  whale. The foam in that image lies outside the crop.
