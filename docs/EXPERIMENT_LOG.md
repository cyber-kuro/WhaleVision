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
