# 🐋 Phase 3 — Real Integration & Experiments

## Goal

Run the actual WhaleVision experiment using real candidate crops and compare the statistical baseline against the combined pipeline.

Start Phase 3 only after Phase 2 integration gates pass on `dev`.

---

# Dev 1 — Deep Learning Experiments & Evaluation

- [ ] Train baseline CNN on the real training split.
- [ ] Train transfer-learning model on the same split.
- [ ] Use validation data for model/threshold choices.
- [ ] Save best checkpoints.
- [ ] Evaluate classifier on held-out test data once configuration is frozen.
- [ ] Report TP, FP, FN, TN, precision, recall, F1.
- [ ] Generate confusion matrix.
- [ ] Generate train/validation curves.
- [ ] Compare baseline CNN vs transfer learning.
- [ ] Choose the final classifier based on validation evidence.
- [ ] Record exact hyperparameters and Git SHA.

---

# Dev 2 — Real Statistical Baseline

- [ ] Run anomaly detection on agreed real scene(s).
- [ ] Record kernel size, quantile/threshold, and area filter.
- [ ] Export candidate records.
- [ ] Match candidates to whale annotations using the agreed matching rule.
- [ ] Report candidate recall.
- [ ] Report total candidates and unmatched/false candidates.
- [ ] Save candidate overlays.
- [ ] Identify common hard negatives such as whitecaps/waves.
- [ ] Preserve difficult candidates for combined-system analysis.

---

# Dev 3 — Real Candidate Dataset & Audit

- [ ] Generate candidate crops from Dev 2 records.
- [ ] Attach ground-truth labels.
- [ ] Verify crop/source traceability.
- [ ] Check split leakage again after candidate generation.
- [ ] Generate final class counts.
- [ ] Generate representative whale/non-whale crop figures.
- [ ] Verify deterministic val/test preprocessing.
- [ ] Document all data exclusions or unusable records.

---

# Phase 3 Combined Experiment

Run both systems on the same held-out evaluation material.

## System A — Statistical Baseline

```text
scene
 ↓
anomaly detector
 ↓
all candidate points
```

Measure:
- annotated whales matched;
- candidate recall;
- candidate count;
- false/unmatched candidate workload.

## System B — Combined WhaleVision

```text
scene
 ↓
anomaly detector
 ↓
candidate crops
 ↓
classifier
 ↓
filtered whale candidates
```

Measure:
- whales retained;
- candidate recall after classifier;
- false positives remaining;
- precision;
- F1;
- reduction in candidate workload.

## Main Research Question

> Did the classifier reduce false positives while preserving high whale recall?

## Phase 3 Exit Criteria
- [ ] Baseline result exists.
- [ ] Combined result exists.
- [ ] Both use the same held-out material.
- [ ] Metrics are saved.
- [ ] Figures are saved.
- [ ] Error cases are inspected.
- [ ] Experiment log contains the final run IDs.


---

## ✅ Dev 1 Phase 3 Preparation Status

Dev 1's generic real-data-ready training/evaluation infrastructure is complete and verified before real teammate data are available.

Verified locally on 2026-11-23:

```text
Python 3.11.9
pytest 9.0.1
21 passed in 8.40s
```

Ready components:
- baseline CNN;
- ResNet-18 option;
- reusable training/validation loops;
- best-checkpoint saving;
- generic experiment runner accepting compatible DataLoaders;
- prediction CSV export;
- metrics JSON;
- confusion matrix;
- loss/F1 plots;
- candidate-filtering comparison metrics.

Dev 1's next Phase 3 work is blocked only by **real data/candidates**, not missing ML infrastructure.


## ✅ Dev 1 Threshold-Selection Verification

Verified locally on 2026-11-23:

```text
Python 3.11.9
pytest 9.0.1
25 passed in 6.23s
```

Verified:
- configurable whale-probability threshold;
- threshold sweep;
- precision / recall / F1 per threshold;
- recall-protected threshold selection;
- precision-recall plot;
- metric-vs-threshold plot;
- experiment runner applies a frozen threshold.

Scientific rule: select the threshold on validation data only, then freeze it before final test evaluation.
