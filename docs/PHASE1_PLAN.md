# 🐋 Phase 1 — Contracts & Isolated Foundations

## Goal

Make every developer productive **without waiting on the other two**.

At the end of Phase 1, each module must work in isolation against the frozen interface contract in [`INTERFACE_CONTRACTS.md`](INTERFACE_CONTRACTS.md).

## Branches

| Developer | Role | Branch |
| --- | --- | --- |
| **Towsif Hassan** | Dev 1 — PM + Deep Learning & Evaluation | `feature/dev1-deep-learning-eval` |
| **Member 2** | Dev 2 — Anomaly Detection | `feature/dev2-anomaly-detection` |
| **Member 3** | Dev 3 — Data & Preprocessing | `feature/dev3-data-preprocessing` |

All Phase 1 PRs target `dev`. Do not target `main`.

---

# Dev 1 — PM + Deep Learning & Evaluation

## Already Complete
- [x] Define TP, FP, FN, TN.
- [x] Implement precision, recall, F1.
- [x] Add hand-calculated evaluation tests.
- [x] Verify evaluation tests locally: 4/4 passed.
- [x] Document evaluation protocol.
- [x] Draft interface contracts.
- [x] Establish GitHub workflow and planning structure.

## Complete Independently Now
- [x] Create `src/models/baseline_cnn.py`.
- [x] Model accepts `[B,3,224,224]`.
- [x] Model returns `[B,2]` logits.
- [x] Add `tests/test_model.py` using random tensors only.
- [x] Verify a forward pass for batch size 1 and batch size >1.
- [x] Verify model output contains no shape errors.
- [x] Add a tiny fake-data smoke training script or test.
- [x] Verify one optimizer step completes and loss is finite.
- [x] Add a prediction helper that converts logits to whale probability / predicted class.
- [x] Document the model API in code comments/docstrings.

### Dev 1 Phase 1 Definition of Done

Without any real whale data, this must work:

```text
random [B,3,224,224]
        ↓
BaselineCNN
        ↓
[B,2] logits
        ↓
prediction helper
        ↓
0/1 predictions
        ↓
evaluation metrics
```

---

# Dev 2 — Computer Vision & Anomaly Detection

## Complete Independently
- [ ] Read the paper's anomaly-detection method.
- [ ] Implement local mean.
- [ ] Implement local variance.
- [ ] Implement rolling-window standardization.
- [ ] Add numerical stabilization.
- [ ] Aggregate channel deviations to one anomaly map.
- [ ] Add percentile thresholding.
- [ ] Add connected components.
- [ ] Add minimum-area filtering.
- [ ] Return candidate records using the frozen candidate schema.
- [ ] Test on tiny hand-checkable arrays.
- [ ] Test on one ordinary image or synthetic ocean-like array.
- [ ] Create `tests/test_anomaly_detection.py`.

### Dev 2 Phase 1 Definition of Done

Without Dev 3 data, this must work:

```text
synthetic RGB image
        ↓
anomaly detector
        ↓
anomaly map
        ↓
candidate records
```

---

# Dev 3 — Data & Preprocessing

## Complete Independently
- [ ] Identify/download the initial whale imagery + annotations.
- [ ] Document data source in `data/README.md`.
- [ ] Implement image loader.
- [ ] Implement annotation loader.
- [ ] Display/verify at least one whale annotation.
- [ ] Implement crop extraction by `x_px,y_px`.
- [ ] Crop output follows `3×224×224` contract or documents conversion into it.
- [ ] Handle boundary crops safely.
- [ ] Add train/val/test split metadata.
- [ ] Implement a simple PyTorch Dataset wrapper.
- [ ] Add `tests/test_preprocessing.py`.
- [ ] Verify one sample has image, label, candidate_id, scene_id.

### Dev 3 Phase 1 Definition of Done

Without Dev 2 or Dev 1, this must work:

```text
source image + coordinate/annotation
        ↓
cropper
        ↓
3×224×224 crop
        ↓
dataset sample + metadata
```

---

# Phase 1 Integration Gate

Only after all three independent definitions of done pass:

1. PR Dev 1 → `dev`
2. PR Dev 2 → `dev`
3. PR Dev 3 → `dev`
4. Resolve interface mismatches in `dev`
5. Run all tests:

```bash
python -m pytest -v
```

## Phase 1 Exit Criteria
- [ ] Dev 1 model smoke tests pass.
- [ ] Dev 2 anomaly tests pass.
- [ ] Dev 3 preprocessing tests pass.
- [ ] Candidate schema fields match the contract.
- [ ] Crop tensor shape matches the contract.
- [ ] Full test suite passes on `dev`.
- [ ] No large data/checkpoints are committed.

Do not promote to `main` yet unless the team explicitly wants Phase 1 as a stable release snapshot.


## ✅ Dev 1 Isolated CNN Verification

Verified locally on 2026-11-23 with:

```text
Python 3.11.9
pytest 9.0.1
9 passed in 3.91s
```

The passing suite includes:
- 4 evaluation metric tests;
- batch-size-1 CNN forward test;
- larger-batch CNN forward test;
- probability/prediction helper test;
- one fake-data backward + optimizer step;
- invalid-input-shape rejection test.

Dev 1's Phase 1 isolated model foundation is complete.
