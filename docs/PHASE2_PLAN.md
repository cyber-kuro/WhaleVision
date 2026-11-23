# 🐋 Phase 2 — Independent Component Completion

## Goal

Each developer turns their isolated scaffold into a usable component while still avoiding unnecessary cross-member dependencies.

Pull the completed Phase 1 `dev` before beginning.

---

# Dev 1 — Training & Evaluation Pipeline

Work using fake data or any temporary folder-structured crop dataset until Dev 3's real dataset is available.

- [x] Implement reusable training loop.
- [x] Implement validation loop.
- [x] Use cross-entropy loss for two-class logits.
- [x] Add optimizer configuration.
- [x] Add epoch logging.
- [x] Add checkpoint saving for best validation result.
- [x] Add deterministic random seed handling.
- [x] Save prediction probabilities and labels.
- [x] Generate confusion matrix.
- [x] Generate precision/recall/F1 table.
- [x] Plot train/validation loss.
- [x] Record mock pipeline verification in `docs/EXPERIMENT_LOG.md`.
- [x] Add a transfer-learning model option (ResNet-18).
- [x] Verify both baseline CNN and transfer model can run complete mock experiments.
- [ ] Ensure the training code accepts a DataLoader rather than depending on Dev 3 implementation details.

### Dev 1 Independent Output

```text
any compatible DataLoader
        ↓
train()
        ↓
checkpoint + history
        ↓
evaluate()
        ↓
predictions + metrics + plots
```

---

# Dev 2 — Complete Candidate Generator

- [ ] Make anomaly parameters configurable.
- [ ] Support kernel size.
- [ ] Support anomaly threshold / quantile.
- [ ] Support minimum component area.
- [ ] Return stable candidate IDs.
- [ ] Export candidate CSV or DataFrame.
- [ ] Preserve scene_id.
- [ ] Create candidate overlay visualization.
- [ ] Add timing information.
- [ ] Test candidate extraction on several synthetic/test images.
- [ ] Document all parameters required to reproduce results.
- [ ] Add graceful handling for empty candidate sets.

### Dev 2 Independent Output

```text
image array + scene_id
        ↓
detect_candidates()
        ↓
candidate DataFrame
        ↓
overlay image
```

---

# Dev 3 — Complete Real Data Pipeline

- [ ] Finalize image/annotation loaders.
- [ ] Build candidate crop extraction from metadata rows.
- [ ] Build positive whale crops from annotations.
- [ ] Build non-whale crops safely.
- [ ] Create train/validation/test split.
- [ ] Check duplicate/overlap leakage.
- [ ] Generate dataset summary.
- [ ] Add augmentation for training only.
- [ ] Keep validation/test deterministic.
- [ ] Return batches in `[B,3,224,224]`.
- [ ] Document pixel scaling/normalization.
- [ ] Save split manifest so runs are reproducible.

### Dev 3 Independent Output

```text
real imagery + annotations
        ↓
prepared crop dataset
        ↓
train/val/test manifests
        ↓
PyTorch DataLoaders
```

---

# Phase 2 Integration Gate

Merge all Phase 2 PRs into `dev`.

Test these adapters:

## Gate A — Dev 3 → Dev 1
```text
real DataLoader batch
        ↓
Dev 1 model
        ↓
loss + prediction
```

## Gate B — Dev 2 → Dev 3
```text
candidate DataFrame
        ↓
Dev 3 cropper
        ↓
candidate crop dataset
```

## Gate C — Metadata Traceability
For one candidate, prove:

```text
scene_id → x/y → crop → label → model prediction
```

## Phase 2 Exit Criteria
- [ ] Real batch passes through model.
- [ ] Candidate CSV/DataFrame feeds cropper.
- [ ] Training loop runs on real crops.
- [ ] All unit tests pass.
- [ ] No train/test leakage found in basic audit.


## ✅ Dev 1 Training-Pipeline Verification

Verified locally on 2026-11-23:

```text
Python 3.11.9
pytest 9.0.1
13 passed in 2.77s
```

Verified capabilities:
- isolated baseline CNN;
- reusable train-one-epoch loop;
- reusable validation loop with no gradients;
- CrossEntropyLoss compatibility;
- deterministic seed helper;
- precision / recall / F1 per epoch;
- best-checkpoint saving;
- training-history capture;
- tuple/list DataLoader support;
- future Dev 3 dictionary-batch support.


## ✅ Dev 1 Reporting + Transfer-Learning Verification

Verified locally on 2026-11-23:

```text
Python 3.11.9
pytest 9.0.1
17 passed in 8.46s
```

New verified capabilities:
- ResNet-18 transfer-learning model with no-download test mode;
- prediction collection with whale probabilities;
- CSV prediction export;
- confusion-matrix generation;
- precision / recall / F1 summary;
- train/validation loss plotting;
- metric-history plotting;
- integration with existing baseline CNN and training utilities.


## ✅ Dev 1 Mock End-to-End Verification

Verified locally on 2026-11-23:

```text
Python 3.11.9
pytest 9.0.1
19 passed in 6.41s
```

Manual command also completed:

```powershell
python -m src.experiments.mock_experiment
```

The mock run generated:
- best model checkpoint;
- predictions CSV;
- metrics JSON;
- config JSON;
- history JSON;
- confusion matrix;
- loss-history plot;
- F1-history plot.

**Important:** mock metrics are not scientific results because the inputs and labels are synthetic/random. They verify software behavior only.
