# 🐋 WhaleVision: Phase 1 Team Plan

This is the central planning document for **Phase 1** of the WhaleVision project. It defines the branch workflow, individual ownership, integration checkpoints, milestone tasks, and the conditions that must be met before Phase 1 is promoted to the `main` ship branch.

---

## 👥 Team Members & Individual Branches

All development must take place on the member's designated individual branch. **Never commit directly to `main` or `dev`.**

| Developer | Role | Focus | Individual Branch |
| :--- | :--- | :--- | :--- |
| **Towsif Hassan** | **Dev 1 / Project Manager** | Deep Learning & Evaluation | `feature/dev1-deep-learning-eval` |
| **Member 2** | **Dev 2** | Computer Vision & Anomaly Detection | `feature/dev2-anomaly-detection` |
| **Member 3** | **Dev 3** | Data & Preprocessing | `feature/dev3-data-preprocessing` |

> Replace **Member 2** and **Member 3** with the teammates' names once confirmed. Keep these branch names stable for Phase 1 so contribution history remains easy to audit.

---

## 📜 Team Guidelines & Branch Workflow (Crucial)

1. **Three-level Git workflow**
   - `main` = **ship branch**. It must contain only a completed, reviewed, phase-ready version of the project.
   - `dev` = **integration branch**. All member work is combined and tested here during the phase.
   - `feature/... ` = each member's **individual working branch**.
   - Members open Pull Requests **from their individual branch into `dev`**.
   - **Do not open routine feature PRs directly into `main`.**
   - At the end of a completed phase, the Project Manager opens **one phase-promotion PR from `dev` into `main`**.
   - `main` is updated only after the phase exit criteria and final integration checks pass.

2. **Before starting work**
   - Synchronize your individual branch with the latest `dev`.
   - Recommended beginner-safe workflow:

   ```bash
   git checkout dev
   git pull origin dev

   git checkout feature/<your-branch>
   git merge dev
   ```

3. **Pull Request requirement**
   - Every member must open at least one PR from their individual branch into `dev`.
   - Every member should review at least one teammate's PR.
   - A PR should explain what changed, what was tested, and whether any shared interface changed.
   - Do not merge a PR with unresolved test failures or known interface conflicts.

4. **Do not delete member branches during the course project**
   - Keep individual remote branches until grading/submission is complete so contribution history remains visible.

5. **GitHub Issues are the official task record**
   - Every substantial task, bug, or integration problem should have an Issue.
   - Link the Issue in the Pull Request when possible.
   - Use comments to document blockers or decisions that affect another member.

6. **Commit incrementally**
   - Commit meaningful units of work.
   - Avoid one giant end-of-phase code dump.
   - Use descriptive messages such as:
     - `Implement rolling-window standardization`
     - `Add candidate crop extraction`
     - `Add CNN training loop`
     - `Calculate precision recall and F1`

7. **Data discipline**
   - Do not commit large satellite imagery, generated datasets, or model checkpoints to normal Git history.
   - Dataset acquisition and directory expectations belong in `data/README.md`.
   - Any change to image size, coordinate format, label schema, crop schema, or train/validation/test split must be documented because it affects other members.

8. **Reproducibility**
   - Important experiments must be recorded in `docs/EXPERIMENT_LOG.md`.
   - Record the Git commit, data split, model, hyperparameters, and metrics.
   - Do not report a result that cannot be traced back to code and a documented experiment.

---

# 🎯 Phase 1 Goal

By the end of Phase 1, WhaleVision should have a working first version of the complete research path:

```text
Satellite image / scene
        ↓
Preprocessing
        ↓
Statistical anomaly map
        ↓
Interesting-point candidates
        ↓
Candidate image crops
        ↓
Initial whale / non-whale classifier
        ↓
Evaluation output
```

Phase 1 is not expected to produce a state-of-the-art whale detector. The goal is to establish a **correct, reproducible, integrated baseline** that all three members can build on in later phases.

---

## 🔀 Milestone 1: Environment, Data Contract & Module Foundations

**Goal:** Make sure all three members can work in parallel without guessing each other's inputs and outputs.

### Dev 1 — Towsif (PM + Deep Learning & Evaluation)
- [ ] Confirm both teammate names and GitHub usernames.
- [ ] Confirm all members can clone the repository and access `dev`.
- [x] Maintain the Phase 1 GitHub Issues and review status.
- [x] Define the first evaluation protocol in `src/evaluation/`.
- [x] Define the minimum metrics to track: TP, FP, FN, precision, recall, F1.
- [x] Write a tiny metric sanity test using hand-calculated values.
- [ ] Confirm the first model input contract with Dev 3: candidate crop shape, number of channels, label encoding. **Provisional contract drafted in `docs/INTERFACE_CONTRACTS.md`; awaiting Dev 3 review.**
- [ ] Confirm the candidate metadata contract with Dev 2 and Dev 3. **Provisional contract drafted in `docs/INTERFACE_CONTRACTS.md`; awaiting Dev 2/Dev 3 review.**

### Dev 2 — Computer Vision & Anomaly Detection
- [ ] Read Sections 3.1–3.3 of the reference paper carefully.
- [ ] Write concise implementation notes for:
  - local mean;
  - local variance;
  - standardized deviation;
  - channel aggregation;
  - anomaly thresholding;
  - connected components.
- [ ] Create the anomaly-detection module skeleton under `src/anomaly_detection/`.
- [ ] Implement and test local mean calculation on a tiny manually checkable tensor.
- [ ] Implement and test local variance calculation on a tiny manually checkable tensor.
- [ ] Confirm tensor conventions with the team, e.g. `C × H × W`.

### Dev 3 — Data & Preprocessing
- [ ] Identify the first real whale dataset / benchmark scene the team will use.
- [ ] Document the data source and access procedure in `data/README.md`.
- [ ] Record:
  - image file format;
  - spatial resolution;
  - spectral channels/bands;
  - annotation format;
  - coordinate reference system if applicable;
  - annotation confidence fields if applicable.
- [ ] Load at least one representative image or scene.
- [ ] Load the matching whale annotations.
- [ ] Produce one visualization with whale annotations overlaid on imagery.
- [ ] Propose the initial train / validation / test split strategy.

### 🧪 Milestone 1 Checks
- [ ] All three members can install dependencies and import the project.
- [ ] `pytest` can run without repository/setup errors.
- [ ] One image/scene and its annotations can be loaded.
- [ ] Dev 2's local-statistics sanity test matches a hand calculation.
- [x] Dev 1's metric sanity test matches the hand calculation. Verified locally with Python 3.11.9 / pytest 9.0.1: **4 tests passed**.
- [ ] Team agrees on data, candidate, and model input schemas.

### 🔀 M1 Integration Checkpoint
Each member opens a PR from their individual branch into `dev`. After review, merge to `dev` and verify the combined repository still runs.

---

## 🔀 Milestone 2: Statistical Candidate Generation & Reproducible Preprocessing

**Goal:** Produce paper-style "interesting points" from prepared imagery and turn them into traceable candidate records.

### Dev 1 — Towsif
- [ ] Implement the first reusable evaluation utilities.
- [ ] Add functions for precision, recall, F1, TP, FP, and FN.
- [ ] Define how candidate detections will be compared with known whale annotations.
- [ ] Create a results-table template for the statistical baseline.
- [ ] Review Dev 2's output schema to ensure it can feed later deep-learning evaluation.
- [ ] Review Dev 3's split proposal for leakage risk.

### Dev 2
- [ ] Implement rolling-window standardization.
- [ ] Include numerical stabilization for variance computation.
- [ ] Make kernel size configurable.
- [ ] Aggregate absolute channel deviations into a scalar anomaly map.
- [ ] Implement percentile/fixed threshold support.
- [ ] Implement 8-connected component extraction.
- [ ] Add minimum-area filtering.
- [ ] Compute candidate centroid, region area, and mean anomaly score.
- [ ] Export candidate records in a documented format.
- [ ] Produce a visualization showing anomaly scores and candidate locations.

### Dev 3
- [ ] Build a reusable preprocessing loader for the selected data.
- [ ] Standardize image/channel loading conventions for Dev 2.
- [ ] Implement safe crop extraction around candidate coordinates.
- [ ] Handle image-border cases without changing crop dimensions unexpectedly.
- [ ] Connect known whale annotations to candidate crops for later labeling.
- [ ] Record scene IDs and source coordinates for every generated crop.
- [ ] Implement the first train / validation / test split builder.
- [ ] Produce initial dataset statistics.

### 🧪 Milestone 2 Checks
- [ ] One prepared scene can pass through preprocessing.
- [ ] An anomaly map is generated successfully.
- [ ] Thresholding produces a binary anomaly mask.
- [ ] Connected components produce candidate regions.
- [ ] Candidate metadata can be saved and reloaded.
- [ ] Candidate crops retain source-scene and coordinate traceability.
- [ ] No large raw imagery or generated training data is accidentally tracked by Git.

### 🔀 M2 Integration Checkpoint
Merge reviewed member PRs into `dev`. Run the preprocessing + anomaly candidate path from a clean checkout of `dev`.

---

## 🔀 Milestone 3: Initial Deep-Learning Classifier & Pipeline Integration

**Goal:** Train a first whale/non-whale classifier and connect it to the candidate data produced by the other modules.

### Dev 1 — Towsif
- [ ] Implement a small CNN baseline from scratch for learning/benchmark purposes.
- [ ] Implement the model forward pass.
- [ ] Implement training and validation loops.
- [ ] Save the best model according to a predefined validation metric.
- [ ] Plot training and validation loss.
- [ ] Plot at least one validation metric across epochs.
- [ ] Record every meaningful run in `docs/EXPERIMENT_LOG.md`.
- [ ] Evaluate the first CNN on held-out data.
- [ ] Generate a confusion matrix.
- [ ] Inspect initial false positives and false negatives.

### Dev 2
- [ ] Freeze the first anomaly-candidate schema after team review.
- [ ] Run the statistical candidate generator on the agreed development scene(s).
- [ ] Record the exact anomaly parameters used.
- [ ] Measure candidate-generation recall against known annotations where feasible.
- [ ] Collect difficult non-whale candidates such as whitecaps/waves for downstream classification.
- [ ] Document failure cases where the statistical detector produces many candidates.

### Dev 3
- [ ] Implement a PyTorch-compatible dataset / DataLoader for candidate crops.
- [ ] Confirm label mapping, e.g. `0 = non-whale`, `1 = whale`.
- [ ] Implement initial training-only augmentation.
- [ ] Ensure validation/test transforms do not contain random augmentation.
- [ ] Check class counts and class imbalance.
- [ ] Verify the same image/candidate is not duplicated across splits.
- [ ] Produce a small batch visualization with labels for Dev 1 to sanity-check.

### Shared Integration
- [ ] Connect candidate metadata to crop extraction.
- [ ] Connect candidate crops to the classifier.
- [ ] Save classifier probability next to candidate metadata.
- [ ] Preserve `scene_id`, candidate coordinates, anomaly score, ground truth, predicted class, and whale probability.
- [ ] Run at least one end-to-end inference example.

### 🧪 Milestone 3 Checks
- [ ] One batch can move through the CNN without shape errors.
- [ ] Training loss changes during a small training run.
- [ ] Validation runs without using training augmentation.
- [ ] A candidate can be traced from source scene → anomaly region → crop → classifier prediction.
- [ ] Initial CNN metrics are written to the experiment log.
- [ ] Error examples can be visualized.

### 🔀 M3 Integration Checkpoint
All three members open/complete PRs into `dev`. The combined `dev` branch must run the first integrated pipeline before Phase 1 finalization begins.

---

## 🔀 Milestone 4: QA, Documentation, Comparative Baseline & Phase 1 Ship

**Goal:** Stabilize the integrated `dev` branch, document what Phase 1 actually accomplished, and promote the completed phase to `main`.

### Dev 1 — Towsif (PM)
- [ ] Run the full evaluation pipeline on the agreed held-out data.
- [ ] Create the first comparison:
  1. statistical anomaly detector alone;
  2. statistical anomaly detector + CNN classifier.
- [ ] Report precision, recall, F1, TP, FP, and FN where supported by the available ground truth.
- [ ] Generate the final Phase 1 confusion matrix for the classifier.
- [ ] Perform qualitative error analysis of false positives and false negatives.
- [ ] Check that important experiments are recorded in `docs/EXPERIMENT_LOG.md`.
- [ ] Review all open Phase 1 Issues and close only those genuinely complete.
- [ ] Coordinate final peer review of `dev`.
- [ ] Open the **Phase 1 promotion PR from `dev` to `main` only after every Phase 1 exit criterion passes**.

### Dev 2
- [ ] Re-run the anomaly detector from the integrated `dev` branch.
- [ ] Verify candidate results are reproducible with documented parameters.
- [ ] Document the statistical detector's strongest and weakest cases.
- [ ] Verify whitecaps/waves or other common false positives are represented in error analysis.
- [ ] Review Dev 1's integration/evaluation PRs for correct use of anomaly outputs.

### Dev 3
- [ ] Produce final Phase 1 dataset statistics.
- [ ] Verify train / validation / test separation.
- [ ] Check for duplicate or overlapping samples that could cause leakage.
- [ ] Update `data/README.md` so another team member can reproduce the data layout.
- [ ] Verify crop generation is deterministic when augmentation is disabled.
- [ ] Review the integrated data path from source image to model input.

### All Members
- [ ] Pull a fresh copy of `dev` into a new directory and follow setup instructions from scratch.
- [ ] Run `pytest`.
- [ ] Run the agreed Phase 1 demo/inference command.
- [ ] Review the README and architecture documentation.
- [ ] Review at least one teammate's PR.
- [ ] Confirm individual branches remain pushed for grading/history.

### 🧪 Milestone 4 Final Checks
- [ ] Fresh-clone setup succeeds.
- [ ] Tests pass on `dev`.
- [ ] One end-to-end sample runs from source imagery/candidate data to prediction.
- [ ] Metrics and figures correspond to a recorded experiment.
- [ ] No large imagery or checkpoints are present in normal Git history.
- [ ] No unresolved Phase 1 blocker remains.

---

# 🚢 Phase 1 Promotion Rule: `dev` → `main`

`main` is the **ship branch**.

The Project Manager should promote Phase 1 only when all Milestone 4 checks and Phase 1 exit criteria pass.

Promotion workflow:

```text
feature/dev1-deep-learning-eval ─┐
feature/dev2-anomaly-detection ──┼── PRs + reviews ──> dev
feature/dev3-data-preprocessing ─┘
                                             │
                                             │ full Phase 1 QA
                                             ▼
                                      Phase promotion PR
                                             │
                                             ▼
                                           main
```

Rules:
- No feature branch should normally target `main`.
- No member should commit directly to `dev` or `main`.
- The `dev` → `main` PR represents a **completed phase**, not a single feature.
- If final QA fails, fix the problem through the appropriate individual branch → `dev` workflow first.
- After the Phase 1 promotion is merged, `main` becomes the stable Phase 1 snapshot.


---

## ✅ Dev 1 M1 Foundation Status

The following Dev 1 foundation work is now implemented on `feature/dev1-deep-learning-eval`:

- `src/evaluation/metrics.py` — reusable binary metrics and confusion counts.
- `tests/test_evaluation.py` — hand-calculated metric sanity tests. **Verified: 4/4 tests passed locally.**
- `docs/EVALUATION_PROTOCOL.md` — Phase 1 evaluation rules and reporting requirements.
- `docs/INTERFACE_CONTRACTS.md` — provisional v0.1 model-input and candidate-metadata contracts for Dev 2 / Dev 3 review.
- GitHub Issues are already being used as the Phase 1 task record.

Items that must remain open until teammates join:
- teammate names and GitHub usernames;
- confirmation that all members can clone/access `dev`;
- final crop size/channel decision with Dev 3;
- final candidate metadata fields/matching rule with Dev 2 and Dev 3.
