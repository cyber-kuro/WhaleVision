# WhaleVision Project Plan

## Project Goal

Build and evaluate a two-stage whale-detection workflow for very-high-resolution satellite imagery:

1. statistical anomaly detection for candidate generation;
2. deep-learning classification of candidate crops.

Main research question:

> Can a deep-learning classifier reduce false positives from statistical anomaly detection while preserving high whale recall?

## Team Roles

### Dev 1 — Towsif Hassan
**Project Manager + Deep Learning & Evaluation Engineer**
- Manage project schedule and GitHub workflow.
- Build/train CNN and transfer-learning models.
- Track experiments and checkpoints.
- Compute precision, recall, F1, confusion matrices, false positives, and false negatives.
- Coordinate integration and final analysis.

### Dev 2 — Member 2
**Computer Vision & Anomaly Detection Engineer**
- Implement rolling-window local standardization.
- Build anomaly maps.
- Apply thresholding and connected components.
- Generate candidate "interesting points."
- Evaluate the statistical baseline.

### Dev 3 — Member 3
**Data & Preprocessing Engineer**
- Identify and document datasets.
- Load imagery and annotations.
- Build preprocessing and crop extraction.
- Create train/validation/test splits.
- Add data augmentation and reusable dataset loaders.

## Phase 1 — Setup, Data, and Statistical Baseline

### Dev 1
- [x] Create repository.
- [x] Define roles and workflow.
- [ ] Confirm teammate names and GitHub usernames.
- [ ] Define evaluation protocol.
- [ ] Create initial metrics module.

### Dev 2
- [ ] Read the paper Methods section carefully.
- [ ] Implement rolling-window standardization.
- [ ] Verify local mean/variance on a small test image.
- [ ] Build anomaly map.
- [ ] Implement thresholding.
- [ ] Implement connected components.
- [ ] Export candidate coordinates and anomaly scores.

### Dev 3
- [ ] Identify the first dataset/scene.
- [ ] Document source and access method.
- [ ] Inspect annotation format.
- [ ] Implement data loader.
- [ ] Visualize whale annotations.
- [ ] Define crop format.
- [ ] Propose train/validation/test split strategy.

### Phase 1 Exit Criteria
- [ ] All three developers can run the repository locally.
- [ ] One representative scene is loadable.
- [ ] Whale annotations can be visualized.
- [ ] An anomaly map can be generated.
- [ ] Interesting points can be extracted.
- [ ] Candidate crops can be produced.
- [ ] Model input format is agreed upon.

## Phase 2 — Deep Learning
- [ ] Build a small CNN baseline.
- [ ] Add training/validation loops.
- [ ] Plot training curves.
- [ ] Train at least one transfer-learning model.
- [ ] Record all runs in the experiment log.
- [ ] Perform initial error analysis.

## Phase 3 — Integration
- [ ] Connect anomaly candidates to crop extraction.
- [ ] Connect crops to the classifier.
- [ ] Save coordinates, anomaly scores, class probabilities, and predictions.
- [ ] Run end-to-end inference on held-out imagery.

## Phase 4 — Comparative Evaluation
Compare:
1. anomaly detector alone;
2. anomaly detector + deep-learning classifier.

Report precision, recall, F1, TP, FP, FN, confusion matrix, and qualitative failure cases.
