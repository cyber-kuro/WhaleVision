# WhaleVision Project Plan

## Project Goal

Build and evaluate a two-stage whale-detection workflow for very-high-resolution satellite imagery:

1. statistical anomaly detection for candidate generation;
2. deep-learning classification of candidate crops.

Main research question:

> Can a deep-learning classifier reduce false positives from statistical anomaly detection while preserving high whale recall?

## Branching and Phase Promotion

WhaleVision uses three levels:

```text
individual member branch → dev → main
```

- Members work only on their designated individual branches.
- All member Pull Requests target `dev`.
- `dev` is the integration branch used during a phase.
- `main` is the ship branch and is updated only after a complete phase passes its exit criteria.
- The Project Manager opens the final `dev` → `main` phase-promotion PR.

For detailed individual assignments and milestone checklists, see [`docs/PHASE1_PLAN.md`](docs/PHASE1_PLAN.md).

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

## Phase 1

Detailed assignments, manual checks, and integration checkpoints live in [`docs/PHASE1_PLAN.md`](docs/PHASE1_PLAN.md).

## Later Phases

After Phase 1 is shipped to `main`, new phase work begins from the stable phase snapshot through `dev` and the individual member branches. Later phases can expand model comparisons, tuning, harder imagery, and final report/demo work without changing the branch model.
