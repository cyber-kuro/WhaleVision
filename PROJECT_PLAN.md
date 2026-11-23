# WhaleVision Project Plan

## Project Goal

Build and evaluate a two-stage whale-detection workflow for very-high-resolution satellite imagery:

1. statistical anomaly detection for candidate generation;
2. deep-learning classification of candidate crops.

Main research question:

> Can a deep-learning classifier reduce false positives from statistical anomaly detection while preserving high whale recall?

---

## Development Strategy — Parallel First, Integrate at Phase Gates

The project is intentionally organized so Dev 1, Dev 2, and Dev 3 can work independently for most of each phase.

```text
Dev 1 individual branch ─┐
Dev 2 individual branch ─┼── reviewed PRs → dev → integration gate
Dev 3 individual branch ─┘
                                      │
                                      ▼
                            completed phase only
                                      │
                                      ▼
                                    main
```

- `main` = ship branch.
- `dev` = integration branch.
- individual feature branches = daily development.
- routine PRs always target `dev`.
- `dev → main` happens only after a complete phase passes its exit criteria.

The team builds against [`docs/INTERFACE_CONTRACTS.md`](docs/INTERFACE_CONTRACTS.md) so nobody has to wait for another module to exist.

---

## Team Roles

### Dev 1 — Towsif Hassan
**Project Manager + Deep Learning & Evaluation Engineer**
- project coordination and Git workflow;
- model development;
- training and validation;
- experiment tracking;
- evaluation metrics/plots;
- combined-system comparison;
- release coordination.

### Dev 2 — Member 2
**Computer Vision & Anomaly Detection Engineer**
- local statistical standardization;
- anomaly maps;
- thresholding;
- connected components;
- candidate generation;
- statistical baseline evaluation.

### Dev 3 — Member 3
**Data & Preprocessing Engineer**
- real dataset and annotations;
- image loading/preprocessing;
- candidate crop extraction;
- dataset splits;
- PyTorch dataset/DataLoader;
- data-quality/leakage checks.

---

# Full Roadmap

Start with the master roadmap:

- [Complete Roadmap](docs/ROADMAP.md)

Then execute the phase documents in order:

1. [Phase 1 — Contracts & Isolated Foundations](docs/PHASE1_PLAN.md)
2. [Phase 2 — Independent Component Completion](docs/PHASE2_PLAN.md)
3. [Phase 3 — Real Integration & Experiments](docs/PHASE3_PLAN.md)
4. [Phase 4 — Final Evaluation, QA & Release](docs/PHASE4_PLAN.md)

Supporting documents:

- [Interface Contracts](docs/INTERFACE_CONTRACTS.md)
- [Evaluation Protocol](docs/EVALUATION_PROTOCOL.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Experiment Log](docs/EXPERIMENT_LOG.md)
- [Contribution Workflow](CONTRIBUTING.md)

---

## Phase Logic

### Phase 1
Each member proves their module can work **without the other members** using mocks/synthetic fixtures.

### Phase 2
Each member completes a usable component independently.

### Phase 3
The real components are connected and the actual research experiment is run.

### Phase 4
Results are finalized, reproducibility/QA is checked, documentation is completed, and the stable project is shipped.

---

## Scope Priority

Required before optional improvements:

```text
load data
→ generate anomaly candidates
→ extract candidate crops
→ train classifier
→ evaluate
→ compare baseline vs combined
→ document
→ ship
```

Optional work such as extra architectures, UI, deployment, or extensive tuning must not block the required path.
