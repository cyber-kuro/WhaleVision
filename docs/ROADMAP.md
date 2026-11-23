# 🐋 WhaleVision Complete Roadmap — Independence-First

This roadmap is optimized for a short deadline and a three-person team that needs to work **in parallel with minimal waiting**.

## Core Rule

During a phase, each developer works independently against a frozen interface contract.

```text
Dev 1 branch ── independent work ─┐
Dev 2 branch ── independent work ─┼── end-of-phase PRs → dev → integration gate
Dev 3 branch ── independent work ─┘
```

Do **not** wait for another member's implementation unless the current phase explicitly reaches its integration gate.

- `feature/dev1-deep-learning-eval` — Dev 1
- `feature/dev2-anomaly-detection` — Dev 2
- `feature/dev3-data-preprocessing` — Dev 3
- `dev` — integration branch
- `main` — ship branch

Routine work: `feature/... → dev`  
Completed phase only: `dev → main`

---

# Phase Overview

| Phase | Main Goal | Dev 1 | Dev 2 | Dev 3 | Integration Point |
| --- | --- | --- | --- | --- | --- |
| **1** | Freeze contracts + isolated foundations | metrics, model API, smoke tests | anomaly API, local-stat tests | data API, loader/crop smoke tests | contracts + unit tests |
| **2** | Build complete independent components | train/eval pipeline on mock crops | full anomaly detector on synthetic/test images | real data + annotations + crops + splits | swap mock inputs for teammate outputs |
| **3** | Real pipeline + experiments | CNN + transfer learning + metrics | real-scene candidate generation | real candidate dataset | end-to-end held-out inference |
| **4** | Final evaluation + report + release | comparative results + PM/release | anomaly results/error cases | dataset audit/reproducibility | final QA, demo, dev → main |

---

# Frozen Parallel-Build Contract v1

To avoid waiting, all members build against this contract until an integration test proves a change is required.

## Class Labels

```text
0 = non-whale
1 = whale
```

## Classifier Input

Single crop:

```text
torch.float32
[C, H, W]
C = 3
H = 224
W = 224
```

Batch:

```text
[B, 3, 224, 224]
```

## Initial Classifier Output

Use two logits:

```text
[B, 2]
```

with class index `0 = non-whale`, `1 = whale`.

This allows Dev 1 to build and test the model before real crops exist.

## Candidate Record

Required fields:

```text
scene_id
candidate_id
x_px
y_px
anomaly_score
component_area_px
```

Fields added before supervised training:

```text
label
split
crop_path
```

## Coordinate Convention

```text
x_px = image column, left → right
y_px = image row, top → bottom
origin = upper-left pixel
```

## Independence Test Data

- **Dev 1:** use random/fake `[B,3,224,224]` tensors and synthetic 0/1 labels.
- **Dev 2:** use tiny synthetic arrays plus one ordinary image before real satellite imagery is available.
- **Dev 3:** use real imagery/annotations where possible; otherwise prove loaders/croppers on a small local fixture.

No member should block because another member has not finished their real data yet.

---

# Phase Documents

- [Phase 1 — Contracts & Isolated Foundations](PHASE1_PLAN.md)
- [Phase 2 — Independent Component Completion](PHASE2_PLAN.md)
- [Phase 3 — Real Integration & Experiments](PHASE3_PLAN.md)
- [Phase 4 — Final Evaluation, QA & Release](PHASE4_PLAN.md)

---

# Critical Path

The project is complete only if this path works:

```text
real satellite image
    ↓
preprocessing / annotations
    ↓
statistical anomaly detector
    ↓
candidate coordinates
    ↓
candidate crops
    ↓
deep-learning classifier
    ↓
whale probabilities
    ↓
metrics + comparison
```

But the team should **not build it serially**. Each box is developed independently first and connected only at the integration gates.

---

# Minimum Viable Submission

If time becomes critical, prioritize this exact order:

1. Real data can be loaded and whale annotations identified.
2. Statistical anomaly detector produces candidate points.
3. Candidate crops can be generated.
4. A CNN trains on whale/non-whale crops.
5. Evaluation reports precision, recall, F1, TP, FP, FN.
6. One end-to-end sample works.
7. Compare anomaly-only vs anomaly + CNN.
8. Document limitations and failure cases.
9. Tests pass.
10. `dev` is promoted to `main`.

Do not spend deadline time on a GUI, deployment service, elaborate web app, or unnecessary model zoo before these ten items work.

---

# Tonight / Emergency Execution Order

## Step 1 — Everyone pulls the planning/contracts
Merge the planning PR to `dev`, then each member merges the latest `dev` into their individual branch.

## Step 2 — Work in parallel
- Dev 1 follows Phase 1 → Phase 2 tasks using fake tensors/crops.
- Dev 2 follows Phase 1 → Phase 2 tasks using synthetic/test imagery.
- Dev 3 follows Phase 1 → Phase 2 tasks on real data and annotations.

## Step 3 — First integration gate
When each independent component passes its own tests, merge all three branches into `dev`.

Test:
```text
data loader → anomaly detector → candidate metadata → cropper
```

Do not require a trained model yet for this first gate.

## Step 4 — Model integration gate
Dev 1 trains with Dev 3's real crops while Dev 2 generates hard negative candidates.

Test:
```text
candidate crop → classifier → prediction → metrics
```

## Step 5 — Final end-to-end gate
Run the held-out pipeline and generate the results used in the report.

## Step 6 — Ship
Only after the final checks pass:

```text
dev → main
```
