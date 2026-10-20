# Contributing to WhaleVision

WhaleVision uses a three-level branch model so development, integration, and stable phase releases remain separate.

## Branch Model

```text
individual feature branches
          ↓ Pull Requests
         dev
          ↓ one completed-phase promotion PR
         main
```

- `main` — **ship branch**. Stable, completed phase snapshots only.
- `dev` — **integration branch**. Reviewed work is combined and tested here during the phase.
- `feature/dev1-deep-learning-eval` — Dev 1 individual branch.
- `feature/dev2-anomaly-detection` — Dev 2 individual branch.
- `feature/dev3-data-preprocessing` — Dev 3 individual branch.

Do not commit directly to `main` or `dev`.

## Starting Work

Synchronize from `dev` before new work:

```bash
git checkout dev
git pull origin dev

git checkout feature/<your-branch>
git merge dev
```

Then make changes only on your individual branch.

## Commits

Commit meaningful units of work.

Good examples:
- `Implement rolling-window standardization`
- `Add candidate crop extraction`
- `Add CNN training loop`
- `Calculate precision recall and F1`

Avoid:
- `update`
- `stuff`
- `changes`
- `final`

## Pull Requests During a Phase

All routine work follows:

```text
your feature branch → dev
```

Before requesting review:
- run relevant tests/sanity checks;
- remove temporary debug code;
- document interface changes;
- do not commit large data or model checkpoints;
- explain what you tested.

At least one teammate should review each substantial PR.

## Phase Promotion

Only after a full phase is complete and the integrated `dev` branch passes the phase exit criteria:

```text
dev → main
```

The Project Manager opens the phase-promotion PR.

Do not fix a failed phase-promotion check by committing directly to `dev` or `main`. Fix it on the responsible member's individual branch and open a new PR into `dev`.

## Issues

Use GitHub Issues as the official record for substantial tasks, bugs, blockers, and integration decisions.

## Data and Model Files

Do not commit large satellite scenes, generated datasets, or model checkpoints to normal Git history. Document data acquisition and organization in `data/README.md`.

## Shared Interface Changes

If your work changes image sizes, coordinate formats, candidate schemas, labels, crop rules, model input shapes, or other interfaces used by another member, discuss and document the change before merge.

## Branch Retention

Keep individual remote branches until the course project is fully graded/submitted so contribution history remains visible.
