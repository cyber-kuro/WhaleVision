# Contributing to WhaleVision

## Branches

Start from the latest `main`:

```bash
git checkout main
git pull origin main
git checkout -b feature/short-description
```

Examples:
- `feature/dataset-loader`
- `feature/rolling-standardization`
- `feature/basic-cnn`
- `feature/evaluation-metrics`

Do not develop directly on `main`.

## Commits

Use descriptive commit messages, for example:
- `Implement rolling-window standardization`
- `Add candidate crop extraction`
- `Add CNN training loop`
- `Calculate precision recall and F1`

Avoid messages such as `update`, `stuff`, or `final`.

## Pull Requests

Every feature should enter `main` through a Pull Request. At least one teammate should review it before merge.

Before requesting review:
- run relevant tests/sanity checks;
- remove temporary debug code;
- document interface changes;
- do not commit large data or model checkpoints.

## Issues

Use GitHub Issues for substantial tasks, bugs, and integration work.

## Data

Do not commit large satellite scenes, generated datasets, or model checkpoints to normal Git history. Document acquisition and organization in `data/README.md`.
