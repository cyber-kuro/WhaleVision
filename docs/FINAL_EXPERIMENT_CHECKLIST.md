# WhaleVision Final Real-Experiment Checklist

This document is the execution checklist for the first real WhaleVision experiment.

## 1. Before Training

- [ ] Dev 3 train/validation/test DataLoaders satisfy the frozen contract.
- [ ] Batch image shape is `[B, 3, 224, 224]`.
- [ ] Labels are `0 = non-whale`, `1 = whale`.
- [ ] candidate_id and scene_id are preserved.
- [ ] Train / validation / test split is documented.
- [ ] No duplicate/overlapping leakage is found.
- [ ] Pixel scaling / normalization is documented.
- [ ] Class counts are recorded.

## 2. Baseline CNN Run

Recommended first real run:

```text
model: baseline_cnn
seed: 42
optimizer: Adam
loss: CrossEntropyLoss
decision threshold: selected on validation data
```

Required artifacts:
- best_model.pt
- predictions.csv
- metrics.json
- config.json
- history.json
- confusion_matrix.png
- loss_history.png
- f1_history.png

## 3. ResNet-18 Run

Run on the same split as the baseline CNN.

Recommended starting point:

```text
model: resnet18
pretrained: true
seed: 42
learning rate: 1e-4
decision threshold: selected on validation data
```

Do not compare models trained/evaluated on different splits.

## 4. Threshold Selection

Use validation predictions only.

1. collect validation whale probabilities;
2. sweep thresholds;
3. inspect precision / recall / F1;
4. choose a threshold satisfying the required minimum recall;
5. freeze the threshold;
6. evaluate the final test set once with the frozen threshold.

Do not select a threshold using final test results.

## 5. Statistical Baseline Inputs

From Dev 2, obtain:
- anomaly detector parameters;
- candidate records;
- candidate count;
- annotated whales matched;
- candidate recall;
- unmatched/false candidate count;
- candidate overlay(s).

## 6. Combined-System Evaluation

Use the classifier on the same anomaly candidate set.

Report:
- candidates before classifier;
- candidates after classifier;
- candidate reduction;
- candidate reduction percentage;
- false positives before classifier;
- false positives after classifier;
- false-positive reduction percentage;
- whale candidates before classifier;
- whales retained after classifier;
- classifier recall within the candidate set.

Important: candidate-level recall is not the same as full end-to-end whale recall.

## 7. Final End-to-End Claim

The final claim should answer:

> Does the learned classifier reduce false positives from the anomaly detector while preserving high whale recall?

Do not claim that the classifier can recover whales never proposed by the anomaly detector.

## 8. Required Final Figures

- [ ] Baseline CNN training/validation loss
- [ ] ResNet-18 training/validation loss
- [ ] Validation threshold metrics plot
- [ ] Precision-recall curve
- [ ] Final confusion matrix
- [ ] Representative true positives
- [ ] Representative false positives
- [ ] Representative false negatives
- [ ] Anomaly detector candidate overlay
- [ ] Baseline vs combined comparison figure/table

## 9. Reproducibility

Record for every final run:
- Git commit SHA;
- dataset/split version;
- model;
- pretrained weights;
- random seed;
- learning rate;
- batch size;
- epochs;
- augmentation;
- normalization;
- validation-selected decision threshold;
- best validation metric;
- final test metrics;
- checkpoint path.

## 10. Final QA

- [ ] `python -m pytest -v` passes.
- [ ] All reported numbers come from real data, not mock experiments.
- [ ] Results files correspond to the recorded Git commit.
- [ ] README instructions match the final workflow.
- [ ] `dev` passes integration tests before promotion to `main`.
