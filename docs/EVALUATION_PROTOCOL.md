# Phase 1 Evaluation Protocol

**Owner:** Dev 1 — Project Manager + Deep Learning & Evaluation Engineer  
**Status:** M1 baseline protocol; candidate-matching details remain provisional until the dataset and coordinate system are confirmed.

## 1. Why We Need Two Evaluation Levels

WhaleVision has two different stages, so a single accuracy number is not enough.

### Stage A — Statistical Candidate Generation

The anomaly detector asks:

> Did we propose a candidate near each real whale?

The primary quantity for this stage is **candidate recall**. False-positive workload also matters because the paper-style detector may generate many non-whale candidates.

### Stage B — Whale / Non-whale Classification

The deep-learning classifier asks:

> Given a candidate crop, is this actually a whale?

This stage will use binary-classification metrics.

## 2. Label Convention

For the first classifier:

```text
1 = whale
0 = non-whale
```

The **positive class is whale**.

This convention must stay consistent across preprocessing, training, evaluation, and saved predictions.

## 3. Confusion-Matrix Counts

For classification:

- **TP — True Positive:** actual whale, predicted whale.
- **FP — False Positive:** actual non-whale, predicted whale.
- **FN — False Negative:** actual whale, predicted non-whale.
- **TN — True Negative:** actual non-whale, predicted non-whale.

## 4. Required Metrics

### Precision

```text
precision = TP / (TP + FP)
```

Interpretation:

> Of everything the classifier called a whale, what fraction was actually whale?

### Recall

```text
recall = TP / (TP + FN)
```

Interpretation:

> Of all real whales in the evaluated candidate set, what fraction did the classifier retain?

Recall is especially important for WhaleVision because reducing false positives is not useful if the classifier removes many real whales.

### F1-score

```text
F1 = 2 × precision × recall / (precision + recall)
```

F1 summarizes the balance between precision and recall.

## 5. Required Phase 1 Report

Every final Phase 1 classifier result should report at least:

| Quantity | Required? |
| --- | --- |
| TP | Yes |
| FP | Yes |
| FN | Yes |
| TN | Yes for crop-level classification |
| Precision | Yes |
| Recall | Yes |
| F1 | Yes |
| Confusion matrix | Yes |
| Decision threshold | Yes |
| Dataset split used | Yes |
| Git commit / experiment ID | Yes |

## 6. Candidate-Generator Evaluation

The paper evaluates an interesting point as a hit when it falls within a distance threshold of an annotated whale. For our implementation, the matching rule must be **configurable** and frozen only after Dev 3 confirms the dataset coordinate system / spatial resolution.

Provisional record for each candidate:

```text
scene_id
candidate_id
x_px
y_px
anomaly_score
component_area_px
optional component_area_m2
optional latitude
optional longitude
```

The candidate-generator evaluation should eventually report:

- number of annotated whales;
- number of whales matched by at least one candidate;
- candidate recall;
- total candidate count;
- false-positive / unmatched candidate count;
- candidate density or workload per scene when area metadata are available.

## 7. No Test-set Tuning

The test split is for final evaluation, not for choosing:
- crop size;
- augmentation;
- model architecture;
- learning rate;
- probability threshold;
- anomaly threshold;
- matching radius.

Those decisions should be made from training/validation data or fixed from the research protocol.

## 8. M1 Sanity Example

For:

```text
y_true = [1, 1, 1, 1, 0, 0, 0, 0]
y_pred = [1, 1, 1, 0, 1, 1, 0, 0]
```

the hand-calculated counts are:

```text
TP = 3
FP = 2
FN = 1
TN = 2
```

Therefore:

```text
precision = 3 / 5 = 0.60
recall    = 3 / 4 = 0.75
F1        = 0.6667
```

`tests/test_evaluation.py` must reproduce these values.

## 9. What Is Still Pending Team Confirmation?

The following items are intentionally not frozen in M1:

- exact candidate-to-whale matching distance;
- exact crop size;
- whether the first classifier uses RGB only or another channel selection;
- normalization values;
- final train/validation/test split strategy;
- final decision threshold.

Those depend on Dev 2 / Dev 3 outputs and should not be guessed before the data are inspected.


## 10. Validation-Only Decision Threshold Selection

The classifier produces a whale probability for each candidate. The final whale/non-whale decision does not have to use an automatic 0.50 cutoff.

The team should:

1. collect predictions on the validation split;
2. sweep multiple whale-probability thresholds;
3. calculate precision, recall, and F1 at each threshold;
4. select a threshold according to the predefined validation policy;
5. freeze the selected threshold;
6. evaluate the held-out test split with that frozen threshold.

Initial policy:

> Among thresholds satisfying the required minimum validation recall, choose the threshold with the highest precision. Break ties using higher F1 and then the higher threshold.

The minimum recall target must be stated in the experiment record. If no tested threshold satisfies it, report that result rather than tuning on the test set.

The final test set must never be used to select the decision threshold.
