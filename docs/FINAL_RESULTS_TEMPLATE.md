# WhaleVision Final Results Template

> **Do not copy mock/synthetic metrics into this file as final scientific results.**
> Fill this template only with real-data experiments.

## 1. Dataset Summary

| Item | Value |
| --- | --- |
| Dataset / scenes | TBD |
| Spatial resolution | TBD |
| Input channels | TBD |
| Whale examples | TBD |
| Non-whale examples | TBD |
| Train examples | TBD |
| Validation examples | TBD |
| Test examples | TBD |
| Split strategy | TBD |

---

## 2. Statistical Anomaly Baseline

| Metric | Result |
| --- | ---: |
| Annotated whales | TBD |
| Whales matched by candidates | TBD |
| Candidate recall | TBD |
| Total candidates | TBD |
| Unmatched / false candidates | TBD |
| Threshold / quantile | TBD |
| Kernel size | TBD |
| Minimum area | TBD |

---

## 3. Classifier Comparison

| Metric | Baseline CNN | ResNet-18 |
| --- | ---: | ---: |
| Validation-selected threshold | TBD | TBD |
| Test TP | TBD | TBD |
| Test FP | TBD | TBD |
| Test FN | TBD | TBD |
| Test TN | TBD | TBD |
| Precision | TBD | TBD |
| Recall | TBD | TBD |
| F1 | TBD | TBD |

Selected final classifier: **TBD**

Selection reason: **TBD**

---

## 4. Combined System

| Metric | Anomaly Only | Anomaly + Classifier |
| --- | ---: | ---: |
| Candidate count | TBD | TBD |
| False positives | TBD | TBD |
| Whale candidates retained | TBD | TBD |
| Candidate-level whale recall | N/A / TBD | TBD |

### Reduction

```text
Candidate reduction: TBD %
False-positive reduction: TBD %
```

---

## 5. Main Research Question

> Can a deep-learning classifier reduce false positives produced by statistical anomaly detection while preserving high whale recall?

### Evidence

- False positives before classifier: TBD
- False positives after classifier: TBD
- False-positive reduction: TBD%
- Candidate-level whale recall after classifier: TBD
- End-to-end whale recall, if computed against all annotations: TBD

### Conclusion

TBD.

---

## 6. Threshold Selection

Validation recall target: **TBD**

Chosen probability threshold: **TBD**

Reason:
TBD.

Do not state that the threshold was chosen using the test set.

---

## 7. Error Analysis

### False Positives

Common patterns:
- TBD
- TBD
- TBD

### False Negatives

Common patterns:
- TBD
- TBD
- TBD

### Hard Negatives

Examples:
- whitecaps;
- waves;
- ships;
- debris;
- TBD based on actual data.

---

## 8. Limitations

Possible items to confirm from actual experiments:
- limited labeled whale data;
- scene/environment variability;
- rough-water false positives;
- dependence on anomaly proposal recall;
- possible class imbalance;
- limited geographic/species coverage.

Only include limitations supported by the actual project/data.

---

## 9. Final Run Record

```text
Git commit:
Dataset/split:
Model:
Pretrained:
Seed:
Learning rate:
Batch size:
Epochs:
Augmentation:
Normalization:
Decision threshold:
Checkpoint:
Test metrics file:
```
