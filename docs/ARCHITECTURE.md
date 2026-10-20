# WhaleVision Architecture

```text
Raw VHR Satellite Scene
        ↓
Data / Preprocessing — Dev 3
        ↓
Statistical Anomaly Detection — Dev 2
        ↓
Interesting Points
        ↓
Candidate Crop Extraction
        ↓
Deep-Learning Classifier — Dev 1
        ↓
Whale Probability / Class
        ↓
Evaluation — Dev 1
```

## Stage 1 — Candidate Generation

The reference paper treats marine mammals as local statistical outliers. The intended implementation sequence is:

1. calculate local mean and variance;
2. standardize pixels relative to their local neighborhood;
3. combine channel-wise absolute deviations into an anomaly map;
4. threshold the anomaly map;
5. group anomalous pixels with connected components;
6. filter very small regions;
7. return region centroids as candidate "interesting points."

## Stage 2 — Candidate Classification

The learned stage receives candidate crops and predicts whale vs non-whale. A small CNN will be the educational baseline; a pretrained model can then be tested with transfer learning.

## Stage 3 — Evaluation

Primary comparison:

```text
anomaly detector alone
        vs.
anomaly detector + learned classifier
```

The main success condition is reducing false positives without a large reduction in whale recall.
