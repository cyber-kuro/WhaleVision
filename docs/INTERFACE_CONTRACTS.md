# WhaleVision Interface Contracts

**Purpose:** Let all three developers work independently without waiting for another module to be completed.

**Status:** **FROZEN PARALLEL-BUILD CONTRACT v1 for the current sprint.**

These values are not claims that they are scientifically optimal. They are engineering contracts chosen so the team can build in parallel. Change them only if an integration test demonstrates a real incompatibility.

---

## 1. Shared Label Convention

```text
0 = non-whale
1 = whale
```

Do not silently reverse this mapping.

---

## 2. Model Input Contract — Dev 3 → Dev 1

Single crop:

```text
dtype: torch.float32
shape: [3, 224, 224]
```

Batch:

```text
[B, 3, 224, 224]
```

Required dataset sample:

```python
{
    "image": Tensor[3, 224, 224],
    "label": int,              # 0 non-whale, 1 whale
    "candidate_id": str,
    "scene_id": str,
}
```

Dev 1 must be able to develop using fake tensors with this exact shape before real crops exist.

Normalization may be model-specific, but it must be explicit and reproducible.

---

## 3. Model Output Contract — Dev 1

Initial binary classifiers return:

```text
logits shape: [B, 2]
class 0 = non-whale
class 1 = whale
```

Evaluation/inference must be able to derive:
- predicted class;
- whale probability;
- candidate_id;
- scene_id.

---

## 4. Candidate Metadata Contract — Dev 2 → Dev 3 / Dev 1

Required:

| Field | Meaning |
| --- | --- |
| `scene_id` | Stable source-scene identifier |
| `candidate_id` | Unique candidate identifier |
| `x_px` | Candidate center column |
| `y_px` | Candidate center row |
| `anomaly_score` | Candidate anomaly score |
| `component_area_px` | Connected-component area in pixels |

Added before supervised training:

| Field | Meaning |
| --- | --- |
| `label` | 0 non-whale / 1 whale |
| `split` | train / val / test |
| `crop_path` | Crop path or stable crop identifier |

Optional when available:
- component_area_m2;
- latitude;
- longitude;
- source_annotation_id;
- matching_distance.

---

## 5. Coordinate Convention

```text
x_px = image column, left → right
y_px = image row, top → bottom
origin = upper-left pixel
```

Any geographic conversion must document the CRS/geotransform.

---

## 6. Traceability

Every final prediction must map backward:

```text
prediction
 ↓
candidate_id
 ↓
crop
 ↓
x_px / y_px
 ↓
scene_id
 ↓
ground-truth annotation when available
```

Anonymous crops without source metadata are not acceptable.

---

## 7. Split Rule

The split belongs to the source/candidate record, not a training script that randomly re-splits every run.

Do not place the same whale, strongly overlapping crop, or effectively duplicated image content in both train and validation/test.

---

## 8. Independent Development Fixtures

### Dev 1
Use fake tensors:

```python
images = torch.randn(B, 3, 224, 224)
labels = torch.randint(0, 2, (B,))
```

### Dev 2
Use synthetic/test RGB arrays and emit the required candidate fields.

### Dev 3
Use real data when available, but the loader/cropper must still satisfy the shape and metadata contract without requiring Dev 2 code.

---

## 9. Change Control

Do not change these without documenting the reason in a PR:
- 0/1 label mapping;
- 3-channel model input;
- 224×224 interface size;
- model output class order;
- coordinate convention;
- required candidate fields;
- split names.

If integration proves a change is necessary, update this file first and then adapt all affected modules.
