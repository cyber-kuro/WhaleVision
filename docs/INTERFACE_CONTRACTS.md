# M1 Interface Contracts

**Purpose:** Give Dev 2 and Dev 3 a concrete starting point so their modules can connect to Dev 1's classifier and evaluation code.

**Status:** **PROVISIONAL v0.1** — proposed by Dev 1. Dev 2 and Dev 3 must review before these contracts are marked final.

---

## 1. Shared Label Convention

For the initial binary classifier:

```text
0 = non-whale
1 = whale
```

Do not silently reverse this mapping in any module.

---

## 2. Model Input Contract — Dev 3 → Dev 1

### Single candidate crop

The initial classifier should receive:

```text
dtype: torch.float32
shape: [C, H, W]
```

### Initial proposed shape

```text
C = 3
H = 224
W = 224
```

This is a practical first interface, **not yet a scientific claim that 224×224 RGB is optimal**.

### Batched shape

PyTorch training batches should be:

```text
[B, C, H, W]
```

### Required sample fields

The dataset loader should expose at least:

```python
{
    "image": Tensor[C, H, W],
    "label": int,              # 0 non-whale, 1 whale
    "candidate_id": str,
    "scene_id": str,
}
```

Useful optional metadata can be returned separately or attached in a metadata dictionary.

### Normalization

Normalization is **TBD** until the first model family is chosen.

Rules:
- training and validation/test preprocessing must document normalization;
- validation/test must not use random augmentation;
- raw satellite pixel scaling must not be hidden or changed silently.

---

## 3. Candidate Metadata Contract — Dev 2 → Dev 3 / Dev 1

Each anomaly candidate should have a unique record.

### Required fields

| Field | Meaning |
| --- | --- |
| `scene_id` | Stable identifier for source scene |
| `candidate_id` | Unique candidate identifier within project |
| `x_px` | Candidate center x / column in source pixels |
| `y_px` | Candidate center y / row in source pixels |
| `anomaly_score` | Scalar anomaly score associated with candidate |
| `component_area_px` | Connected-component area in pixels |

### Required later for supervised classification

| Field | Meaning |
| --- | --- |
| `label` | `0 = non-whale`, `1 = whale`, or temporarily unknown before annotation matching |
| `split` | `train`, `val`, or `test` once assigned |
| `crop_path` | Path or stable identifier for extracted candidate crop |

### Optional when available

| Field | Meaning |
| --- | --- |
| `component_area_m2` | Physical component area |
| `latitude` | Geographic latitude |
| `longitude` | Geographic longitude |
| `source_annotation_id` | Matched whale annotation identifier |
| `matching_distance` | Distance from candidate to matched whale under the frozen evaluation rule |

---

## 4. Coordinate Convention

Until Dev 3 confirms dataset details:

```text
x_px = image column, increasing left → right
y_px = image row, increasing top → bottom
```

The origin is the upper-left pixel.

Any geographic coordinate conversion must be documented with the source CRS / geotransform.

---

## 5. Traceability Requirement

A final prediction must be traceable backward:

```text
prediction
   ↓
candidate_id
   ↓
crop
   ↓
candidate coordinates
   ↓
source scene
   ↓
ground-truth annotation (when available)
```

Do not create anonymous crops such as `image123.png` without metadata connecting them to their source scene.

---

## 6. Split Rule

The split assignment belongs to the **underlying source data / candidate record**, not to a training script created on the fly.

The same whale, overlapping crop, or effectively duplicated image content must not appear in both training and validation/test sets.

The final split policy will be reviewed after Dev 3 inspects the actual dataset.

---

## 7. Change Control

If a member needs to change:
- crop dimensions;
- channel count/order;
- coordinate convention;
- label mapping;
- candidate CSV fields;
- split naming;
- normalization;

they should document the proposed change in a GitHub Issue or Pull Request before merging it into `dev`.

---

## 8. Items Dev 2 Must Review When Joining

- Are `x_px` / `y_px` sufficient for anomaly output?
- Which anomaly score should be attached to a connected component?
- Is component area available in pixels and/or square meters?
- What other connected-component statistics are useful?

## 9. Items Dev 3 Must Review When Joining

- Is RGB available for every selected scene?
- Is 224×224 a sensible first crop size given the imagery resolution?
- How should annotations be matched to candidate crops?
- What split unit prevents leakage: scene, geographic region, whale instance, or another grouping?
- How should source pixel values be scaled before conversion to float tensors?
