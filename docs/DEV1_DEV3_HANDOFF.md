# Dev 1 → Dev 3 Integration Handoff

## Purpose

Dev 1's ML/DL training and evaluation stack is complete and can continue independently of Dev 3's unfinished data pipeline.

Dev 3 does **not** need to rewrite Dev 1 code.

The integration goal is simply:

```text
Dev 3 DataLoaders
      ↓
src.experiments.runner.run_experiment(...)
      ↓
training / validation / inference / metrics
```

---

## What Dev 1 Already Provides

Dev 1 has completed and verified:

- baseline CNN;
- ResNet-18 option;
- reusable training loop;
- reusable validation loop;
- checkpoint saving;
- prediction export;
- precision / recall / F1;
- confusion matrix;
- training-history plots;
- generic experiment runner;
- mock experiment runner;
- anomaly-candidate filtering comparison;
- automated tests.

Latest verified local test result:

```text
21 passed
```

---

## What Dev 3 Must Provide

Dev 3 only needs to produce compatible train / validation / test DataLoaders.

### Required batch contract

Each batch should provide:

```python
{
    "image": Tensor[B, 3, 224, 224],
    "label": Tensor[B],
    "candidate_id": ...,
    "scene_id": ...,
}
```

### Label convention

```text
0 = non-whale
1 = whale
```

### Image requirements

```text
dtype: torch.float32
shape: [B, 3, 224, 224]
```

Validation/test preprocessing must be deterministic.

---

## Integration Example

Once Dev 3 has DataLoaders:

```python
from src.experiments.runner import run_experiment

result = run_experiment(
    train_loader=train_loader,
    val_loader=val_loader,
    test_loader=test_loader,
    output_dir="results/real_resnet18",
    model_name="resnet18",
    epochs=10,
    learning_rate=1e-4,
    seed=42,
    pretrained=True,
)
```

Dev 3 should not change `run_experiment()` unless the shared interface contract changes for a documented reason.

---

## If Dev 3 Cannot Produce the Exact Contract

Do not silently modify Dev 1 code.

Instead:

1. document the mismatch;
2. open/update a GitHub Issue;
3. add a small adapter in Dev 3's preprocessing/data module;
4. keep the Dev 1 training API stable when possible.

Example adapter responsibilities:
- convert HWC → CHW;
- convert uint8/uint16 → float32;
- resize to 224×224;
- map labels to 0/1;
- provide candidate_id / scene_id.

---

## Independence Rule

Dev 1 may continue:
- model experiments on mock/fixed DataLoaders;
- transfer-learning configuration;
- evaluation/reporting code;
- result-table templates;
- error-analysis tooling;
- final comparison code;
- documentation.

Dev 1 does **not** need to wait for Dev 3 unless a task specifically requires real whale imagery.

---

## Final Integration Responsibility

Dev 3 owns the data-side adapter into the frozen contract.

Dev 1 owns the model/evaluation side.

The integration checkpoint is successful when:

```text
Dev 3 real DataLoader
        ↓
Dev 1 run_experiment()
        ↓
checkpoint + predictions + metrics + figures
```

with no changes required to the core Dev 1 training loop.
