# WhaleVision Data

Large satellite imagery and generated datasets are **not stored in normal Git history**.

Expected local structure:

```text
data/
├── raw/
├── processed/
├── train/
├── val/
└── test/
```

Dev 3 should document:
- dataset/source name;
- access/download instructions;
- scene identifiers;
- spatial resolution;
- spectral channels/bands;
- file and annotation formats;
- coordinate reference system when relevant;
- number of whale examples;
- train/validation/test split strategy.

Avoid train/test leakage. Where feasible, use scene-level or geographically separated splits instead of randomly splitting highly overlapping crops.
