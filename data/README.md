# WhaleVision Data

Large satellite imagery and generated datasets are **not stored in normal Git history**.

## Current dataset: southern right whales (Zenodo 18776518)

| Item | Value |
| --- | --- |
| Source | I. Duporge, "Synthetic Satellite Images of Southern Right Whales and Beluga Whales", [doi:10.5281/zenodo.18776518](https://doi.org/10.5281/zenodo.18776518) |
| File | `Sythentic_SRW_Data.zip` (17.8 MB; the spelling is the publisher's) |
| MD5 | `6009106c7a5bf6ee3ca10d270498dc25` |
| License | CC BY 4.0 on the Zenodo record. The record credits the source imagery to Maxar, so do not commit images. |
| Sensors | WorldView-2, WorldView-3, GeoEye-1 (2009–2022), as stated on the record |
| Image format | 128×128, 3-channel, uint8 TIFF. No georeferencing is used. |
| Annotations | YOLO text: `class cx cy w h`, normalized; class 0 = whale |
| CRS, pixel size, scene IDs, label confidence | Not provided |

### Is it real imagery?

Likely, but not confirmed by the authors. We use only `obj_train_data/real`, `obj_val_data`
and `obj_test_data`; the generated `gen` and `gen2` folders are not used.

Evidence that these are original satellite crops:
- the publisher's folder and file names separate them from the generated images;
- they look natural, and the generated images do not;
- the counts (163/47/22 images = 70.3/20.3/9.5%) match the 70/20/10 split of real images
  that the paper reports;
- the paper reports 13 satellite scenes with 240 whales and testing on real satellite data;
  we have 242 boxes, some of them repeated across overlapping tiles.

The 70/20/10, 13-scene, 240-whale and real-test-data statements come from a team member's
reading of the paper's page and were not independently checked against the full text.
The Zenodo text still describes the dataset as "synthetic versions of sub-images".

## Reproduce

```bash
pip install -r requirements.txt certifi
python -m src.preprocessing.download
python -m src.preprocessing.build_dataset
```

Outputs, all ignored by Git:

```text
data/raw/zenodo_18776518/          downloaded archive and images
data/processed/manifest.csv        one row per crop, including its split
data/processed/summary.json        counts and leakage audit
data/processed/figures/            annotation overlay and crop samples
```

## Dataset statistics (seed 42)

| Split | Whale | Non-whale | Images | Inferred groups |
| --- | ---: | ---: | ---: | ---: |
| train | 145 | 168 | 135 | 22 |
| val | 49 | 54 | 46 | 21 |
| test | 48 | 64 | 47 | 20 |

## Split strategy

The publisher's split is **not used**. Our audit found the same whale pixels in train and val
(`whale0051` / `whale0012`) and in val and test (`whale0040` / `whale0019`).

Images are grouped when they share whale pixels (normalized cross-correlation ≥ 0.9) or when
their median water color is within 2/255 per channel. Whole groups are assigned to about
60/20/20. `scene_id` values such as `srw_group_004` are these **inferred** groups, not real
satellite scenes. The paper reports 13 scenes and we infer 63 groups, so **some scenes are in
more than one split** and scores may be optimistic. Flipped or rotated copies are not detected.

Four images with empty label files are excluded; they are listed in `summary.json`.

## Crops and labels

- `0 = non-whale`, `1 = whale`. `x_px`, `y_px` are pixels in the 128×128 source image.
- Whale crops are 64×64 windows centered on the box, resized to 224×224. A window that would
  leave the image is shifted inside it, so no padding is invented. Three boxes are longer than
  64 px and are cut off.
- Non-whale crops are 64×64 windows from the same images that touch no whale box.
- Pixel scaling: uint8 / 255, then subtract the crop's per-channel median and divide by 0.015,
  rounded from the mean within-crop standard deviation of the training crops. Pass
  `normalize=False` for raw [0, 1] pixels.
- Augmentation (flips, quarter turns, ±10% brightness) is applied to training only.
- `anomaly_score` and `component_area_px` are blank because these rows come from annotations,
  not from the anomaly detector.

## Limitations

- **Negatives are easy.** They are mostly plain water: no labeled boats, buoys or whitecaps.
  High scores here do not show that the classifier removes anomaly-detector false positives.
  That needs Dev 2 candidates, labeled with `label_candidates()`.
- Some labels may be incomplete. `whale0064.tif` shows unlabeled whale-like foam at its right
  edge. Its own non-whale crops do not include that foam, but crops from other images were not
  all checked.
- Tiles are 128×128, so this data cannot test Dev 2's detector on a full scene.
- The sample is small: one test whale is about 2 points of recall.

## Load it

```python
from src.preprocessing import make_dataloaders

loaders = make_dataloaders(
    "data/processed/manifest.csv",
    "data/raw/zenodo_18776518/Sythentic_SRW_Data",
)
# loaders["train"], loaders["val"], loaders["test"] go straight into run_experiment()
```

## Integration check (Gate A)

```bash
python -m src.preprocessing.gate_a               # scaled pixels
python -m src.preprocessing.gate_a --raw-pixels  # raw [0, 1] pixels
```

Results are recorded in `docs/EXPERIMENT_LOG.md`.

## Considered and not used

- *Whales from space* image chips (Cubaynes & Fretwell, 2022): available on request from the
  UK Polar Data Centre; name and email are shared with Maxar.
- Wilhelmina Bay features (Bamford et al., doi:10.5285/ab19aaba-12d6-44a7-89a3-7b45af0343ed):
  open, but locations in CSV, not image chips.

## Extra non-whale data and credits (Experiment 3)

Academic, non-commercial use only. Do not commit or share these images. Check each license again
before publishing anything, including trained models.

| Data | Use here | Credit | License or terms |
| --- | --- | --- | --- |
| xView | 152 boat patches (0.3 m WorldView-3) | Lam et al., 2018, [arXiv:1802.07856](https://arxiv.org/abs/1802.07856) | CC BY-NC-SA 4.0, as stated in the [xView challenge terms](https://xviewdataset.org/terms.html) |
| ShipRSImageNet V1.1 | The boat labels, and the copy of the xView tiles we used | Zhang et al., 2021, IEEE JSTARS, [doi:10.1109/JSTARS.2021.3104230](https://doi.org/10.1109/JSTARS.2021.3104230); [repository](https://github.com/zzndream/ShipRSImageNet) | Academic use only, commercial use prohibited, per the repository |
| Maxar Open Data | 739 sea, 458 plain-water and 16 boat patches, and the 53 hard negatives | Maxar Open Data Program | CC BY-NC 4.0 |

Only ShipRSImageNet's xView images are used, not its Google Earth, Airbus or Chinese-satellite
images. Maxar "sea" labels were made by an AI assistant by eye and have not been checked by a
person. See `docs/HARD_NEGATIVE_PROTOCOL.md`.
