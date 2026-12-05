# 🐋 WhaleVision

**Finding whales in very-high-resolution satellite imagery: a fast statistical anomaly detector flags
unusual spots, and a deep-learning classifier (ResNet-18) removes the false alarms.**

> 🎥 **Video walkthrough:** [watch on YouTube](https://youtu.be/EVxn7e5CPQI)
>
> 📓 **Colab notebook:** [open in Colab](https://colab.research.google.com/drive/1q0sqnvZkOHRiWM9c_raVtWqXZoImmEoW?usp=sharing)

[![WhaleVision video walkthrough](https://img.youtube.com/vi/EVxn7e5CPQI/hqdefault.jpg)](https://youtu.be/EVxn7e5CPQI)

### Research question

> **Can a deep-learning classifier reduce the false positives of statistical anomaly detection while
> preserving whale recall?**

Built for CS 4337 (Fall 2026). Inspired by *Where are the Whales: A Human-in-the-loop Detection Method
for Identifying Whales in High-resolution Satellite Imagery* (Robinson et al., 2025).

## 📊 Headline result

We pasted 242 labeled whale images into 28 windows of free Maxar satellite imagery (two cyclones, a
hurricane, an earthquake site, two lakes). Then we ran two detectors on the same pixels, each followed
by the same ResNet-18 filter:

| | Published detector (Robinson et al., default settings) | WhaleVision detector |
| --- | ---: | ---: |
| Whales flagged by the detector | 20 of 242 (8.3%) | **202 of 242 (83.5%)** |
| Whales kept after the ResNet-18 filter | 19 (7.9%) | **195 (80.6%)** |
| False alarms flagged (per window) | ~10 | ~3,800 |
| False alarms left after the filter (per window) | 0 | **~3.4** |

The filter removed **99.9%** of our detector's false alarms (it kept 475 of 528,761 over five folds) and
kept 195 of the 202 whales it was shown. On whale crops alone, with no detector, it recognized
234 of 242 (96.7%). Full numbers: [`docs/MS_WHALE_CHECK_PROTOCOL.md`](docs/MS_WHALE_CHECK_PROTOCOL.md).

## 🔬 How it works

```text
Satellite scene (Maxar, very high resolution)
      ↓
Anomaly detector: rolling-window standardization against nearby water,
threshold, connected components  →  candidate points
      ↓
64 × 64 px crop around each candidate
      ↓
ResNet-18 classifier (ImageNet weights, fine-tuned)
trained on whales + hard negatives: rough water, whitecaps, boats
      ↓
Whale candidates for a human to review
```

## 🧪 Experiments

Every experiment has a protocol written **before** it was run, and all results are reported, including
the ones that did not go our way.

| Experiment | What it tests | Protocol |
| --- | --- | --- |
| Baseline CNN vs ResNet-18 | Classifier choice on Zenodo whale tiles, 5-fold CV | [RESNET18](docs/RESNET18_PROTOCOL.md) |
| Hard-negative mining | Adding boats, sea objects and pasted non-whales; 3 seeds | [HARD_NEGATIVE](docs/HARD_NEGATIVE_PROTOCOL.md) |
| Robustness / pasting control | Does the model rely on pasting marks? | [ROBUSTNESS](docs/ROBUSTNESS_PROTOCOL.md) |
| Rough water and lake whitecaps | False alarms on real Maxar rough water | [WHITECAP](docs/WHITECAP_PROTOCOL.md), [LAKE_FULL_TEST](docs/LAKE_FULL_TEST_PROTOCOL.md) |
| Published detector on Maxar | Robinson et al.'s released detector + our filter (297 flagged, 0 kept) | [MS_DETECTOR_TEST](docs/MS_DETECTOR_TEST_PROTOCOL.md) |
| Pasted whales, detector comparison | The headline result above | [MS_WHALE_CHECK](docs/MS_WHALE_CHECK_PROTOCOL.md) |

Other highlights:
- On the Zenodo whale tiles (5-fold CV), the chosen model (version C) found **230 of 242** whales and
  kept **12 of 53** detector false alarms.
- Hard-negative training cut boats called whale from **161 to 14 of 245**.
- On real Great Slave Lake whitecaps, it kept **42 of 13,065** detector candidates (0.3%).

## ⚠️ Limitations

- Whales in the Maxar tests are **pasted**, not real whales in those scenes, and the Zenodo whale images
  are synthetic. No public satellite scene has labeled whales at this resolution.
- The published detector ran only at its default settings. Its default maximum spot size is likely
  smaller than most whales; larger settings were not tried.
- Most experiments use one training seed; the main model was repeated over 3 seeds.

## 👥 Team

| Member | Contribution |
| --- | --- |
| **Samrakshyan Adhikari** (project lead) | Project idea, anomaly detector, data pipeline, integration, experiment design and runs, Maxar evaluations |
| **Towsif Hassan** | Project documentation, baseline CNN, ResNet-18 training and evaluation code |
| **Sugam Pandey** | Maxar hard-negative patch collection, two-stage ResNet-18 experiment |

## 📁 Project structure

```text
src/
├── preprocessing/       data loading, crops, splits
├── anomaly_detection/   rolling-window standardization, thresholds, candidates
├── models/              baseline CNN, ResNet-18 transfer learning, training
├── evaluation/          metrics, thresholds, reporting
├── integration/         end-to-end experiments (Zenodo, Maxar, lakes, detector comparison)
└── pipeline.py
docs/                    protocols and results for every experiment
notebooks/               Colab notebook for GPU runs
tests/                   110+ unit tests
```

## ⚙️ Setup

```bash
git clone https://github.com/cyber-kuro/WhaleVision.git
cd WhaleVision
python -m venv .venv
source .venv/bin/activate        # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest                 # run the tests
```

Training and the Maxar experiments need a GPU; the [Colab notebook](https://colab.research.google.com/drive/1q0sqnvZkOHRiWM9c_raVtWqXZoImmEoW?usp=sharing)
runs them end to end. For example, the detector comparison:

```bash
python -m src.integration.ms_whale_check --models <folder with resnet18_armC_fold*.pt> --output <output folder>
```

## 📚 Data and credits

- **Whale tiles:** Duporge et al., synthetic whale dataset, [Zenodo 18776518](https://zenodo.org/records/18776518).
- **Satellite imagery:** [Maxar Open Data Program](https://www.maxar.com/open-data) (CC BY-NC 4.0).
- **Boats:** xView and ShipRSImageNet.
- **Published detector:** Robinson et al. (2025), released as Microsoft's
  [`whales`](https://github.com/microsoft/whales) tool (MIT license).

Development workflow: see [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`docs/ROADMAP.md`](docs/ROADMAP.md).
