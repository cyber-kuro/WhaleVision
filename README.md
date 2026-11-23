# 🐋 WhaleVision

Human-in-the-loop whale detection in very-high-resolution satellite imagery using computer vision and deep learning.

## 👥 Team

| Team Member | Role | Main Responsibilities |
| --- | --- | --- |
| **Towsif Hassan** | **Dev 1: Project Manager + Deep Learning & Evaluation Engineer** | Project coordination, deep-learning models, training, evaluation, experiment tracking, integration |
| **Member 2** | **Dev 2: Computer Vision & Anomaly Detection Engineer** | Rolling-window standardization, anomaly maps, thresholding, connected components, candidate generation |
| **Member 3** | **Dev 3: Data & Preprocessing Engineer** | Dataset acquisition, preprocessing, annotations, candidate crops, data splits, augmentation |

> Replace Member 2 and Member 3 after their names/GitHub usernames are confirmed.

## 🛰️ Current Project

WhaleVision is inspired by **"Where are the Whales: A Human-in-the-loop Detection Method for Identifying Whales in High-resolution Satellite Imagery."**

The project will first reproduce the paper-style statistical candidate generation pipeline and then train a deep-learning classifier to distinguish whale candidates from non-whale anomalies such as waves, ships, debris, and other ocean objects.

### Research Question

> **Can a deep-learning classifier reduce false positives produced by statistical anomaly detection while preserving high whale recall?**

- 🗺️ [Complete roadmap](docs/ROADMAP.md)
- 📋 [Project plan](PROJECT_PLAN.md)
- ✅ [Phase 1 plan](docs/PHASE1_PLAN.md)
- ✅ [Phase 2 plan](docs/PHASE2_PLAN.md)
- ✅ [Phase 3 plan](docs/PHASE3_PLAN.md)
- ✅ [Phase 4 plan](docs/PHASE4_PLAN.md)
- 🏗️ [Architecture](docs/ARCHITECTURE.md)
- 🧪 [Experiment log](docs/EXPERIMENT_LOG.md)
- 🤝 [Contribution workflow](CONTRIBUTING.md)

## 🔬 System Architecture

```text
Satellite Imagery
      ↓
Preprocessing (Dev 3)
      ↓
Statistical Anomaly Detection (Dev 2)
      ↓
Interesting Points / Candidate Crops
      ↓
Deep-Learning Classifier (Dev 1)
      ↓
Whale / Non-whale
      ↓
Evaluation (Dev 1)
```

## 👨‍💻 Who Owns What

| Dev | Focus | Primary Areas |
| --- | --- | --- |
| **1** | PM, deep learning, evaluation, integration | `src/models/`, `src/evaluation/`, `src/pipeline.py` |
| **2** | Computer vision and statistical anomaly detection | `src/anomaly_detection/` |
| **3** | Data engineering and preprocessing | `src/preprocessing/`, `data/` |

## 📁 Project Structure

```text
WhaleVision/
├── README.md
├── PROJECT_PLAN.md
├── CONTRIBUTING.md
├── requirements.txt
├── data/
│   └── README.md
├── docs/
│   ├── ARCHITECTURE.md
│   └── EXPERIMENT_LOG.md
├── src/
│   ├── preprocessing/
│   ├── anomaly_detection/
│   ├── models/
│   ├── evaluation/
│   └── pipeline.py
└── tests/
```

## ⚙️ Setup

```bash
git clone https://github.com/cyber-kuro/WhaleVision.git
cd WhaleVision
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 🌿 Git Workflow

WhaleVision uses a three-level branch model:

```text
individual member branch
        ↓ Pull Request
       dev
        ↓ completed-phase promotion PR
       main
```

- Members work only on their designated individual branches.
- All routine PRs target `dev`.
- `dev` is the integration branch.
- `main` is the **ship branch** and is updated only after a full phase passes its exit criteria.
- Do not commit directly to `dev` or `main`.

See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`docs/ROADMAP.md`](docs/ROADMAP.md) for the exact workflow and execution order.

## 📊 Evaluation

The project will report:
- precision
- recall
- F1-score
- confusion matrix
- false positives
- false negatives

Primary comparison:

```text
Statistical anomaly detector
        vs.
Statistical anomaly detector + deep-learning classifier
```

## 🚧 Current Status

**Active sprint — independence-first build. Follow [`docs/ROADMAP.md`](docs/ROADMAP.md) and complete each phase gate in order.**
