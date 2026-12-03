# ResNet-18 Two-Stage Training Experiment

## Objective

Check whether training only the last layer of a pretrained ResNet-18 first, then fine-tuning all layers, helps classify whale candidates from the anomaly detector.

## Code and rules

- Code: `src/integration/compare_two_stage.py`
- Rules: `docs/RESNET18_PROTOCOL.md` (arm 3, a secondary experiment)
- Both were on the branch `feature/integration-comparison` when this was run.
- Command: `python -u -m src.integration.compare_two_stage --output <folder>`

## Setup

- Google Colab, NVIDIA Tesla T4
- Pretrained ResNet-18, 5 grouped folds, seeds 42, 0 and 1 (15 runs)
- Stage 1, head only: all layers frozen except the last, 5 epochs, learning rate 0.001
- Stage 2, fine-tuned: all layers trained, 10 epochs, learning rate 0.0001
- No settings were changed.

## Results

All methods use the same 242 annotated whales and the same detector candidates. Each cell reports whales found, false alarms.

| Method | Seed 42 | Seed 0 | Seed 1 |
| --- | --- | --- | --- |
| Detector alone | 233, 53 | 233, 53 | 233, 53 |
| Two-stage, head only | 212, 16 | 209, 25 | 218, 27 |
| Two-stage, fine-tuned | 226, 14 | 222, 14 | 229, 11 |
| Plain fine-tuning, original run | 228, 9 | 230, 9 | 225, 8 |
| Plain fine-tuning, rerun | 230, 13 | 230, 15 | 228, 9 |

Whales found in test group 1 (of 49):

| Method | Seed 42 | Seed 0 | Seed 1 |
| --- | --- | --- | --- |
| Head only | 32 | 30 | 40 |
| Fine-tuned | 48 | 43 | 48 |

## Findings

- **Compared with head only:** average recall rose from 88.02% to 93.25%, and average false alarms fell from 22.67 to 13 (42.65% fewer).
- **Compared with the detector alone:** average false alarms fell from 53 to 13, while whales found fell from 233 to 225.7 on average.
- **Compared with plain fine-tuning:** roughly a tie. Two-stage found slightly fewer whales on average, and the differences are about as large as those between repeat runs. This is a descriptive comparison, not a statistical equivalence test.
- **Preset rule: not met.** The rule needed at least 224 whales and fewer than 40 false alarms for every seed. Seed 0 found 222.

## Limits

- The 228 image tiles are mostly calm water, and every tile contains a whale.
- Some satellite scenes may be in more than one fold.
- Boats and open-ocean whitecaps are not included.

## Files

`two_stage/` holds the 15 run results and `summary.json`, including every candidate's score.

To reproduce the summary from the individual saved runs, execute from the repository root:

```sh
python src/evaluation/summarize_two_stage.py
```
