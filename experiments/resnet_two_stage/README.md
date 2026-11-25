# ResNet-18 Two-Stage Training Experiment

## Objective
Evaluate frozen versus fine-tuned ResNet-18 for whale candidate classification.

## Experimental Setup
- GPU: NVIDIA Tesla T4 (Google Colab)
- Model: Pretrained ResNet-18
- Cross-validation: 5 folds
- Random seeds: 42, 0, 1
- Total runs: 15
- Original training settings unchanged.

## Results

| Seed | Head-only whales | Fine-tuned whales | Head-only false alarms | Fine-tuned false alarms |
|------|------------------|-------------------|------------------------|-------------------------|
| 42 | 212/242 | 226/242 | 16 | 14 |
| 0 | 209/242 | 222/242 | 25 | 14 |
| 1 | 218/242 | 229/242 | 27 | 11 |

## Findings
- Average recall improved from 88.02% to 93.25%.
- Average false alarms decreased from 22.67 to 13.
- False alarms decreased by 42.65%.
- Fine-tuning improved aggregate performance across all three seeds.
- The predefined success criterion was not met because seed 0
  detected 222 whales instead of the required 224.

## Artifacts
The two_stage directory contains all 15 individual run results
and the consolidated summary.json.

## Conclusion
Fine-tuning improved whale detection and reduced false alarms,
but did not satisfy every predefined success criterion.
