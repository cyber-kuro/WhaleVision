# Full Lake Test and Whales on Lake Water

Written 2026-11-28 **before** running. Experiment 4 and the robustness check had already scored the
100 strongest detector candidates per lake area (`docs/WHITECAP_PROTOCOL.md`). No training; the five
saved version C models from Experiment 3 (seed 42) are used with their saved thresholds and detector
settings.

## Why
1. Experiment 4 scored only the 100 candidates per area with the highest anomaly score (the mean
   anomaly value of the spot). Weaker candidates were never scored.
2. A model that rejects lake whitecaps might simply reject unfamiliar lake water. Whales placed on that
   water test this.

## Test 1: every candidate
Each model's detector runs on every water area in `data/processed/rough_areas.csv` with role `test`
(Great Slave and Okanagan lakes, and Hurricane Ian off Florida), skipping areas labeled land, cloud or
bad. **Every** candidate is scored, with no limit. Reported per site and area label: candidates
flagged, kept as whale, and kept share. The strongest-100 subset is also reported, to compare with
Experiment 4.

## Test 2: whales on lake water
Plain lake-water patches are 128×128 windows from the lake areas whose 64 px centre crop contains no
detector candidate. Each model's test-fold whales are pasted, once each, onto random lake patches, and
separately onto random patches of the test fold's own Zenodo water (the pasting-control baseline).
Pasting is the same as in Experiment 3.

## Decided in advance
- Report the kept share on all Great Slave whitecap candidates, pooled over the five models.
- **The lake result is not just unfamiliar water** if pooled recognition of whales on lake water is
  within 10 percentage points of whales on Zenodo water.

All models and sites are reported. Nothing is tuned or rerun after seeing results.

## Limits
One seed. Lake areas come from two image sets and one day each. Area labels were made by Claude by eye.
Pasted whales are not real whales.

## Results (2026-11-28, Colab T4, version C, seed 42, 5 models pooled)
### Test 1: every candidate
| Site / area label | Candidates flagged | Kept as whale | Kept share | Strongest 100s (Experiment 4 subset) |
| --- | ---: | ---: | ---: | --- |
| Great Slave / whitecaps | 13,065 | 42 | 0.3% | 9 of 4,000 |
| Great Slave / glint or ripples | 1,379 | 3 | 0.2% | 3 of 995 |
| Okanagan / glint or ripples | 10,814 | 7 | 0.1% | 2 of 1,500 |
| Okanagan / calm | 280 | 0 | 0% | 0 of 280 |
| Ian / glint or ripples | 37,550 | 0 | 0% | 0 of 5,598 |
| Ian / whitecaps | 23,625 | 1 | 0.004% | 0 of 3,500 |
| Ian / calm | 47 | 0 | 0% | 0 of 47 |

Great Slave whitecaps kept per fold: 0, 8, 5, 0, 29 (of about 2,400–2,800 each).
The strongest-100 subset reproduced Experiment 4 exactly (9 of 4,000).

### Test 2: whales on lake water
| Pasted onto | Recognized, of 242 |
| --- | ---: |
| Plain lake water (Great Slave, Okanagan) | 219 (90.5%) |
| Test fold’s own Zenodo water | 238 (98.3%) |

Per fold, lake: 42, 48, 38, 46, 45; Zenodo: 46, 49, 48, 48, 47.

**Reading:** scoring every candidate, version C kept 42 of 13,065 Great Slave whitecap spots (0.3%),
so the strongest-100 sample did not hide many errors. Whales on lake water were recognized 7.8 points
less often than on Zenodo water, inside the preset 10-point margin, so the lake result is **not just**
a rejection of unfamiliar water. The drop is real, though, and largest in fold 2 (38 of 48).
