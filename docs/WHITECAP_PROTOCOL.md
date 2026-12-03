# Experiment 4: Training on Rough Water (Hard-Negative Mining)

Written 2026-11-25 **after** Experiment 3 and **before** any Experiment 4 model was trained. The
robustness test may or may not have run by then; its results are not used to choose anything here.

**Question:** Does adding rough-water spots that fool arm C reduce whitecap false alarms without
losing whales?

## Data
- Water areas in `data/processed/rough_areas.csv` (Maxar Open Data, 1024x1024 px), fetched from
  the public source by `src/integration/fetch_areas.py`. Areas labeled land, cloud or bad (by Claude,
  by eye, unchecked) are dropped. All other areas are assumed not to contain whales.
- **Train:** Melissa and Tonga. **Validation:** Kalmaegi. **Test:** Great Slave, Okanagan and Ian, as in
  `docs/ROBUSTNESS_PROTOCOL.md`. Emnati and Chido are excluded (possible whale season).
- No image set appears in two roles.

## Arm E
Arm C's training data plus, per fold, hard negatives from the train areas:
1. The fold's detector runs on each train area; the 60 candidates with the highest anomaly score
   per area are kept.
2. The fold's saved **arm C model** scores them. The 300 highest scores and 100 random others are
   added as not-whale. All other settings match arm C (seed 42).
3. Validation adds the 10 highest-scored candidates per Kalmaegi area (by the same C model), and the
   threshold uses the same 0.90 recall rule.

Arm C's saved models are the comparison; they are scored on the same data, not retrained.

## Decided in advance
Arm E **helps** if, compared with arm C (seed 42, same folds):
- the kept share of Great Slave whitecap candidates is lower in at least 4 of 5 folds;
- at least 224 Zenodo whales are found;
- boats called whale are at most C's count plus 5, of 245;
- transplanted whales recognized are at least C's rate minus 5 points.

All folds and sites are reported. Nothing is tuned or rerun after seeing results.

## Limits
Mined spots are assumed, not verified, to be non-whales; no person reviewed the mined crops. Most train
areas are from one storm. One whitecap lake scene. One seed. Pasting limits from Experiment 3 remain.
The seed 42 C models also defined the mining, so this is a follow-up, not an independent test.

## Results (2026-11-25, Colab T4, seed 42)
| Measure, pooled over 5 folds | C (Experiment 3) | E (+ mined rough water) |
| --- | ---: | ---: |
| Zenodo whales found, of 242 | 230 | 225 |
| Zenodo false alarms | 12 | 13 |
| Boats called whale, of 245 | 14 | 10 |
| Transplanted whales recognized, of 242 | 238 | 229 |
| Great Slave whitecap candidates kept, of 4000 scored (13,065 flagged) | 9 | 1 |
| Great Slave glint or ripples kept, of 995 scored | 3 | 0 |
| Okanagan glint or ripples kept, of 1500 scored | 2 | 0 |
| Ian (Florida) kept, of 9145 scored | 0 | 0 |
| Great Slave whitecaps kept, % per fold | 0.0, 0.1, 0.1, 0.0, 0.9 | 0.0, 0.0, 0.0, 0.0, 0.1 |
| **Helps (preset rule)** | - | **no** |

E met three parts of the rule (225 whales; 10 boats; transplanted 94.6% against 98.3%) but was lower
than C on lake whitecaps in only 3 of 5 folds. **The rule had a flaw:** in two folds C already kept 0,
so E could not be lower. The rule is reported as written.

**Main reading:** arm C, which never trained on whitecaps, kept 9 of the 4000 strongest Great Slave
whitecap candidates (0.2%). The detector alone flagged 13,065 candidates there over the five folds.
Only the 100 strongest per area were scored, so the rest are untested.

**Pasting control (measured in this run):** C recognized 237 of 242 whales unpasted and 238 pasted on
Zenodo water, and called 15 of 745 non-whales whale unpasted against 19 pasted on Maxar water. E: 233
and 236; 10 and 10. Both are within the margins set in `docs/ROBUSTNESS_PROTOCOL.md`, so neither depends
on pasting marks by that test.

Limits: one lake image set, one seed, area labels by Claude, and mined spots assumed not to be whales.
A model that rejects unfamiliar water would also score low on lakes; the pasting control and the 98%
transplanted-whale rate make that less likely for C but do not rule it out.
