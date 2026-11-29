# Robustness Test: Lake Whitecaps and Pasting Control

Written 2026-11-25 **after** the Experiment 3 results and **before** any model scored these images.
Claude and the user had viewed the water areas. No training; the 20 saved Experiment 3 models are used
with their saved thresholds and detector settings.

## Test 1: water areas (`data/processed/robustness/areas.csv`)
1024x1024 px areas (about 310 m) from Maxar Open Data:
- **Great Slave Lake** (one image set, 16 areas) and **Okanagan Lake** (12 areas): inland lakes, so
  every detection is **certainly not a whale**.
- **Hurricane Ian, Florida** (23 areas): not a whale is assumed.

Each model's detector runs on every area. Up to 100 candidates per area are scored, those with the
highest anomaly score; the full number flagged is also reported. **Primary measure:** the share of
scored candidates kept as whale, on the Great Slave areas labeled whitecaps. Also reported: every
site and label. Area labels are Claude's, by eye, and no person has checked them.

**C reduces whitecap false alarms** if its kept share is below A's in at least 4 of 5 folds.

## Test 2: pasting control
Experiment 3 only pasted whales on Maxar water and non-whales on Zenodo water. The two missing
combinations, on held-out data:
- test-fold whales pasted on that fold's own Zenodo water, beside the same whales **not** pasted
  (64 px crop at the box center);
- held-out boats and 100 held-out sea objects pasted on Maxar test water, beside the same patches
  **not** pasted.

A model **does not depend on pasting marks** here if, pooled over folds, pasted whales are recognized
within 10 points of unpasted whales, **and** pasted non-whales are called whale within 5 points of
unpasted ones.

All arms and folds are reported. Nothing is tuned or rerun after seeing results.

## Limits
One clear whitecap image set and one lake day. No whales on lakes, so a low kept share may only mean a
model rejects unfamiliar imagery; read it with Test 2 and the Zenodo recall. Pasted images are not
real. One seed.

## Results
Not run as a separate job. For arm C, both tests were measured in Experiment 4's run; see
`docs/WHITECAP_PROTOCOL.md`. Arms A, B and D were not tested on lakes or with the pasting control.
