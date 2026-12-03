# Their Detector + Our Filter on Full Maxar Scenes

Written 2026-11-28 **before** running. No training. Uses the five saved version C models from
Experiment 3 (seed 42), with their saved thresholds.

**Question:** of the spots flagged by the original "Where are the Whales" detector on real open-water
scenes, what share does our ResNet-18 filter remove?

## Detector
The authors' own code, `generate-interesting-points` from
[microsoft/whales](https://github.com/microsoft/whales) at commit `10a6d5c` (MIT license), unchanged:
`--method rolling_window --rolling_window_size 51 --area_threshold 1.5 --auto_difference_threshold`.
This is the paper's rolling window (k = 51) and minimum spot area (1.5 m²); the cutoff is the tool's
built-in automatic setting, the 99.95th percentile of each window’s deviations (the paper used 99.99th
or 99.9th per scene). Maximum spot area is the tool default, 5 × 1.5 m². On a GPU, `--gpu 0` is also passed, because the tool fails without a GPU index (`cuda:None`); it only selects the device.

## Scenes
`data/processed/ms_windows_clean.csv`: 28 windows of 4096 × 4096 px (about 1.2 × 1.2 km at 0.3 m) from
15 Maxar Open Data image sets, chosen by an automatic open-water filter and then checked by eye (10 of 38
windows with land, cloud or unclear features were removed before any detection was run). Sites: Hurricane
Ian (5), Cyclone Chido (7), Cyclone Emnati (8), Vanuatu (2), Great Slave Lake (3), Okanagan Lake (3).
These events were never used for training. Lakes contain no whales; ocean windows are assumed not to.

## Measures
For each window: spots flagged by their detector, and spots each model keeps as whale (64 px crop at
the spot, same preprocessing as training). Reported per site and pooled: the share **removed**
(1 − kept / flagged), per model and over all five models.

There is no pass mark. All windows and models are reported; nothing is tuned or rerun after seeing
results.

## Limits
No labeled whales in these scenes, so whale recall cannot be measured here (see the Zenodo results and
the pasted-whale tests). Ocean windows may contain an unlabeled whale; Chido and Emnati may overlap whale
season. Windows, not full scenes, set the automatic cutoff, so spot counts depend on window size. One
seed. Open-water windows avoid coastlines, where many detector false alarms occur.

## Results (2026-11-28, Colab T4, version C, seed 42)
| Site | Windows | Spots flagged by their detector | Kept by our models (each of 5) | Removed |
| --- | ---: | ---: | --- | ---: |
| Cyclone Chido | 7 | 238 | 0, 0, 0, 0, 0 | 100% |
| Hurricane Ian | 5 | 57 | 0, 0, 0, 0, 0 | 100% |
| Vanuatu | 2 | 0 | – | – |
| Cyclone Emnati | 8 | 0 | – | – |
| Great Slave Lake | 3 | 0 | – | – |
| Okanagan Lake | 3 | 2 | 0, 0, 0, 0, 0 | 100% |
| **All** | **28** | **297** | **0, 0, 0, 0, 0** | **100%** |

Per window, flagged spots ranged from 0 (16 of 28 windows) to 115 (Chido win_05).

**Reading:** every one of the 297 spots the original detector flagged was rejected by all five models.
Their detector, with its automatic cutoff and maximum spot area, flagged far fewer spots than our
reproduction did on similar water (for example 0 in the three Great Slave windows). This run has no
whales in it, so it cannot show that the pipeline would still keep a whale; that needs whales placed
into these windows and passed through their detector and our models.
