# Whales in the Maxar Windows: Paper Detector vs WhaleVision Detector

Written 2026-11-29 **before** running. No training. It uses the same five version C models (seed 42),
model thresholds, windows, and paper-detector settings as `docs/MS_DETECTOR_TEST_PROTOCOL.md`. The
WhaleVision detector uses the settings saved with those models.

**Why:** that test found that our models rejected all 297 spots the original detector flagged. But it
had no whales in it, so a model that rejects everything would score the same. This test puts real
whales into the same windows.

**Question:** on identical pasted whales and scenes, how do the paper detector and WhaleVision's
detector compare in whale recovery, false alarms, and results after the same classifier filter?

## Method
1. All 242 labeled whales from the Zenodo dataset are shuffled (seed 42) and dealt round-robin over
   the 28 windows (8 or 9 per window).
2. In each window, positions are drawn at random (seeded by window): at least 128 px from the edge,
   at least 256 px apart, and at least 128 px from any spot the detector flagged in the original
   window.
3. Each whale is pasted at its position with the same pasting as Experiment 3 (the whale's difference
   from its own water, added to the Maxar water, faded at the edges). Whales keep their pixel size.
4. The authors' detector runs on the pasted window, unchanged, with the same arguments as before.
   Its automatic cutoff is recomputed for each pasted window. WhaleVision's detector runs five times
   on the exact same pasted pixels, once with each fold model's saved configuration. Each whale is
   evaluated using the detector settings and model from its held-out fold. Rolling standardization
   uses overlapping tiles with a 25 px halo to bound memory; thresholding and connected-component
   extraction cover the full window.
5. **Matching:** a flagged point belongs to a whale if it lies within half the whale's longer side
   plus 8 px of the whale's centre. Other points within 64 px of a whale are ignored. All remaining
   points are false alarms.
6. **Scoring:** each detector's candidates go through the same classifier filter. Each whale is
   scored only by the model of the fold where it was a test whale, so no model sees a whale it trained
   on. A whale is **kept** if that model keeps at least one of its matching points (64 px crop at the
   point, as in the real pipeline). Every false alarm is scored by all five models.

## Measures
Per site and pooled:
- whales flagged by their detector (detector recall);
- whales kept after detector and filter (end-to-end recall), and as a share of flagged whales;
- whales recognized when cropped at their true centre (the model alone, no detector);
- false alarms, and how many each model keeps.

All windows and models are reported. Nothing is tuned or rerun after seeing results.

## Limits
Pasted whales are not real whales in these scenes. Zenodo whales are synthetic and may not match the
Maxar pixel size. The paper tool's default maximum spot area (5 × 1.5 m²) may be smaller than a whale,
so it may miss whales for that reason alone. The WhaleVision detector uses the saved model config, not
the paper tool's spot-area rule. One seed.

The comparison run writes to `data/processed/ms_whale_detector_comparison/summary.json` and keeps
per-window JSON results separately from the earlier paper-only run. WhaleVision false-alarm totals
are averaged over the five fold-specific detector configurations; the five raw counts are also
reported by fold. Its false alarms are scored by their matching fold model.

## Results
### Earlier run: paper detector only (2026-11-29, Colab T4, version C, seed 42)
Run with the first version of this test, before the WhaleVision detector was added. That version
ran only the paper detector and wrote to `ms_whale_check/`; the committed script is the later
comparison version, whose paper-detector steps are the same.

| Site | Whales pasted | Flagged by paper detector | Kept after detector + filter | Recognized directly (no detector) | False alarms | False alarms kept (each of 5 models) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Cyclone Chido | 63 | 2 | 2 | 61 | 236 | 0, 0, 0, 0, 0 |
| Hurricane Ian | 45 | 5 | 5 | 43 | 57 | 0, 0, 0, 0, 0 |
| Vanuatu | 18 | 0 | 0 | 17 | 0 | 0, 0, 0, 0, 0 |
| Cyclone Emnati | 68 | 7 | 6 | 65 | 0 | 0, 0, 0, 0, 0 |
| Great Slave Lake | 24 | 0 | 0 | 24 | 0 | 0, 0, 0, 0, 0 |
| Okanagan Lake | 24 | 6 | 6 | 24 | 2 | 0, 0, 0, 0, 0 |
| **All** | **242** | **20 (8.3%)** | **19 (7.9%)** | **234 (96.7%)** | **295** | **0, 0, 0, 0, 0** |

Per fold, kept / flagged / pasted: 2/2/49, 5/5/49, 6/7/48, 2/2/48, 4/4/48.

**Reading:** the filter kept 19 of the 20 whales the paper detector flagged, recognized 234 of 242
whales when cropped at their centre, and kept none of the 295 false alarms. The paper detector, at
the tool's default settings used here, flagged only 20 of the 242 pasted whales. The tool computes
spot area in map units and drops any spot larger than its maximum (default 5 × the minimum, here
7.5 m²; `--max_area_threshold`), which is likely smaller than most whale spots; this was not tested
separately.

### Comparison run: paper detector vs WhaleVision detector (2026-12-03, Colab T4, version C, seed 42)
Same 242 whales, same positions, same 28 windows. Paper-detector numbers match the earlier run exactly.
For WhaleVision, false alarms are the mean over the five fold configurations; "false alarms kept"
gives, for each fold, how many of that fold configuration's false alarms its own fold model kept.

| Site | Whales pasted | Flagged: paper / ours | Kept after filter: paper / ours | Recognized directly | False alarms: paper / ours (mean) | False alarms kept: paper / ours (folds 0–4) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Cyclone Chido | 63 | 2 / 48 | 2 / 47 | 61 | 236 / 12,858 | 0 / 0, 58, 11, 4, 28 |
| Hurricane Ian | 45 | 5 / 33 | 5 / 33 | 43 | 57 / 19,835 | 0 / 0, 13, 0, 11, 5 |
| Vanuatu | 18 | 0 / 15 | 0 / 12 | 17 | 0 / 17,685 | 0 / 0, 0, 0, 2, 0 |
| Cyclone Emnati | 68 | 7 / 65 | 6 / 62 | 65 | 0 / 36,426 | 0 / 0, 0, 0, 0, 1 |
| Great Slave Lake | 24 | 0 / 21 | 0 / 21 | 24 | 0 / 18,746 | 0 / 1, 30, 36, 12, 263 |
| Okanagan Lake | 24 | 6 / 20 | 6 / 20 | 24 | 2 / 202 | 0 / 0, 0, 0, 0, 0 |
| **All** | **242** | **20 (8.3%) / 202 (83.5%)** | **19 (7.9%) / 195 (80.6%)** | **234 (96.7%)** | **295 / 105,752** | **0 / 1, 101, 47, 29, 297** |

WhaleVision false alarms by fold configuration (all windows): 111,036; 108,530; 102,817; 98,771;
107,607. Across the five folds, 475 of 528,761 were kept (0.09%), a mean of 95 per configuration,
or about 3.4 per window.

Per fold, kept / flagged / pasted:

| Fold | Paper | Ours |
| --- | --- | --- |
| 0 | 2 / 2 / 49 | 33 / 36 / 49 |
| 1 | 5 / 5 / 49 | 45 / 45 / 49 |
| 2 | 6 / 7 / 48 | 40 / 44 / 48 |
| 3 | 2 / 2 / 48 | 43 / 43 / 48 |
| 4 | 4 / 4 / 48 | 34 / 34 / 48 |

**Reading:** the WhaleVision detector flagged 202 of 242 pasted whales (83.5%), against 20 (8.3%) for
the paper tool at its default settings. It also flagged far more other spots: about 105,752 per
configuration over the 28 windows (about 3,800 per window), against 295. The filter kept 195 of the
202 flagged whales and 475 of 528,761 false alarms over the five folds (0.09%). End to end, that is
195 whales (80.6%) with about 95 false alarms per configuration, against 19 whales (7.9%) with none
for the paper tool. Most kept false alarms came from Great Slave Lake (342 of 475, 263 of them from
fold 4) and Cyclone Chido (101). Okanagan Lake had no kept false alarms under either detector.
