# Experiment 3: Boats and Sea Surface as Extra Non-Whales

Written 2026-11-25 **before** training any model on these patches. Experiments 1 and 2, the
diagnosis and the stress test had been seen. The new patches had been viewed.

**Question:** Does training on boats and rough water from other scenes stop the classifier from
calling them whales, without losing whales?

## New data (`data/processed/extra_negatives/manifest.csv`)
| Category | Source | Label made by |
| --- | --- | --- |
| boat | xView images inside ShipRSImageNet V1.1 (WorldView-3, 0.3 m); 16 from Maxar Open Data | dataset authors; the 16 by Claude, by eye |
| sea: unidentified bright spots | Maxar Open Data bright spots from a generic detector | Claude, by eye |
| plain water | Maxar Open Data windows without bright spots | automatic |

All are 128x128 at about 0.3 m. Land and unclear patches were removed by eye. The sea patches are mostly tiny specks: in the test set, 204 of 212 center spots are at most 12 px
long and only about 21 patches have 8 or more spots. They are too small to name by eye and must
**not** be reported as whitecaps. "Not a whale" is an assumption, because whales are rare in any scene.
**No person has
checked the Maxar labels, and "not a whale" is unverified.** Sugam's 53 patches are added to
training only, because they were already scored.

Splits: by event for Maxar (train: Melissa, Los Angeles, Tonga, Fiona; val: Kalmaegi; test: Ian,
Chido, Emnati, Vanuatu) and by blocks of scene number for xView. No acquisition or scene crosses
splits. xView does not give acquisition IDs, so blocks may share an acquisition.

## The shortcut risk and its check
All real whales come from Zenodo and most new negatives from Maxar or xView, so a model could
learn "looks like Maxar = not whale". **Transplanted whales** test this: a whale's pixels minus
its water color are added to plain Maxar water with a soft elliptical mask. Train whales go on
train water, validation whales on validation water, test whales on test water. These are
composites, not real images, and are easier or harder than real ones in unknown ways.

## Arms (pretrained ResNet-18, arm 1 settings, seed 42, 5 folds)
- **A:** Experiment 2 training data.
- **B:** A + boats, sea, plain water.
- **C:** B + transplanted train whales.

- **D:** C + the 104 train boats and 150 train sea objects pasted onto Zenodo background water. Pixels that do
  not stand out from the object's own water are faded out first, so its texture is not copied (added later the same day; see Run
  notes).

Threshold: the same 0.90 recall rule, on validation candidates (A), plus validation extras (B),
plus transplanted validation whales (C), plus pasted validation non-whales (D).

## Measured on held-out data, every fold
1. Zenodo: whales found of 242 and detector false alarms.
2. Held-out boats, sea and plain water called whale (64 px center crop).
3. Held-out transplanted whales called whale.
4. Held-out boats (all 49) and 100 held-out sea patches, pasted on the test fold's Zenodo water,
   called whale. Lower is better. Reported for every arm; not part of the "helps" rule.

## Decided in advance
Compared with A, an arm **helps** if all hold:
- boats and sea called whale are each lower, pooled over the five models;
- boats are lower or equal in at least 4 of 5 folds;
- at least 224 Zenodo whales found, pooled;
- transplanted-whale recall is no more than 5 points below A's.

All arms and folds are reported. Nothing is tuned or rerun after seeing results.

## Shortcut check, measured before any result
Using only the texture of the 64 px crop's border, a simple classifier separates Zenodo whale
crops from Maxar sea patches with AUC 0.99, from plain Maxar water with 0.99, and from xView boats
with 0.85 (grouped 5-fold). Median border variation is 2.9 (Zenodo), 8.2 (Maxar sea) and 4.8 (xView)
in 0-255 units. **The label is almost readable from the imagery source**, so a good score on
Maxar or xView non-whales in arm B alone would not show that the model recognizes boats or foam.

## Limits
- **Removed patches.** 61 of 816 reviewed Maxar spots were removed: 26 land, 24 noise, cloud or
  other, and 11 unclear objects (7 train, 4 val, 0 test). Reasons were assigned from the review
  list afterward. Unclear objects are the most whale-like non-whales, so false alarms in real
  use could be higher than measured. All 61 are kept in `extra_negatives_removed/`.
- **Different sources.** Boats come from xView (WorldView-3), whales from Zenodo (several
  sensors), sea from Maxar Open Data. Arms C and D and the pasted tests reduce the shortcut but do
  not remove it; pasted objects also bring their own texture.

One seed. Boats are few and from 19 test groups. AI-made, unchecked labels. Composite whales.
No real whales outside Zenodo, so recall in new scenes is still unknown.

## Run notes
- A run was started on a Mac and stopped by choice, to train on Colab like Experiment 2. No model
  score from it was read. Its partial output is kept but unused. Only file locations changed
  in the script afterward, until arm D.
- **Arm D and measure 4** were added on 2026-11-25 after the texture check above and before
  Claude had been shown any result of this experiment. Arms A to C are unchanged; if they had
  already been trained, their saved models are only scored on the new measure.

## Results (2026-11-25, Colab T4, seed 42, 5 folds, pooled)
The run started with 0 of 20 models finished and arm D already included, so arm D was defined before
any Experiment 3 model was trained on Colab.

| Measure | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Zenodo whales found, of 242 | 231 | 228 | 230 | 221 |
| Zenodo false alarms, of 53 from the detector | 15 | 11 | 12 | 11 |
| Boats called whale, of 245 (49 boats x 5 models) | 161 | 6 | 14 | 0 |
| Boats called whale, per fold | 36, 33, 28, 33, 31 | 1, 2, 0, 1, 2 | 0, 3, 1, 4, 6 | 0, 0, 0, 0, 0 |
| Sea spots called whale, of 1060 (212 x 5) | 193 | 0 | 1 | 0 |
| Plain water called whale, of 560 (112 x 5) | 0 | 0 | 0 | 0 |
| Pasted boats and sea objects called whale, of 745 (149 x 5) | 642 | 406 | 165 | 5 |
| Transplanted whales recognized, of 242 | 41 | 10 | 238 | 234 |
| **Helps (preset rule)** | - | no | **yes** | no |

- **B** failed on transplanted whales (4% against 17% for A): the extra non-whales alone taught the
  model to reject imagery that does not look like Zenodo.
- **C** met every part of the rule. It still called 22% of pasted boats and sea objects whales.
- **D** failed because it found 221 whales; 224 were required.

Reading limits: arm C trained on the same kind of pasting that the transplanted test uses, so its 98%
may partly reflect pasting marks. Arm D may have learned them too. Pasting differs between whales
(soft ellipse) and non-whales (cleaned objects). Sea spots are mostly unidentified specks. One seed.
A control for pasting and a test on lake whitecaps are planned; neither had been run when these
results were written.

## Replication with other seeds (added 2026-11-25, after the seed 42 results)
The same experiment is repeated with training seeds 0 and 1 (`--seed`). Only training randomness
changes; folds, data, pasted images and test sets stay the same. Planned after seeing seed 42, so it
checks stability and is not an independent test. Each seed uses the same preset rule, and all seeds
are reported. "C is stable" means it passes for all three seeds.

Update, same day, before any replication result: Sugam could not run it, so only **arm C** (the arm that
passed) is repeated, with `--arms C`, for seed 0 on Colab (CUDA) and seed 1 on a Mac (Apple MPS). Arms
A, B and D are not repeated, so "helps" (which compares with A) is not computed; each seed reports
C's measures. C is called **stable** if every seed finds at least 224 whales, calls at most 5% of boats
whales (12 of 245) and recognizes at least 90% of transplanted whales (218 of 242). The device differs
between seeds.

### Replication results
| Seed | Device | Whales found, of 242 | False alarms | Boats called whale, of 245 | Transplanted whales, of 242 |
| --- | --- | ---: | ---: | ---: | ---: |
| 42 | Colab T4 | 230 | 12 | 14 | 238 |
| 0 | Colab T4 | **223** | 8 | 9 | 233 |
| 1 | Mac MPS | 224 | 7 | 6 | 228 |
| 42 (rerun, 2026-11-28) | Colab T4 | 229 | 12 | 7 | 236 |

Seed 0 per fold: whales 46, 43, 48, 44, 42; boats 2, 1, 1, 1, 4.
Seed 1 per fold: whales 44, 44, 48, 45, 43; boats 0, 1, 1, 0, 4.
The seed 42 models were lost from Drive and retrained on 2026-11-28 with the same settings; GPU randomness gave slightly different totals. These retrained models are the ones used in `docs/MS_DETECTOR_TEST_PROTOCOL.md`.

Seed 0 missed the 224-whale line by one, so **C is not stable** by the definition above. The boat line
of 12 was set without checking seed 42, which itself called 14 boats whale; a looser line of 20 was
proposed before any replication result but was never confirmed, so both are reported: seed 42 fails
12 and passes 20; seed 0 passes both.

