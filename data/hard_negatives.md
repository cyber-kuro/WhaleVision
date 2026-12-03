# Hard Negative Dataset

## Source and License

- Source: Maxar Open Data
- Catalog: https://maxar-opendata.s3.amazonaws.com/events/catalog.json
- License: CC-BY-NC-4.0
- Events: Maui Wildfires, Tonga Volcano, Japan Earthquake

## Dataset Summary

| Category | Count |
|---|---:|
| Boat | 21 |
| Whitecap | 12 |
| Calm water | 20 |
| Total | 53 |

- Source image tiles: 5
- Distinct acquisitions: 3
- Patch size: 128 x 128 pixels
- Format: RGB PNG, uint8
- Cropped at native source resolution without resizing.
- All samples represent non-whale class (0).

## Selection Method

Satellite imagery was inspected visually using Google Colab.
Boats, breaking waves, sea foam, and background ocean water
were selected as negative training examples.

Patches containing obvious land, clouds, missing pixels,
or ambiguous objects were avoided during selection.

Original image URLs and zero-based top-left pixel coordinates
are recorded in hard_negatives.csv.

## Challenges and Limitations

- Some acquisitions contained grayscale imagery.
- Several acquisitions covered inland areas.
- Clouds and missing-data regions limited usable imagery.
- Some calm-water samples contain surface ripples.
- Whale absence was assessed visually, not independently verified.

## Validation

- Total patches: 53
- Unique filenames: 53
- Validation errors: 0
- Duplicate filenames: 0

All patches passed dimension, format, and RGB checks.

## Storage and Integration

PNG patches are stored in Google Drive under:
WhaleVision/hard_negatives/

Only dataset metadata and documentation are committed to Git.
Training and evaluation splits should be assigned by acquisition
to reduce data leakage.
