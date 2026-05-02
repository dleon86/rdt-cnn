# v1 Dataset Schema

The dataset is not in this repository. It was collected under agreement with
Audere (the project partner) using Quidel LFA strips, and is available to
researchers upon request.

## aligned_dataset.csv

Generated at runtime by `v2/scripts/prepare_dataset.py`. Columns:

| Column | Type | Description |
|---|---|---|
| `processed_path` | string | Path to the preprocessed (cropped, normalized) strip image |
| `dilution` | int | Dilution class index (0–11; see mapping below) |
| `concentration_ngml` | float | Antigen concentration in ng/mL |
| `log2_concentration` | float | log₂(concentration + 0.001) — regression target |

## Dilution class mapping

Full mapping defined in `v2/data/constants.py` (`CONCENTRATION_MAP`, `CLASS_NAMES`).

| Class | Concentration | Label |
|---|---|---|
| 0 | 0.000 ng/mL | negative (blank control) |
| 1 | 10.000 ng/mL | 10.00 ng/mL |
| 2 | 5.000 ng/mL | 5.00 ng/mL |
| 3 | 2.500 ng/mL | 2.50 ng/mL |
| 4 | 1.250 ng/mL | 1.25 ng/mL |
| 5 | 0.625 ng/mL | 0.625 ng/mL |
| 6 | 0.3125 ng/mL | 0.3125 ng/mL |
| 7 | 0.156 ng/mL | 0.1563 ng/mL |
| 8 | 0.078 ng/mL | 0.0781 ng/mL |
| 9 | 0.0195 ng/mL | 0.0195 ng/mL |
| 10 | 0.00977 ng/mL | 0.009765625 ng/mL |
| 11 | next 2x dilution | highest dilution level |

Class 12 (`invalid`) exists in `CLASS_NAMES` but is excluded from training.

## Raw label CSVs (not in repo)

`dfq_labels.csv`, `dfq_samp_labels.csv`, `dfq_labels_regression.csv`,
`dfq_samp_labels_regression.csv` — original Quidel label files containing
concentration metadata without images. Available upon request under the same
licensing terms as the image data.
