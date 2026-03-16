# Phase 2: Access Bio Cross-Dataset Generalization — Design

**Goal:** Evaluate how well a Quidel-trained ordinal regression model generalizes to Access Bio LFA strip images (different manufacturer, cartridge-housed strips with shadow artifacts), and improve generalization through fine-tuning and combined training.

**Architecture:** Reuse the existing v2 backbone+head framework (ResNet-18 + CORAL ordinal). Generalize the data pipeline to support multiple datasets. Run a systematic 7-experiment matrix that tells a domain adaptation story.

**Portfolio narrative:** "How well does an LFA model generalize across test kit manufacturers?"

---

## Dataset Comparison

| Property | Quidel | Access Bio |
|---|---|---|
| Strip format | Bare strips | Cartridge-housed (shadow artifacts) |
| Dilution levels | 0-10 (11 classes) | 0-5 (6 classes) |
| Usable images | ~1,940 | ~1,660 (after control_line filter) |
| Concentration range | 0 – 10 ng/mL | 0 – 0.625 ng/mL |
| Sub-projects | 1 (`uw-quidel-covid-2021`) | 2 (`uw-access-bio`, `uw-access-bio-2`) |

**Key constraint:** For cross-dataset comparison, Quidel must be restricted to dilutions 0-5 to match Access Bio's label space. This gives 6 ordinal classes (5 binary thresholds).

---

## Data Pipeline

- Generalize `preprocess_all.py` to accept `project_id` and output directory as parameters
- Combine both `uw-access-bio` and `uw-access-bio-2` into one preprocessed directory
- Generalize `prepare_dataset.py` to produce Access Bio aligned CSV
- **Preprocessing validation:** Test on ~5 images first, visually inspect, fix crop issues before full batch
- Success criteria: <5% error rate, visual spot-check of ~20 random outputs

---

## Experiment Matrix

| # | Experiment | Question | Train | Test | Classes |
|---|---|---|---|---|---|
| 1 | Quidel-6 baseline | How does ordinal do on 6-class Quidel? | Quidel (dil 0-5) | Quidel (dil 0-5) | 6 |
| 2 | Access Bio baseline | How does ordinal perform on Access Bio alone? | Access Bio | Access Bio | 6 |
| 3 | Zero-shot transfer | Does a Quidel model work on Access Bio? | Quidel (dil 0-5) | Access Bio | 6 |
| 4 | Zero-shot reverse | Does an Access Bio model work on Quidel? | Access Bio | Quidel (dil 0-5) | 6 |
| 5 | Fine-tune | How much does fine-tuning help? | Quidel→Access Bio | Access Bio | 6 |
| 6 | Combined | Does pooling all data help? | Both | Both (held out) | 6 |
| 7 | Combined→fine-tune | Does dataset-specific fine-tuning help? | Combined→Access Bio | Access Bio | 6 |

All experiments use ResNet-18 + CORAL ordinal. 1-fold quick runs first, then select best for 5-fold.

---

## Implementation Changes

1. **Generalize preprocessing** — Parameterize `preprocess_all.py` and `prepare_dataset.py`
2. **6-class constants** — `NUM_CLASSES_6 = 6`, filtered concentration map, 5 ordinal thresholds
3. **Cross-dataset evaluation script** — `v2/scripts/evaluate.py`: load checkpoint, evaluate on different dataset
4. **Fine-tuning support** — `model.checkpoint` config key to load pretrained weights before training
5. **Combined dataset** — Support list of CSVs in `data.dataset_csv` or concatenation utility
6. **New YAML configs** — One per experiment (7 configs extending `base.yaml`)

**Unchanged:** Backbones, heads, losses, metrics, augmentation, W&B logging.
