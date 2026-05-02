# RDT CNN

ResNet-18 + CORAL ordinal regression predicting antigen concentrations from smartphone images of lateral flow assay strips. MS thesis rebuilt as a production-quality ML framework.

**Best result:** 59.3% ± 0.6% exact accuracy and 70.2% ± 1.1% within-1 accuracy (5-fold CV, held-out test set) on a 12-class ordinal problem — approximately 7× random chance.

---

## Dataset

~1,940 smartphone images of Quidel LFA strips at 12 known antigen concentrations (0–10 ng/mL, 2× serial dilution). Designed and collected at UW's Lutz Lab under a project for [Audere](https://www.auderenow.org/). Images captured at a fixed 10-minute read time using 3–5 different smartphone models with deliberately varied angle, direction, and lighting — to test whether a generic smartphone camera can serve as a diagnostic reader.

**The dataset is not in this repository.** Collected under agreement with Audere. Available to researchers upon request. See [`v1/data_schema.md`](v1/data_schema.md) for column documentation.

---

## Results

| Experiment | Architecture | Loss | Exact Accuracy | Within-1 Accuracy |
|---|---|---|---|---|
| v1 thesis | Custom CNet (unpretrained) | CrossEntropyLoss | 35.0% | N/A |
| v1 thesis | Custom CNet (unpretrained) | HuberLoss | 46.8% | ~65% |
| v2 rebuild | ResNet-18 (ImageNet) | CORAL ordinal | **59.3% ± 0.6%** | **70.2% ± 1.1%** |

*v2 exact accuracy is from the held-out test set. Within-1 measures predictions within one concentration level of ground truth (within a factor of 2 in a 2x serial dilution).*

![v2 predictions](v2/figures/rdtcnn-v2-predictions.png)

---

## Repository structure

```
rdt-cnn/
├── v1/                  # Original thesis code (AlexNet-based, 2022)
│   └── data_schema.md   # Dataset column documentation
├── v2/                  # Rebuilt framework (ResNet-18 + CORAL, 2026)
│   ├── configs/         # YAML experiment configs with base inheritance
│   ├── data/            # RDTDataset, constants, augmentation
│   ├── figures/         # Selected result figures
│   ├── models/          # Backbone and head modules
│   ├── scripts/         # train.py, prepare_dataset.py, generate_portfolio_figure.py
│   ├── tests/           # 49 unit tests
│   └── training/        # Trainer, losses, metrics
├── docs/                # Design docs and implementation plans
└── DanielLeon_RDTCNN_ResearchPoster.pdf
```

## v2 quickstart

**Prerequisites:** Python 3.8, PyTorch >= 1.12, CUDA optional.

```bash
pip install torch torchvision scikit-learn pandas pillow matplotlib wandb pyyaml python-dotenv
```

**Prepare dataset** (requires data directory):

```bash
python -m v2.scripts.prepare_dataset
```

**Train all folds:**

```bash
python -m v2.scripts.train --config v2/configs/resnet18_ordinal.yaml
```

**Resume training from a specific fold:**

```bash
python -m v2.scripts.train --config v2/configs/resnet18_ordinal.yaml --start-fold 3
```

**Generate portfolio figure from saved checkpoint:**

```bash
python -m v2.scripts.generate_portfolio_figure
```

**Run tests:**

```bash
python -m pytest v2/tests/ -v
```

---

## Research poster

[DanielLeon_RDTCNN_ResearchPoster.pdf](DanielLeon_RDTCNN_ResearchPoster.pdf)

---

## Contact

Daniel Leon — [dannylleon@gmail.com](mailto:dannylleon@gmail.com) · [GitHub](https://github.com/dleon86)
