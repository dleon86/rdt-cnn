"""Generate portfolio figures from the saved v2 fold 1 checkpoint.

Outputs:
  - v2/results/rdtcnn_v2_fold1_predictions.png
  - Prints exact accuracy, within-1 accuracy, rank MAE to stdout

Usage (from project root):
    python -m v2.scripts.generate_portfolio_figure
"""

import os
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedKFold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from v2.data.datasets import RDTDataset
from v2.data.augmentation import get_val_transform
from v2.data.constants import CLASS_NAMES, NUM_DILUTION_CLASSES
from v2.models.backbones import get_backbone
from v2.models.heads import OrdinalHead
from v2.training.trainer import RDTModel
from v2.training.metrics import MetricTracker
from v2.utils.config import load_config

DEFAULT_CONFIG = "v2/configs/resnet18_ordinal.yaml"
DEFAULT_CHECKPOINT = "v2/results/resnet18_ordinal_fold1_best.pth"
DEFAULT_OUTPUT = "v2/results/rdtcnn_v2_fold1_predictions.png"


def get_fold1_val_indices(
    dataset_csv: str,
    seed: int = 42,
    test_split: float = 0.2,
    n_folds: int = 5,
) -> np.ndarray:
    """Reproduce the fold 1 validation split from training.
    Mirrors v2/scripts/train.py split logic exactly.
    """
    import pandas as pd
    df = pd.read_csv(dataset_csv)
    targets = df["dilution"].astype(int).values
    n_samples = len(targets)

    rng = np.random.RandomState(seed)
    shuffled = rng.permutation(n_samples)
    n_test = int(n_samples * test_split)
    trainval_indices = shuffled[n_test:]
    trainval_targets = targets[trainval_indices]

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold_splits = list(skf.split(trainval_indices, trainval_targets))
    _, fold_val_idx = fold_splits[0]
    return trainval_indices[fold_val_idx]


def build_model(config: dict, checkpoint_path: str, device: torch.device) -> RDTModel:
    """Build RDTModel and load weights from checkpoint."""
    model_cfg = config["model"]
    image_size = tuple(config["data"].get("image_size", [224, 896]))
    backbone = get_backbone(model_cfg["backbone"], image_size=image_size, pretrained=False)
    num_classes = model_cfg.get("num_classes", NUM_DILUTION_CLASSES)
    head = OrdinalHead(backbone.out_features, num_classes, dropout=0.0)
    model = RDTModel(backbone, head).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def run_inference(
    model: RDTModel,
    val_indices: np.ndarray,
    dataset_csv: str,
    config: dict,
    device: torch.device,
    batch_size: int = 32,
):
    """Run inference on val_indices. Returns (pred_classes, true_classes, metrics)."""
    label_mode = config["model"]["label_mode"]
    image_size = tuple(config["data"].get("image_size", [224, 896]))
    num_classes = config.get("model", {}).get("num_classes", NUM_DILUTION_CLASSES)

    dataset = RDTDataset(
        dataset_csv=dataset_csv,
        label_mode=label_mode,
        transform=get_val_transform(),
        image_size=image_size,
        num_classes=num_classes,
    )
    loader = DataLoader(
        Subset(dataset, val_indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    tracker = MetricTracker(label_mode)
    all_pred_classes, all_true_classes = [], []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            logits = model(images)
            pred_classes = (logits > 0).sum(dim=1).cpu().tolist()
            true_classes = labels.sum(dim=1).long().cpu().tolist()
            all_pred_classes.extend(pred_classes)
            all_true_classes.extend(true_classes)
            tracker.update(logits.cpu().tolist(), labels.cpu().tolist(), is_logits=True)

    return all_pred_classes, all_true_classes, tracker.compute()


def _display_pos(class_idx: int, num_classes: int) -> int:
    """Remap class index for display: neg stays at 0, concentrations reverse to low→high.

    Class 0 (neg) → display 0
    Class 1 (10 ng/mL, highest) → display num_classes-1 (rightmost)
    Class num_classes-1 (lowest, near LoD) → display 1 (adjacent to neg)

    This places the limit-of-detection region next to the negative cluster,
    which correctly conveys that low concentrations are hardest to distinguish.
    """
    if class_idx == 0:
        return 0
    return num_classes - class_idx


def plot_predictions(
    preds: list,
    targets: list,
    metrics: dict,
    output_path: str,
    num_classes: int = NUM_DILUTION_CLASSES,
) -> None:
    """Save scatter plot of predicted vs true concentration (low→high axis order)."""
    exact = metrics["exact_accuracy"]
    within1 = metrics["within_1_accuracy"]
    rank_mae = metrics["rank_mae"]

    # Remap class indices to display positions (neg=0, then low→high concentration)
    disp_preds = [_display_pos(p, num_classes) for p in preds]
    disp_targets = [_display_pos(t, num_classes) for t in targets]

    rng = np.random.RandomState(0)
    jitter = 0.18
    x = np.array(disp_targets, dtype=float) + rng.uniform(-jitter, jitter, len(disp_targets))
    y = np.array(disp_preds, dtype=float) + rng.uniform(-jitter, jitter, len(disp_preds))

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(x, y, alpha=0.4, s=15, color="#2563eb", edgecolors="none")

    lim = [-0.6, num_classes - 0.4]
    ax.plot(lim, lim, "k--", linewidth=1.0, alpha=0.5, label="Perfect prediction")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))

    # Tick labels: neg at 0, then concentrations in low→high order (class 11 → class 1)
    tick_labels = ["neg"] + [
        CLASS_NAMES[c].replace(" ng/mL", "")
        for c in range(num_classes - 1, 0, -1)
    ]
    ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(tick_labels, fontsize=8)

    ax.set_xlabel("True concentration (ng/mL)", fontsize=11)
    ax.set_ylabel("Predicted concentration (ng/mL)", fontsize=11)
    ax.set_title(
        f"ResNet-18 + CORAL Ordinal -- Fold 1\n"
        f"Exact: {exact:.1f}%  |  Within-1: {within1:.1f}%  |  Rank MAE: {rank_mae:.2f}",
        fontsize=11,
    )
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


def generate_figure(
    config_path: str = DEFAULT_CONFIG,
    checkpoint_path: str = DEFAULT_CHECKPOINT,
    output_path: str = DEFAULT_OUTPUT,
    device_str: str = None,
) -> dict:
    """Generate portfolio scatter figure. Returns metrics dict."""
    if device_str is None:
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)

    config = load_config(config_path)
    dataset_csv = config["data"]["dataset_csv"]
    seed = 42
    test_split = config["data"].get("test_split", 0.2)
    n_folds = config.get("training", {}).get("k_folds", 5)

    val_indices = get_fold1_val_indices(dataset_csv, seed, test_split, n_folds)
    model = build_model(config, checkpoint_path, device)
    preds, targets, metrics = run_inference(model, val_indices, dataset_csv, config, device)
    plot_predictions(preds, targets, metrics, output_path)
    return metrics


if __name__ == "__main__":
    metrics = generate_figure()
    print("\n=== Fold 1 Metrics -- fill these into rdtcnn.mdx ===")
    print(f"  Exact accuracy  : {metrics['exact_accuracy']:.1f}%")
    print(f"  Within-1 acc    : {metrics['within_1_accuracy']:.1f}%")
    print(f"  Rank MAE        : {metrics['rank_mae']:.3f}")
