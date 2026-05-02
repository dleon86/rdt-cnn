"""Main training entry point with k-fold cross-validation.

Usage:
    python -m v2.scripts.train --config v2/configs/resnet18_ordinal.yaml
    python -m v2.scripts.train --config v2/configs/resnet18_ordinal.yaml --device cpu --no-wandb
"""

import argparse
import os
import platform
import sys

# Load .env if python-dotenv is available
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, SubsetRandomSampler, WeightedRandomSampler

from v2.data.augmentation import get_train_transform, get_val_transform
from v2.data.datasets import RDTDataset
from v2.training.trainer import Trainer
from v2.utils.config import load_config


def parse_args():
    parser = argparse.ArgumentParser(description="Train RDT CNN with k-fold CV")
    parser.add_argument("--config", type=str, required=True,
                        help="Path to YAML config file")
    parser.add_argument("--device", type=str, default=None,
                        help="Device to train on (default: auto-detect)")
    parser.add_argument("--no-wandb", action="store_true",
                        help="Disable Weights & Biases logging")
    parser.add_argument("--start-fold", type=int, default=1,
                        help="1-indexed fold to start from (skip earlier folds)")
    return parser.parse_args()


def set_seeds(seed):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    args = parse_args()

    # ---- Load config ----
    config = load_config(args.config)

    if args.no_wandb:
        config.setdefault('wandb', {})['enabled'] = False

    # ---- Device ----
    if args.device is not None:
        device = args.device
    else:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # ---- Seeds ----
    seed = config.get('experiment', {}).get('seed', 42)
    set_seeds(seed)

    # ---- Data config ----
    data_cfg = config['data']
    dataset_csv = data_cfg['dataset_csv']
    label_mode = config.get('model', {}).get('label_mode', 'classification')
    num_classes = config.get('model', {}).get('num_classes', 12)
    image_size = tuple(data_cfg.get('image_size', [224, 896]))
    test_split = data_cfg.get('test_split', 0.15)
    n_folds = config.get('training', {}).get('k_folds', config.get('training', {}).get('n_folds', 5))
    batch_size = config.get('training', {}).get('batch_size', 16)

    # num_workers: use config value, but default to 0 on Windows
    default_workers = 0 if platform.system() == 'Windows' else 4
    num_workers = config.get('training', {}).get('num_workers', default_workers)

    # ---- Build transforms ----
    train_transform = get_train_transform(config)
    val_transform = get_val_transform()

    # ---- Create datasets ----
    # Two dataset instances: one with augmentation (for train), one without (for val/test)
    train_dataset = RDTDataset(
        dataset_csv=dataset_csv,
        label_mode=label_mode,
        transform=train_transform,
        image_size=image_size,
        num_classes=num_classes,
    )
    val_dataset = RDTDataset(
        dataset_csv=dataset_csv,
        label_mode=label_mode,
        transform=val_transform,
        image_size=image_size,
        num_classes=num_classes,
    )

    n_samples = len(train_dataset)
    all_targets = np.array(train_dataset.targets)
    all_indices = np.arange(n_samples)

    # ---- Hold out test set ----
    rng = np.random.RandomState(seed)
    shuffled = rng.permutation(n_samples)
    n_test = int(n_samples * test_split)
    test_indices = shuffled[:n_test]
    trainval_indices = shuffled[n_test:]

    print(f"Total samples: {n_samples}")
    print(f"Test set: {len(test_indices)} samples ({test_split:.0%})")
    print(f"Train+Val pool: {len(trainval_indices)} samples")

    # ---- Test loader (uses non-augmented dataset) ----
    test_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        sampler=SubsetRandomSampler(test_indices),
        num_workers=num_workers,
    )

    # ---- K-fold CV on trainval pool ----
    trainval_targets = all_targets[trainval_indices]

    fold_results = []
    base_experiment_name = config.get('experiment', {}).get('name', 'experiment')

    if n_folds <= 1:
        # Simple 80/20 train/val split (no cross-validation)
        n_folds = 1
        val_size = int(0.2 * len(trainval_indices))
        fold_splits = [(np.arange(val_size, len(trainval_indices)), np.arange(val_size))]
    else:
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        fold_splits = list(skf.split(trainval_indices, trainval_targets))

    start_fold = args.start_fold - 1  # convert to 0-indexed
    for fold_idx, (fold_train_idx, fold_val_idx) in enumerate(fold_splits):
        if fold_idx < start_fold:
            print(f"Skipping fold {fold_idx + 1} (--start-fold={args.start_fold})")
            continue
        print(f"\n{'='*60}")
        print(f"Fold {fold_idx + 1}/{n_folds}")
        print(f"{'='*60}")

        # Map fold indices back to dataset indices
        fold_train_indices = trainval_indices[fold_train_idx]
        fold_val_indices = trainval_indices[fold_val_idx]

        print(f"  Train: {len(fold_train_indices)} samples, Val: {len(fold_val_indices)} samples")

        # ---- Weighted sampler for training ----
        # Get per-sample weights from the dataset, then select only fold train samples
        all_sample_weights = train_dataset.get_sample_weights()
        fold_train_weights = all_sample_weights[fold_train_indices]
        train_sampler = WeightedRandomSampler(
            weights=fold_train_weights,
            num_samples=len(fold_train_indices),
            replacement=True,
        )

        # ---- DataLoaders ----
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=train_sampler,
            num_workers=num_workers,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            sampler=SubsetRandomSampler(fold_val_indices),
            num_workers=num_workers,
        )

        # ---- Update experiment name for this fold ----
        config['experiment'] = config.get('experiment', {})
        config['experiment']['name'] = f"{base_experiment_name}_fold{fold_idx + 1}"

        # ---- Create trainer and run ----
        trainer = Trainer(config, device=device)
        history = trainer.train(train_loader, val_loader)

        # ---- Evaluate on test set ----
        test_loss, test_metrics = trainer._validate(test_loader)
        test_accuracy = test_metrics.get('exact_accuracy', 0.0)

        print(f"\nFold {fold_idx + 1} Test Results:")
        print(f"  Test Loss: {test_loss:.4f}")
        for k, v in test_metrics.items():
            print(f"  {k}: {v:.4f}")

        fold_results.append({
            'fold': fold_idx + 1,
            'test_loss': test_loss,
            'test_accuracy': test_accuracy,
            'test_metrics': test_metrics,
            'best_val_metric': trainer.best_val_metric,
        })

    # ---- Summary ----
    print(f"\n{'='*60}")
    print("K-Fold CV Summary")
    print(f"{'='*60}")

    accuracies = []
    for result in fold_results:
        acc = result['test_accuracy']
        accuracies.append(acc)
        print(f"  Fold {result['fold']}: accuracy={acc:.4f}, "
              f"test_loss={result['test_loss']:.4f}, "
              f"best_val_within1={result['best_val_metric']:.4f}")

    avg_acc = np.mean(accuracies)
    std_acc = np.std(accuracies)
    print(f"\n  Average accuracy: {avg_acc:.4f} +/- {std_acc:.4f}")


if __name__ == '__main__':
    main()
