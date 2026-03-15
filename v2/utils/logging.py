"""Weights & Biases logging utility."""

import wandb
from pathlib import Path


class ExperimentLogger:
    """Thin wrapper around W&B for experiment tracking."""

    def __init__(self, config, enabled=True):
        self.enabled = enabled and config.get('wandb', {}).get('enabled', True)
        if self.enabled:
            wandb.init(
                project=config.get('wandb', {}).get('project', 'rdt-cnn-v2'),
                name=config.get('experiment', {}).get('name', 'unnamed'),
                config=config,
                reinit=True,
            )

    def log(self, metrics, step=None):
        if self.enabled:
            wandb.log(metrics, step=step)

    def log_confusion_matrix(self, y_true, y_pred, class_names=None):
        if self.enabled:
            wandb.log({
                "confusion_matrix": wandb.plot.confusion_matrix(
                    y_true=y_true, preds=y_pred, class_names=class_names
                )
            })

    def finish(self):
        if self.enabled:
            wandb.finish()
