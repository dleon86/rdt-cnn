"""Unified trainer with early stopping, checkpointing, and W&B logging."""

import os
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn

from v2.models.backbones import get_backbone
from v2.models.heads import ClassificationHead, RegressionHead, OrdinalHead
from v2.training.losses import get_loss_fn
from v2.training.metrics import MetricTracker
from v2.utils.logging import ExperimentLogger


class RDTModel(nn.Module):
    """Simple wrapper combining a backbone feature extractor with a task head."""

    def __init__(self, backbone: nn.Module, head: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.head(features)


class Trainer:
    """Config-driven trainer supporting classification, regression, and ordinal modes."""

    def __init__(self, config: dict, device: str = 'cuda', checkpoint_dir: Optional[str] = None):
        self.config = config
        self.device = torch.device(device)
        self.label_mode = config['model']['label_mode']

        # Build model
        model_cfg = config['model']
        image_size = tuple(config['data'].get('image_size', [224, 896]))
        backbone = get_backbone(
            model_cfg['backbone'],
            image_size=image_size,
            pretrained=model_cfg.get('pretrained', True),
        )
        head = self._build_head(backbone.out_features, config)
        self.model = RDTModel(backbone, head).to(self.device)

        # Loss
        self.criterion = get_loss_fn(self.label_mode)

        # Optimizer
        opt_cfg = config.get('optimizer', {})
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=opt_cfg.get('lr', 1e-3),
            weight_decay=opt_cfg.get('weight_decay', 1e-4),
        )

        # Scheduler — mode='max' because we step on within_1_accuracy
        sched_cfg = config.get('scheduler', {})
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='max',
            factor=sched_cfg.get('factor', 0.5),
            patience=sched_cfg.get('patience', 8),
        )

        # Metrics
        self.metric_tracker = MetricTracker(self.label_mode)

        # Logger (disabled if wandb.enabled is False)
        wandb_enabled = config.get('wandb', {}).get('enabled', False)
        self.logger = ExperimentLogger(config, enabled=wandb_enabled)

        # Checkpoint directory
        if checkpoint_dir is None:
            checkpoint_dir = os.path.join('v2', 'results')
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Early stopping + checkpoint state (criterion: max within_1_accuracy)
        self.best_val_metric = 0.0
        training_cfg = config.get('training', {})
        self.patience = training_cfg.get('early_stopping_patience', 15)
        self.patience_counter = 0

        # Freeze/unfreeze schedule
        self.freeze_epochs = model_cfg.get('freeze_epochs', 0)

        # Training settings
        self.num_epochs = training_cfg.get('num_epochs', 75)
        self.grad_clip = training_cfg.get('grad_clip', 1.0)
        self.experiment_name = config.get('experiment', {}).get('name', 'experiment')

    def _build_head(self, in_features: int, config: dict) -> nn.Module:
        dropout = config['model'].get('dropout', 0.3)
        num_classes = config['model'].get('num_classes', 12)
        if self.label_mode == 'classification':
            return ClassificationHead(in_features, num_classes, dropout=dropout)
        elif self.label_mode == 'regression':
            return RegressionHead(in_features, dropout=dropout)
        elif self.label_mode == 'ordinal':
            return OrdinalHead(in_features, num_classes, dropout=dropout)
        else:
            raise ValueError(f"Unknown label_mode: {self.label_mode}")

    def train(self, train_loader, val_loader) -> Dict:
        """Run full training loop with early stopping and checkpointing.

        Returns:
            history dict with keys: train_loss, val_loss, val_accuracy, lr
        """
        history = {'train_loss': [], 'val_loss': [], 'val_accuracy': [], 'lr': []}

        # Freeze backbone if requested
        if self.freeze_epochs > 0 and hasattr(self.model.backbone, 'freeze'):
            self.model.backbone.freeze()
            print(f"Backbone frozen for first {self.freeze_epochs} epochs")

        for epoch in range(self.num_epochs):
            # Unfreeze backbone at the right epoch
            if epoch == self.freeze_epochs and self.freeze_epochs > 0:
                if hasattr(self.model.backbone, 'unfreeze'):
                    self.model.backbone.unfreeze()
                    print(f"Epoch {epoch}: backbone unfrozen")
                    # Optionally create new optimizer with differential LR
                    lr_backbone = self.config.get('optimizer', {}).get('lr_backbone')
                    if lr_backbone is not None:
                        lr_head = self.config.get('optimizer', {}).get('lr', 1e-3)
                        self.optimizer = torch.optim.AdamW([
                            {'params': self.model.backbone.parameters(), 'lr': lr_backbone},
                            {'params': self.model.head.parameters(), 'lr': lr_head},
                        ], weight_decay=self.config.get('optimizer', {}).get('weight_decay', 1e-4))
                        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                            self.optimizer, mode='max',
                            factor=self.config.get('scheduler', {}).get('factor', 0.5),
                            patience=self.config.get('scheduler', {}).get('patience', 8),
                        )

            # Train and validate
            train_loss = self._train_epoch(train_loader, self.grad_clip)
            val_loss, metrics = self._validate(val_loader)

            # Scheduler step on within_1_accuracy (mode='max')
            val_metric = metrics.get('within_1_accuracy', metrics.get('exact_accuracy', 0.0))
            self.scheduler.step(val_metric)

            # Current LR
            current_lr = self.optimizer.param_groups[0]['lr']

            # Log to W&B
            log_dict = {
                'epoch': epoch,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'lr': current_lr,
            }
            log_dict.update({f'val_{k}': v for k, v in metrics.items()})
            self.logger.log(log_dict, step=epoch)

            # Record history
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['val_accuracy'].append(metrics.get('exact_accuracy', 0.0))
            history['lr'].append(current_lr)

            # Print summary
            metric_str = ', '.join(f'{k}: {v:.4f}' for k, v in metrics.items())
            print(
                f"Epoch {epoch + 1}/{self.num_epochs} | "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"LR: {current_lr:.6f} | {metric_str}"
            )

            # Checkpoint + early stopping on within_1_accuracy
            if val_metric > self.best_val_metric:
                self.best_val_metric = val_metric
                self.patience_counter = 0
                self._save_checkpoint(epoch, val_loss, metrics)
                print(f"  -> New best within_1_accuracy: {val_metric:.2f}%, checkpoint saved")
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.patience:
                    print(f"Early stopping at epoch {epoch + 1} (patience={self.patience})")
                    break

        self.logger.finish()
        return history

    def _train_epoch(self, train_loader, grad_clip: float) -> float:
        """Run one training epoch. Returns average loss."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        for images, targets in train_loader:
            images = images.to(self.device)
            targets = targets.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, targets)
            loss.backward()

            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)

            self.optimizer.step()
            total_loss += loss.item()
            num_batches += 1

        return total_loss / max(num_batches, 1)

    def _validate(self, val_loader):
        """Run validation. Returns (avg_loss, metrics_dict)."""
        self.model.eval()
        self.metric_tracker.reset()
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(self.device)
                targets = targets.to(self.device)

                outputs = self.model(images)
                loss = self.criterion(outputs, targets)
                total_loss += loss.item()
                num_batches += 1

                # Convert to lists for metric tracker
                if self.label_mode == 'ordinal':
                    self.metric_tracker.update(
                        outputs.cpu().tolist(),
                        targets.cpu().tolist(),
                        is_logits=True,
                    )
                elif self.label_mode == 'classification':
                    preds = outputs.argmax(dim=1).cpu().tolist()
                    self.metric_tracker.update(preds, targets.cpu().tolist())
                else:  # regression
                    self.metric_tracker.update(
                        outputs.cpu().tolist(),
                        targets.cpu().tolist(),
                    )

        avg_loss = total_loss / max(num_batches, 1)
        metrics = self.metric_tracker.compute()
        return avg_loss, metrics

    def _save_checkpoint(self, epoch: int, val_loss: float, metrics: dict):
        """Save model checkpoint."""
        path = self.checkpoint_dir / f"{self.experiment_name}_best.pth"
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_loss': val_loss,
            'metrics': metrics,
            'config': self.config,
        }, path)

    def load_checkpoint(self, path: str) -> dict:
        """Load a checkpoint and return its metrics dict."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.best_val_loss = checkpoint['val_loss']
        return checkpoint.get('metrics', {})
