"""Smoke tests for the unified Trainer."""

import torch
from torch.utils.data import DataLoader, TensorDataset

from v2.training.trainer import Trainer, RDTModel


def _make_config():
    return {
        'experiment': {'name': 'smoke_test'},
        'data': {
            'image_size': [32, 64],
        },
        'model': {
            'backbone': 'cnet',
            'label_mode': 'regression',
            'pretrained': False,
            'dropout': 0.1,
            'freeze_epochs': 0,
        },
        'optimizer': {
            'lr': 1e-3,
            'weight_decay': 1e-4,
        },
        'scheduler': {
            'factor': 0.5,
            'patience': 5,
        },
        'training': {
            'epochs': 1,
            'patience': 10,
            'grad_clip': 1.0,
        },
        'wandb': {
            'enabled': False,
        },
    }


def _make_loaders(batch_size=4, n_samples=8):
    images = torch.randn(n_samples, 3, 32, 64)
    targets = torch.rand(n_samples)
    dataset = TensorDataset(images, targets)
    loader = DataLoader(dataset, batch_size=batch_size)
    return loader, loader  # same loader for train and val


def test_trainer_smoke():
    config = _make_config()
    trainer = Trainer(config, device='cpu')
    train_loader, val_loader = _make_loaders()
    history = trainer.train(train_loader, val_loader)

    assert 'train_loss' in history
    assert len(history['train_loss']) == 1
    assert 'val_loss' in history
    assert len(history['val_loss']) == 1
    assert 'val_accuracy' in history
    assert 'lr' in history


def test_rdt_model_forward():
    from v2.models.backbones import get_backbone
    from v2.models.heads import RegressionHead

    backbone = get_backbone('cnet', image_size=(32, 64))
    head = RegressionHead(backbone.out_features, dropout=0.1)
    model = RDTModel(backbone, head)

    x = torch.randn(2, 3, 32, 64)
    out = model(x)
    assert out.shape == (2,)


def test_checkpoint_save_load(tmp_path):
    config = _make_config()
    trainer = Trainer(config, device='cpu', checkpoint_dir=str(tmp_path))
    train_loader, val_loader = _make_loaders()
    history = trainer.train(train_loader, val_loader)

    # Verify checkpoint was saved
    ckpt_path = tmp_path / 'smoke_test_best.pth'
    assert ckpt_path.exists()

    # Load checkpoint into a new trainer
    trainer2 = Trainer(config, device='cpu', checkpoint_dir=str(tmp_path))
    metrics = trainer2.load_checkpoint(str(ckpt_path))
    assert isinstance(metrics, dict)
