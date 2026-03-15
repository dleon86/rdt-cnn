"""Data augmentation transforms for training."""

from torchvision import transforms


def get_train_transform(config):
    """Build training augmentation pipeline from config."""
    aug_config = config.get('augmentation', {})
    transform_list = []

    if aug_config.get('horizontal_flip', False):
        transform_list.append(transforms.RandomHorizontalFlip())

    rotation = aug_config.get('rotation_degrees', 0)
    if rotation > 0:
        transform_list.append(transforms.RandomRotation(rotation))

    brightness = aug_config.get('brightness', 0)
    contrast = aug_config.get('contrast', 0)
    if brightness > 0 or contrast > 0:
        transform_list.append(transforms.ColorJitter(
            brightness=brightness, contrast=contrast
        ))

    if len(transform_list) == 0:
        return None

    return transforms.Compose(transform_list)


def get_val_transform():
    """Validation/test: no augmentation."""
    return None
