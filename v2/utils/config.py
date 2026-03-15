"""Configuration loading with base config inheritance."""

import yaml
from pathlib import Path
from copy import deepcopy


def deep_merge(base, override):
    """Recursively merge override dict into base dict."""
    result = deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def load_config(config_path):
    config_path = Path(config_path)
    with open(config_path) as f:
        config = yaml.safe_load(f)
    if '_base_' in config:
        base_path = config_path.parent / config.pop('_base_')
        base_config = load_config(base_path)
        config = deep_merge(base_config, config)
    return config
