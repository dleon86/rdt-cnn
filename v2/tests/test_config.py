"""Tests for YAML config loading with base config inheritance."""

from pathlib import Path

from v2.utils.config import load_config, deep_merge

CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"


def test_load_base_config():
    """load_config on base.yaml returns expected default values."""
    config = load_config(CONFIGS_DIR / "base.yaml")
    assert config["training"]["batch_size"] == 16
    assert config["data"]["image_size"] == [224, 896]


def test_load_experiment_inherits_and_overrides():
    """load_config on resnet18_ordinal.yaml inherits base and applies overrides."""
    config = load_config(CONFIGS_DIR / "resnet18_ordinal.yaml")
    # Inherited from base
    assert config["training"]["batch_size"] == 16
    assert config["data"]["image_size"] == [224, 896]
    assert config["scheduler"]["name"] == "reduce_on_plateau"
    # Overridden / added by experiment
    assert config["model"]["backbone"] == "resnet18"
    assert config["model"]["label_mode"] == "ordinal"
    assert config["experiment"]["name"] == "resnet18_ordinal"


def test_deep_merge_preserves_base_keys():
    """deep_merge keeps base keys that are not overridden."""
    base = {"a": 1, "nested": {"x": 10, "y": 20}}
    override = {"nested": {"x": 99}, "b": 2}
    merged = deep_merge(base, override)
    assert merged["a"] == 1
    assert merged["b"] == 2
    assert merged["nested"]["x"] == 99
    assert merged["nested"]["y"] == 20
