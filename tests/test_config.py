"""C1: config loader rejects unknown/missing keys; hash is stable and sensitive."""
import dataclasses

import pytest
import yaml

from scalemini.config import ROOT, config_hash, load_config


def _write(tmp_path, raw):
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return p


def _raw():
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


def test_loads_and_is_frozen():
    cfg = load_config()
    assert cfg.context == 128
    assert cfg.model.sizes[0] == (2, 32)
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.context = 64


def test_unknown_key_raises(tmp_path):
    raw = _raw()
    raw["optimizer"]["momentum"] = 0.9
    with pytest.raises(ValueError, match="unknown"):
        load_config(_write(tmp_path, raw))


def test_missing_key_raises(tmp_path):
    raw = _raw()
    del raw["schedule"]["final_lr_fraction"]
    with pytest.raises(ValueError, match="missing"):
        load_config(_write(tmp_path, raw))


def test_numeric_string_rejected(tmp_path):
    p = tmp_path / "c.yaml"
    text = (ROOT / "config.yaml").read_text(encoding="utf-8").replace("3.0e+12", "3.0e12", 1)
    p.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="looks like a number"):
        load_config(p)


def test_scalar_type_checked(tmp_path):
    raw = _raw()
    raw["context"] = "128x"
    with pytest.raises(ValueError, match="expected int"):
        load_config(_write(tmp_path, raw))


def test_all_numbers_are_numbers():
    cfg = load_config()
    assert all(isinstance(c, float) for c in cfg.grid.budgets_core + cfg.grid.budgets_supplementary)
    assert isinstance(cfg.grid.D_min, float) and isinstance(cfg.fits.huber_delta, float)


def test_hash_stable_and_sensitive(tmp_path):
    assert config_hash(load_config()) == config_hash(load_config())
    raw = _raw()
    raw["optimizer"]["weight_decay"] = 0.11
    assert config_hash(load_config(_write(tmp_path, raw))) != config_hash(load_config())
