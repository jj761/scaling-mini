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


def test_hash_stable_and_sensitive(tmp_path):
    assert config_hash(load_config()) == config_hash(load_config())
    raw = _raw()
    raw["optimizer"]["weight_decay"] = 0.11
    assert config_hash(load_config(_write(tmp_path, raw))) != config_hash(load_config())
