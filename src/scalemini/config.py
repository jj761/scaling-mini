"""Load config.yaml into frozen dataclasses. Unknown or missing keys are errors."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Corpus:
    name: str
    n_train: int
    n_val: int
    n_test: int
    vocab_size: int


@dataclass(frozen=True)
class Model:
    sizes: tuple
    head_dim: int
    mlp_ratio: int
    init_std: float


@dataclass(frozen=True)
class Optimizer:
    betas: tuple
    weight_decay: float
    grad_clip: float


@dataclass(frozen=True)
class Schedule:
    final_lr_fraction: float
    warmup_min_steps: int
    warmup_min_frac: float
    warmup_max_frac: float


@dataclass(frozen=True)
class Batch:
    tps_divisor: int
    tps_min: int
    tps_max: int


@dataclass(frozen=True)
class Grid:
    budgets_core: tuple
    budgets_supplementary: tuple
    D_min: float
    D_max: float
    flop_count: str


@dataclass(frozen=True)
class LrSweep:
    ladder_ratio: float
    n_lrs: int
    guess_lr: float


@dataclass(frozen=True)
class Seeds:
    base: int
    grid_offset: int
    extra_seeds: int
    noise_cells: tuple
    grid_seeds: tuple
    slice_seeds: int


@dataclass(frozen=True)
class Eval:
    fit_slice: tuple
    lr_select_slice: tuple
    interim_chars: int
    n_interim: int


@dataclass(frozen=True)
class Fits:
    huber_delta: float
    n_starts: int
    bootstrap_resamples: int
    bootstrap_seed: int
    n_search_range: tuple


@dataclass(frozen=True)
class Compute:
    allowance_hours_per_machine: float
    torch_compile: bool
    dtype: str


@dataclass(frozen=True)
class Config:
    project: str
    corpus: Corpus
    context: int
    model: Model
    optimizer: Optimizer
    schedule: Schedule
    batch: Batch
    grid: Grid
    lr_sweep: LrSweep
    seeds: Seeds
    eval: Eval
    fits: Fits
    compute: Compute


_NUMERIC_STR = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")
_SCALARS = {"int": int, "float": (int, float), "str": str, "bool": bool}


def _freeze(v: Any, where: str) -> Any:
    if isinstance(v, list):
        return tuple(_freeze(x, where) for x in v)
    if isinstance(v, str) and _NUMERIC_STR.match(v):
        # PyYAML (YAML 1.1) reads 3.0e12 as a string; it must be written 3.0e+12
        raise ValueError(f"{where}: {v!r} is a string that looks like a number; write e.g. 3.0e+12")
    return v


def _build(cls, raw: dict, where: str):
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: expected a mapping")
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(raw) - set(fields)
    missing = set(fields) - set(raw)
    if unknown:
        raise ValueError(f"{where}: unknown keys {sorted(unknown)}")
    if missing:
        raise ValueError(f"{where}: missing keys {sorted(missing)}")
    kwargs = {}
    for name, f in fields.items():
        v = raw[name]
        if f.type in _SECTIONS:
            v = _build(_SECTIONS[f.type], v, f"{where}.{name}")
        else:
            v = _freeze(v, f"{where}.{name}")
            want = _SCALARS.get(f.type)
            if want and (not isinstance(v, want) or (f.type != "bool" and isinstance(v, bool))):
                raise ValueError(f"{where}.{name}: expected {f.type}, got {type(v).__name__} {v!r}")
        kwargs[name] = v
    return cls(**kwargs)


_SECTIONS = {c.__name__: c for c in (Corpus, Model, Optimizer, Schedule, Batch, Grid,
                                     LrSweep, Seeds, Eval, Fits, Compute)}


def load_config(path: str | Path = ROOT / "config.yaml") -> Config:
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return _build(Config, raw, "config")


def config_hash(cfg: Config) -> str:
    blob = json.dumps(dataclasses.asdict(cfg), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()
