"""Addendum analysis (scripts/addendum_analysis.py): data-set selection, measured 1e14 noise, estimation."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

from fake_runs import write_fake  # noqa: E402


@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    import dataclasses
    from scalemini.grid import RunSpec
    out = tmp_path_factory.mktemp("add")
    recs = write_fake(out, noise=0.002, seed=3)
    rng = np.random.default_rng(0)
    for r in [r for r in recs if r["kind"] == "grid" and r["C"] == 1e14]:
        spec = RunSpec.from_dict(r)
        seconds = dataclasses.replace(spec, kind="addendum", seed_init=4026, seed_data=4026)
        new = dict(r) | seconds.to_dict() | {"val_loss_final": r["val_loss_final"] * float(np.exp(rng.normal(0, 0.004)))}
        (out / "runs" / f"{seconds.run_id}.json").write_text(json.dumps(new))
        if (r["L"], r["d"]) == (6, 128):     # LR-check runs: same seed, other LR -> must never enter a fit
            for f in (0.5, 2.0):
                lr = dataclasses.replace(spec, kind="addendum", peak_lr=spec.peak_lr * f)
                (out / "runs" / f"{lr.run_id}.json").write_text(json.dumps(dict(r) | lr.to_dict()))
    return out


def test_datasets_take_second_seeds_but_not_lr_checks(fake):
    from addendum_analysis import cells_with_noise, datasets
    from scalemini.analysis import load_runs
    ds = datasets(load_runs(fake / "runs"), {})
    assert len(ds["original"]) == 89
    assert len(ds["addendum"]) == 89 + 5                      # five second seeds, no LR-check runs
    assert set(ds["addendum"][ds["addendum"].kind == "addendum"].seed_init) == {4026}
    _, nb = cells_with_noise(ds["addendum"])
    row = nb.set_index("C").loc[1e14]
    assert row.df == 5 and pd.isna(row.borrowed_from)          # 1e14 noise is measured, not borrowed
    _, nb0 = cells_with_noise(ds["original"])
    assert nb0.set_index("C").loc[1e14, "borrowed_from"] == 3e13


def test_estimate_returns_all_methods_with_intervals(fake):
    from addendum_analysis import QUANT, cells_with_noise, datasets, estimate, verdicts
    from scalemini.analysis import ladder, load_runs
    from scalemini.config import load_config
    cfg = load_config()
    cm, _ = cells_with_noise(datasets(load_runs(fake / "runs"), {})["addendum"])
    est = estimate(cm, cfg, ladder(cfg, 27), B=12, seed=1, workers=1)
    for q in QUANT:
        assert np.isfinite(est[q]["point"]), q
    assert est["a_surface"]["lo"] <= est["a_surface"]["hi"]
    v = verdicts(0.6, 0.95)
    assert v["contains_0.73"] and v["contains_0.88"] and not v["contains_0.5"]


def test_local_isoflop_matches_exponent_for_exact_power_law():
    """Local exponents between consecutive vertices of an exact power law all equal the slope."""
    import math
    C = [1e12, 1e13, 1e14]
    N = [1e5 * (c / 1e12) ** 0.6 for c in C]
    loc = [math.log(N[i + 1] / N[i]) / math.log(C[i + 1] / C[i]) for i in range(2)]
    assert loc == pytest.approx([0.6, 0.6])
