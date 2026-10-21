"""C8: T12 recovery, T13 frontier exponent and boundary guard, T14 IsoFLOP, T15 bootstrap coverage."""
import numpy as np
import pytest

from scalemini.config import load_config
from scalemini.fits import (bootstrap, fit_parametric, frontier_exponent, isoflop_exponent,
                            isoflop_vertex, loglog_interp, powerlaw, predict)
from scalemini.flops import fpt, n_params
from scalemini.grid import cells

TRUE = dict(E=1.69, A=406.4, B=410.7, alpha=0.34, beta=0.28)     # Hoffmann approach-3 constants
SIX_N = lambda N: 6.0 * np.asarray(N)                              # noqa: E731


def _grid_data():
    N, D = np.meshgrid(np.logspace(7, 10, 6), np.logspace(9, 12, 6))
    N, D = N.ravel(), D.ravel()
    return N, D, predict(TRUE, N, D)


def test_T12_noiseless_recovery():
    N, D, L = _grid_data()
    p = fit_parametric(N, D, L, n_starts=60, seed=0)
    assert p["at_bound"] == []
    for k in ("E", "alpha", "beta"):
        assert p[k] == pytest.approx(TRUE[k], abs=5e-4), k
    for k in ("A", "B"):
        assert p[k] == pytest.approx(TRUE[k], rel=1e-3), k


def test_T13_frontier_exponent_and_guard():
    C = np.logspace(16, 22, 7)
    a, b = frontier_exponent(TRUE, C, SIX_N, n_lo=1e3, n_hi=1e12)
    assert a == pytest.approx(0.28 / (0.34 + 0.28), abs=0.005)       # 0.4516
    assert a + b == pytest.approx(1.0, abs=0.005)
    with pytest.raises(ValueError, match="boundary"):
        frontier_exponent(TRUE, C, SIX_N, n_lo=1e3, n_hi=1e6)


def _isoflop_data(law, C_list, fpt_fn, spread=1.0, k=9, noise=0.0, rng=None):
    """k sizes log-spaced +-spread decades around the true optimum at each budget."""
    from scalemini.fits import frontier
    fr = frontier(law, C_list, fpt_fn, 1e2, 1e13)
    rows = []
    for C, (n_opt, _) in zip(C_list, fr):
        for N in n_opt * np.logspace(-spread, spread, k):
            D = C / fpt_fn(N)
            L = predict(law, N, D)
            if noise:
                L = L * np.exp(rng.normal(0, noise))
            rows.append((C, N, D, float(L)))
    C, N, D, L = map(np.array, zip(*rows))
    return dict(C=C, N=N, D=D, L=L)


def test_T14_isoflop_close_to_frontier():
    C_list = np.logspace(18, 21, 4)
    data = _isoflop_data(TRUE, C_list, SIX_N)
    iso = isoflop_exponent(data)
    a_front, _ = frontier_exponent(TRUE, C_list, SIX_N, 1e3, 1e12)
    assert iso["n_accepted"] == 4
    assert iso["a"] == pytest.approx(a_front, abs=0.01)


def test_isoflop_rejects_edge_and_concave():
    N = np.array([1e5, 2e5, 4e5, 8e5])
    assert isoflop_vertex(N, [3.0, 2.9, 2.8, 2.7])[1] is False        # monotone: vertex outside
    assert isoflop_vertex(N, [2.0, 2.5, 2.5, 2.0])[1] is False        # concave
    assert isoflop_vertex(N, [3.0, 2.8, 2.8, 3.0])[1] is True


def test_isoflop_needs_three_budgets():
    data = _isoflop_data(TRUE, np.logspace(18, 19, 2), SIX_N)
    assert np.isnan(isoflop_exponent(data)["a"])


def test_T15c_at_bound_flagged():
    # beta far above the upper bound of 2 -> the fit pins beta at the bound
    law = dict(E=1.0, A=50.0, B=1e9, alpha=0.3, beta=3.5)
    N, D = np.meshgrid(np.logspace(4, 6, 5), np.logspace(6, 8, 5))
    p = fit_parametric(N.ravel(), D.ravel(), predict(law, N.ravel(), D.ravel()), n_starts=20)
    assert "beta" in p["at_bound"]


def test_powerlaw_no_offset_and_offset():
    x = np.logspace(4, 7, 8)
    pl = powerlaw(x, 5.0 * x ** -0.1)
    assert pl["alpha"] == pytest.approx(0.1, abs=1e-9) and pl["rms_log_resid"] < 1e-9
    po = powerlaw(x, 1.2 + 40.0 * x ** -0.3, offset=True)
    assert po["alpha"] == pytest.approx(0.3, abs=1e-3) and po["E"] == pytest.approx(1.2, abs=1e-3)


def test_loglog_interp_exact_on_knots_and_smooth():
    f = loglog_interp([1, 10, 100], [6, 50, 400])
    assert np.allclose(f(np.array([1, 10, 100])), [6, 50, 400])
    assert f(1000.0) == pytest.approx(400 * 8.0)                       # extrapolates last slope (log2 8)


def test_T15b_case_bootstrap_flags_degenerate():
    rng = np.random.default_rng(0)
    data = _isoflop_data(TRUE, np.logspace(18, 20, 3), SIX_N, k=4, noise=0.002, rng=rng)
    # with 4 sizes per budget, requiring 4 distinct sizes makes every resample degenerate
    strict = bootstrap(data, lambda d: [isoflop_exponent(d)["a"]], B=200, seed=1, mode="case_strat")
    assert strict["degenerate_frac"] == 1.0
    # resamples need >= 3 distinct sizes for a parabola; some still fail, and are counted
    out = bootstrap(data, lambda d: [isoflop_exponent(d, min_sizes=3)["a"]], B=200, seed=1,
                    mode="case_strat")
    assert 0 < out["degenerate_frac"] < 1
    assert out["draws"].shape == (200, 1)


# ---------- our design ----------

def _our_design():
    cfg = load_config()
    V, ctx = 27, cfg.context
    Ns = [n_params(L, d, ctx, V)["N_nonemb"] for L, d in cfg.model.sizes]
    fpts = [fpt(L, d, ctx, V) for L, d in cfg.model.sizes]
    fpt_fn = loglog_interp(Ns, fpts)
    rows = [(c["C"], n_params(c["L"], c["d"], ctx, V)["N_nonemb"], c["D"]) for c in cells(cfg, V)]
    C, N, D = map(np.array, zip(*rows))
    return dict(C=C, N=N, D=D), fpt_fn, np.array(sorted(set(C)))


LAW = dict(E=1.0, A=15.0, B=25.0, alpha=0.34, beta=0.28)          # build plan 6.9 assumed law


def _coverage_one(i, B=200):
    design, fpt_fn, C_list = _our_design()
    a_true, _ = frontier_exponent(LAW, C_list, fpt_fn)
    rng = np.random.default_rng(1000 + i)
    clean = predict(LAW, design["N"], design["D"])
    data = dict(design, L=clean * np.exp(rng.normal(0, 0.005, len(clean))))
    p = fit_parametric(data["N"], data["D"], data["L"], n_starts=25, seed=i)

    def stat(d):
        q = fit_parametric(d["N"], d["D"], d["L"], n_starts=2, seed=0, x0=p)   # warm + 2
        return [frontier_exponent(q, C_list, fpt_fn)[0]]
    out = bootstrap(data, stat, B=B, seed=i, mode="noise", sigma=0.005,
                    center=predict(p, data["N"], data["D"]))
    return bool(out["lo"][0] <= a_true <= out["hi"][0])


def test_bootstrap_noise_smoke():
    assert isinstance(_coverage_one(0, B=20), bool)


@pytest.mark.slow
def test_T15_bootstrap_coverage():
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor() as ex:
        hits = list(ex.map(_coverage_one, range(200)))
    cov = np.mean(hits)
    print(f"coverage = {cov:.3f}")
    assert cov >= 0.90


def test_no_offset_fit_recovers_pure_surface():
    law = dict(E=0.0, A=40.0, B=60.0, alpha=0.3, beta=0.25)
    N, D = np.meshgrid(np.logspace(4, 7, 5), np.logspace(6, 8, 5))
    L = predict(law, N.ravel(), D.ravel())
    p = fit_parametric(N.ravel(), D.ravel(), L, n_starts=20, no_offset=True)
    assert p["E"] < 1e-20 and p["at_bound"] == []
    assert p["alpha"] == pytest.approx(0.3, abs=1e-3) and p["beta"] == pytest.approx(0.25, abs=1e-3)
