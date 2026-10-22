"""C4: T15 measured coverage on correctly specified data (misspecified data: scripts/addendum_analysis.py)."""
import pytest

from test_fits import LAW, _our_design
from scalemini.fits import fit_parametric, frontier_exponent, predict


def test_T15_data_are_correctly_specified():
    """On noiseless data from T15's generator, the fitted form recovers the true frontier exponent."""
    design, fpt_fn, C_list = _our_design()
    clean = predict(LAW, design["N"], design["D"])
    p = fit_parametric(design["N"], design["D"], clean, n_starts=25, seed=0)
    a_true, _ = frontier_exponent(LAW, C_list, fpt_fn)
    a_fit, _ = frontier_exponent(p, C_list, fpt_fn)
    assert a_fit == pytest.approx(a_true, abs=1e-3)
