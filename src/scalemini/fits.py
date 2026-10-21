"""Scaling-law fits (numpy/scipy only). Ported from build plan Appendix B2, plus bound checks,
IsoFLOP exponents, pure power laws and bootstrap. Natural logs throughout; loss in nats/char.

Data is passed as a dict of equal-length numpy arrays: N (params), D (chars), L (loss), C (budget).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.optimize import curve_fit, minimize
from scipy.special import logsumexp

DELTA = 1e-3
BOUNDS = [(-5.0, 40.0), (-5.0, 40.0), (-5.0, 5.0), (0.01, 2.0), (0.01, 2.0)]   # lnA, lnB, lnE, alpha, beta
NAMES = ("lnA", "lnB", "lnE", "alpha", "beta")


def _huber_grad(theta, lnN, lnD, lnL, delta):
    a, b, e, alpha, beta = theta
    z = np.stack([a - alpha * lnN, b - beta * lnD, np.full_like(lnN, e)], axis=0)
    lse = logsumexp(z, axis=0)
    r = lse - lnL
    ar = np.abs(r)
    h = np.where(ar <= delta, 0.5 * r * r, delta * (ar - 0.5 * delta))
    dh = np.clip(r, -delta, delta)
    w = np.exp(z - lse)
    g = np.array([np.sum(dh * w[0]), np.sum(dh * w[1]), np.sum(dh * w[2]),
                  np.sum(dh * (-w[0] * lnN)), np.sum(dh * (-w[1] * lnD))])
    return h.sum(), g


def fit_parametric(N, D, L, n_starts: int = 60, seed: int = 0, x0=None, delta: float = DELTA,
                   no_offset: bool = False) -> dict:
    """L(N,D) = E + A/N^alpha + B/D^beta by Huber loss on log L, multi-start L-BFGS-B.

    x0 (optional): a previous fit's dict, used as one extra start (warm start for bootstraps).
    at_bound lists parameters within 0.1% of the bound width of a bound; such a fit is not reported
    as an exponent. no_offset=True fixes E at ~0 (exp(-50)) for the RQ5 with/without-E comparison.
    """
    bounds = list(BOUNDS)
    if no_offset:
        bounds[2] = (-50.0, -50.0)
    rng = np.random.default_rng(seed)
    lnN, lnD, lnL = np.log(N), np.log(D), np.log(L)
    starts = [np.array([rng.uniform(0, 25), rng.uniform(0, 25), rng.uniform(-1, 1),
                        rng.uniform(0.05, 1.5), rng.uniform(0.05, 1.5)]) for _ in range(n_starts)]
    if x0 is not None:
        starts.insert(0, np.array([np.log(x0["A"]), np.log(x0["B"]), np.log(x0["E"]),
                                   x0["alpha"], x0["beta"]]))
    if no_offset:
        for st in starts:
            st[2] = -50.0
    best = None
    for s in starts:
        res = minimize(_huber_grad, s, args=(lnN, lnD, lnL, delta), jac=True, method="L-BFGS-B",
                       bounds=bounds, options=dict(maxiter=2000, ftol=1e-15, gtol=1e-12))
        if best is None or res.fun < best.fun:
            best = res
    a, b, e, alpha, beta = best.x
    at_bound = [n for n, v, (lo, hi) in zip(NAMES, best.x, bounds)
                if hi > lo and min(v - lo, hi - v) < 1e-3 * (hi - lo)]
    return dict(E=float(np.exp(e)), A=float(np.exp(a)), B=float(np.exp(b)), alpha=float(alpha),
                beta=float(beta), loss=float(best.fun), at_bound=at_bound)


def predict(p: dict, N, D):
    return p["E"] + p["A"] / np.asarray(N, float) ** p["alpha"] + p["B"] / np.asarray(D, float) ** p["beta"]


def loglog_interp(xs, ys) -> Callable:
    """Piecewise-linear interpolation in log-log space with linear extrapolation at both ends.
    Used to turn the discrete size ladder's FLOPs-per-token into a function of N."""
    lx, ly = np.log(np.asarray(xs, float)), np.log(np.asarray(ys, float))
    o = np.argsort(lx)
    lx, ly = lx[o], ly[o]

    def f(N):
        x = np.log(np.asarray(N, float))
        y = np.interp(x, lx, ly)
        lo, hi = x < lx[0], x > lx[-1]
        y = np.where(lo, ly[0] + (x - lx[0]) * (ly[1] - ly[0]) / (lx[1] - lx[0]), y)
        y = np.where(hi, ly[-1] + (x - lx[-1]) * (ly[-1] - ly[-2]) / (lx[-1] - lx[-2]), y)
        return np.exp(y)
    return f


def frontier(p: dict, C_list, fpt: Callable, n_lo: float = 1e3, n_hi: float = 1e9, n_pts: int = 4000):
    """For each C, (N_opt, D_opt) minimising predicted loss subject to fpt(N) * D = C."""
    Ns = np.logspace(np.log10(n_lo), np.log10(n_hi), n_pts)
    f = fpt(Ns)
    out = []
    for C in C_list:
        D = C / f
        i = int(np.argmin(predict(p, Ns, D)))
        out.append((Ns[i], D[i]))
    return np.array(out)


def frontier_exponent(p: dict, C_list, fpt: Callable, n_lo: float = 1e3, n_hi: float = 1e9):
    """Slopes a, b of log N_opt and log D_opt against log C. Raises if an optimum hits the search edge."""
    fr = frontier(p, C_list, fpt, n_lo, n_hi)
    if np.any(fr[:, 0] <= n_lo * 1.01) or np.any(fr[:, 0] >= n_hi * 0.99):
        raise ValueError("optimum on the search boundary: widen n_lo/n_hi")
    x = np.log(C_list)
    return float(np.polyfit(x, np.log(fr[:, 0]), 1)[0]), float(np.polyfit(x, np.log(fr[:, 1]), 1)[0])


def isoflop_vertex(N, L):
    """Parabola of L against log N; returns (N_opt, interior). interior is False if curvature <= 0
    or the vertex is not strictly inside the tested sizes (rule R6)."""
    x = np.log(np.asarray(N, float))
    c2, c1, _ = np.polyfit(x, np.asarray(L, float), 2)
    if c2 <= 0:
        return float("nan"), False
    xv = -c1 / (2 * c2)
    return float(np.exp(np.clip(xv, -700, 700))), bool(x.min() < xv < x.max())


def isoflop_exponent(data: dict, min_sizes: int = 4, min_budgets: int = 3) -> dict:
    """IsoFLOP (approach 2): vertex per budget, then slopes of log N_opt and log D_opt against log C.
    D_opt is interpolated along the budget's own (log N, log D) points. Budgets with fewer than
    min_sizes distinct sizes or a non-interior vertex are excluded."""
    C = np.asarray(data["C"], float)
    rows = []
    for c in np.unique(C[C > 0]):
        m = C == c
        N, D, L = (np.asarray(data[k], float)[m] for k in ("N", "D", "L"))
        if len(np.unique(N)) < min_sizes:
            rows.append(dict(C=c, N_opt=np.nan, D_opt=np.nan, interior=False, n_sizes=len(np.unique(N))))
            continue
        n_opt, ok = isoflop_vertex(N, L)
        o = np.argsort(N)
        d_opt = float(np.exp(np.interp(np.log(n_opt), np.log(N[o]), np.log(D[o])))) if ok else np.nan
        rows.append(dict(C=c, N_opt=n_opt, D_opt=d_opt, interior=ok, n_sizes=len(np.unique(N))))
    acc = [r for r in rows if r["interior"]]
    a = b = float("nan")
    if len(acc) >= min_budgets:
        x = np.log([r["C"] for r in acc])
        a = float(np.polyfit(x, np.log([r["N_opt"] for r in acc]), 1)[0])
        b = float(np.polyfit(x, np.log([r["D_opt"] for r in acc]), 1)[0])
    return dict(a=a, b=b, n_accepted=len(acc), budgets=rows)


def powerlaw(x, L, offset: bool = False) -> dict:
    """L = c * x^-alpha (log-log least squares), or with offset L = E + c * x^-alpha (curve_fit)."""
    x, L = np.asarray(x, float), np.asarray(L, float)
    if not offset:
        slope, icpt = np.polyfit(np.log(x), np.log(L), 1)
        pred = np.exp(icpt) * x ** slope
        out = dict(alpha=float(-slope), c=float(np.exp(icpt)), E=0.0)
    else:
        f = lambda xx, E, lnc, al: E + np.exp(lnc - al * np.log(xx))  # noqa: E731
        p0 = [0.5 * L.min(), np.log(L.max()) + 0.3 * np.log(x.min()), 0.3]
        (E, lnc, al), _ = curve_fit(f, x, L, p0=p0, bounds=([0, -50, 0], [L.min(), 50, 3]), maxfev=20000)
        pred = f(x, E, lnc, al)
        out = dict(alpha=float(al), c=float(np.exp(lnc)), E=float(E))
    out["rms_log_resid"] = float(np.sqrt(np.mean((np.log(pred) - np.log(L)) ** 2)))
    return out


def bootstrap(data: dict, stat_fn: Callable[[dict], np.ndarray], B: int, seed: int, mode: str,
              sigma: float | None = None, center=None) -> dict:
    """Bootstrap distribution of stat_fn.

    mode 'noise': L* = center * exp(eps), eps ~ N(0, sigma^2); center = fitted predictions.
    mode 'case_strat': resample rows with replacement within each budget C (C == 0 rows as one group).
    Resamples where stat_fn raises or returns non-finite values are counted as degenerate (NaN rows).
    """
    rng = np.random.default_rng(seed)
    n = len(data["L"])
    groups = [np.flatnonzero(np.asarray(data["C"]) == c) for c in np.unique(data["C"])]
    draws = []
    for _ in range(B):
        if mode == "noise":
            if sigma is None or center is None:
                raise ValueError("noise mode needs sigma and center")
            d = dict(data, L=np.asarray(center, float) * np.exp(rng.normal(0, sigma, n)))
        elif mode == "case_strat":
            idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
            d = {k: np.asarray(v)[idx] for k, v in data.items()}
        else:
            raise ValueError(f"unknown mode {mode!r}")
        try:
            s = np.atleast_1d(np.asarray(stat_fn(d), float))
        except (ValueError, np.linalg.LinAlgError, RuntimeError):
            s = None
        draws.append(s)
    k = max((len(s) for s in draws if s is not None), default=1)
    arr = np.array([s if s is not None else np.full(k, np.nan) for s in draws])
    degenerate = ~np.all(np.isfinite(arr), axis=1)
    return dict(draws=arr, degenerate_frac=float(degenerate.mean()),
                lo=np.nanpercentile(arr, 2.5, axis=0), hi=np.nanpercentile(arr, 97.5, axis=0))
