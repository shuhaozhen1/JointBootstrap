"""Two-sample benchmarks, evaluated on common samples across location shifts."""

from functools import lru_cache
from math import factorial, perm, comb, log, sqrt, pi

import numpy as np
from scipy.special import erfc
from . import permutation


@lru_cache(None)
def he_scale(n, m, d, kind):
    """Exact null SDs for the two equal-covariance models, He et al. (B.163)."""
    if kind not in ("2A", "2B"):
        raise ValueError("He oracle restricted to common covariance")
    if min(n, m) < 6 or d < 2:
        raise ValueError("He requires both sample sizes >= 6 and d >= 2")
    variances = []
    h = np.arange(1, d)
    for q in range(1, 7):
        rho = 0.5**q
        D = d + (2 * ((d - h) @ (rho**h)) if kind == "2A" else d * (d - 1) * rho)
        variances.append(
            factorial(q) * D * sum(comb(q, i) / perm(n, i) / perm(m, q - i) for i in range(q + 1))
        )
    return np.sqrt(variances)


def elementary(x):
    """Mean product over subsets of size q for q = 0, ..., 6, by feature."""
    n, d = x.shape
    power = x.copy()
    polys = [np.ones(d)]
    sums = [None]
    for q in range(1, 7):
        sums.append(power.sum(axis=0))
        polys.append(sum((-1) ** (r - 1) * polys[q - r] * sums[r] for r in range(1, q + 1)) / q)
        if q < 6:
            power *= x
    return [a / comb(n, r) for r, a in enumerate(polys)]


def he_many(x, y, kind, shifts):
    """He et al. (4.2)-(4.3), two-sided normal tails and the extreme-value tail."""
    n, m, d = len(x), len(y), x.shape[1]
    scale = he_scale(n, m, d, kind)
    # Subtracting a common center leaves every difference unchanged.
    ex, ey = elementary(x - 1.0), elementary(y - 1.0)
    u = [
        sum(comb(q, i) * (-1) ** (q - i) * ex[i] * ey[q - i] for i in range(q + 1))
        for q in range(7)
    ]
    h = [np.ones_like(shifts)]
    cols = []
    for q in range(1, 7):
        h.append(h[-1] * shifts)
        cols.append(sum(comb(q, i) * (h[q - i] @ u[i]) for i in range(q + 1)))
    z = np.column_stack(cols) / scale
    w = (n * m / (n + m)) * np.max(np.abs(x.mean(0) - y.mean(0) + shifts), axis=1) ** 2
    w -= 2 * log(d) - log(log(d))
    p = np.minimum(erfc(np.abs(z) / sqrt(2)).min(1), -np.expm1(-np.exp(-w / 2) / sqrt(pi)))
    with np.errstate(divide="ignore"):
        return -np.expm1(7 * np.log1p(-p))


def wx_many(x, y, sx, sy, shifts):
    """Wang and Xu. Observed full-sample quadratic, signed adjacent half-differences."""
    k, l = len(x) // 2, len(y) // 2
    if min(k, l) < 2:
        raise ValueError("WX requires at least two pairs in each sample")
    dx = (x[1 : 2 * k : 2] - x[: 2 * k : 2]) * 0.5
    dy = (y[1 : 2 * l : 2] - y[: 2 * l : 2]) * 0.5
    h = np.vstack([dx, -dy])
    G = h @ h.T
    G[:k, :k] /= k * (k - 1)
    G[k:, k:] /= l * (l - 1)
    G[k:, :k] /= k * l
    G[:k, k:] /= k * l
    np.fill_diagonal(G, 0.0)
    e = np.concatenate((sx[:, : 2 * k : 2], sy[:, : 2 * l : 2]), axis=1).astype(float, copy=False)
    simulated = np.einsum("ij,ij->i", e @ G, e)
    obs = ((x.mean(0) - y.mean(0) + shifts) ** 2).sum(1)
    obs -= x.var(0, ddof=1).sum() / len(x) + y.var(0, ddof=1).sum() / len(y)
    return np.mean(simulated[:, None] >= obs, axis=0)


def wgz_many(x, y, B, rng, shifts):
    """GMax. Gaussian multipliers, group residuals and fixed Welch scale."""
    n, m = len(x), len(y)
    base = np.vstack(((x - x.mean(0)) / sqrt(n * (n - 1)), -(y - y.mean(0)) / sqrt(m * (m - 1))))
    scale = np.sqrt(np.einsum("ij,ij->j", base, base))
    scale[scale == 0] = np.inf
    base /= scale
    w = rng.standard_normal((B, n + m))
    z = w @ base
    vals = np.abs(z, out=z).max(axis=1)
    obs = np.abs((x.mean(0) - y.mean(0) + shifts) / scale).max(1)
    return np.mean(vals[:, None] >= obs, axis=0)


def _inputs(X, Y, B, kind, shifts):
    x, y, shifts = [np.asarray(z, dtype=float) for z in (X, Y, shifts)]
    if (
        x.ndim != 2
        or y.ndim != 2
        or x.shape[1] != y.shape[1]
        or not x.shape[1]
        or min(len(x), len(y)) < 2
        or shifts.ndim != 2
        or not len(shifts)
        or shifts.shape[1] != x.shape[1]
        or B < 1
        or kind not in ("2A", "2B", "2C", "2G")
        or not all(np.isfinite(a).all() for a in (x, y, shifts))
    ):
        raise ValueError("Invalid two-sample comparator inputs")
    return x, y, shifts


def xu_many(X, Y, B, kind, rng, shifts, *, cpu=False):
    """Permutation aSPU for the exchangeable null, parametric aSPU otherwise."""
    x, y, shifts = _inputs(X, Y, B, kind, shifts)
    rng = np.random.default_rng(rng.integers(0, 2**63))
    if kind in ("2A", "2B"):
        mask = permutation.allocations(rng, len(x), len(y), B)
        return np.array(
            [permutation.calibrate(permutation.scores(x + h, y, mask))[-1] for h in shifts]
        )
    from .unequal import parametric

    return parametric(x, y, B, rng, shifts, cpu=cpu)


def run_many(X, Y, sx, sy, kind, rng, shifts, skip_xu=False, *, cpu=False):
    """Return one dict of p-values per shift of X, sharing the random draws.

    sx and sy are B-by-sample-size matrices of independent Rademacher signs.
    'Max' denotes the external Gaussian maximum (GMax in Table 3).
    """
    B = len(sx)
    x, y, shifts = _inputs(X, Y, B, kind, shifts)
    if (
        sx.shape != (B, len(x))
        or sy.shape != (B, len(y))
        or not np.all((sx == 1) | (sx == -1))
        or not np.all((sy == 1) | (sy == -1))
    ):
        raise ValueError("Expected conformable Rademacher matrices")
    out = {"WX": wx_many(x, y, sx, sy, shifts)}
    if kind in ("2A", "2B"):
        out["He"] = he_many(x, y, kind, shifts)
    if not skip_xu:
        out["aSPU"] = xu_many(x, y, B, kind, rng, shifts, cpu=cpu)
    else:
        # Keep the Gaussian draw stream independent of whether aSPU is run here.
        rng.integers(0, 2**63)
    out["Max"] = wgz_many(x, y, B, rng, shifts)
    if not all(np.all((0 <= p) & (p <= 1)) for p in out.values()):
        raise ArithmeticError("Nonfinite or invalid comparator p-value")
    return [{k: float(a[i]) for k, a in out.items()} for i in range(len(shifts))]


def run(X, Y, sx, sy, kind, rng, skip_xu=False, *, cpu=False):
    return run_many(X, Y, sx, sy, kind, rng, [np.zeros(X.shape[1])], skip_xu, cpu=cpu)[0]
