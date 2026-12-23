"""Shared multiplier streams and upper-tail rank calibration, including ties."""

import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parent
SEED = 20261221
B = 1000
N0 = 2000
N1 = 1000


def gen(stream, key, n, d, r):
    return np.random.default_rng([SEED, stream, key, n, d, r])


def signs(rng, b, n):
    return 2 * rng.integers(0, 2, (b, n), dtype=np.int8) - 1


def tails(matrix, odd=True):
    """Transform signed odd scores after summing across all feature blocks."""
    z = matrix.copy()
    if odd:
        z[:, 0:-1:2] = np.abs(z[:, 0:-1:2])
    return z


def pjoint(x):
    """Fraction of bootstrap minima no larger than the observed minimum p-value.

    Input row zero holds the observed scores. The remaining B rows are aligned
    bootstrap draws. If h is the smallest observed count of weak exceedances,
    a draw qualifies when its upper rank is at most h in any coordinate.
    Strict exceedance of ascending order statistic B-h handles ties exactly.
    """
    if x.ndim != 2 or min(x.shape) < 1 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Expected a finite observed row and bootstrap rows")
    y = x[1:].T.copy()
    b = y.shape[1]
    h = int(np.min((y >= x[0, :, None]).sum(axis=1)))
    if h == b:
        return 1.0
    if h == 0:
        return 0.0
    cut = np.partition(y, b - 1 - h, axis=1)[:, b - 1 - h]
    return float((y > cut[:, None]).any(axis=0).mean())


def test(x, cols=None):
    if cols is not None:
        x = x[:, cols]
    return int(pjoint(x) <= 0.05)


def single(z, i):
    if not np.isfinite(z[:, i]).all():
        raise ValueError("A marginal score is nonfinite")
    return int(20 * np.count_nonzero(z[1:, i] >= z[0, i]) <= len(z) - 1)


def diag(z):
    """Compare three cutoffs on the identical seven scores and multiplier draws."""
    if z.ndim != 2 or z.shape[1] != 7:
        raise ValueError("The calibration comparison uses six finite orders plus the maximum")
    a = tails(z)
    b = len(z) - 1
    y = a[1:].T.copy()
    h = (y >= a[0, :, None]).sum(axis=1).min()
    s = np.sort(y)
    lower = 0
    upper = b // 20 + 1
    # Largest marginal exceedance allowance with at least 95% joint coverage.
    while upper > lower + 1:
        m = (lower + upper) // 2
        if (y > s[:, [-m - 1]]).any(axis=0).sum() <= b // 20:
            lower = m
        else:
            upper = m
    assert (h <= lower) == test(a)
    p = y[1] <= 0
    t = y[3] <= 0
    return dict(
        Joint=test(a),
        Sidak=int(h <= b * (1 - 0.95 ** (1 / 7))),
        Bonf=int(h * 140 <= b),
        u=1 - lower / b,
        box=float((p & t).mean()),
        product=float(p.mean() * t.mean()),
        observedBox=int(a[0, 1] <= 0 and a[0, 3] <= 0),
        obs2=int(a[0, 1] <= 0),
        obs4=int(a[0, 3] <= 0),
    )
