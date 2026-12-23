"""Pooled-variance permutation aSPU following highmean 3.0."""

import numpy as np


def allocations(rng, n, m, B):
    """First row is the observation. Each further row is a fresh random split."""
    first = np.arange(n + m) < n
    mask = np.empty((B + 1, n + m), dtype=bool)
    mask[0] = first
    rng.permuted(np.broadcast_to(first, mask[1:].shape), axis=1, out=mask[1:])
    return mask


def scores(x, y, mask):
    """Seven statistics per row. Compute pooled variances by within/between SS."""
    n, m = len(x), len(y)
    z = np.concatenate([x, y]).astype(np.float64, copy=False)
    if (
        min(n, m) < 2
        or mask.shape[1] != n + m
        or mask.dtype != bool
        or not np.all(mask.sum(1) == n)
        or not np.all(mask[0, :n])
    ):
        raise ValueError("Invalid two-sample allocation")
    z -= z.mean(0)
    ss = np.einsum("ij,ij->j", z, z)
    out = np.empty((len(mask), 7))
    tau = n * m / (n + m)
    for i in range(0, len(mask), 128):
        sl = slice(i, i + 128)
        diff = np.where(mask[sl], 1 / n, -1 / m) @ z
        square = diff * diff
        within = (ss - tau * square) / (n + m - 2)
        np.maximum(within, 1e-10, out=within)
        out[sl, 6] = (square / within).max(1)
        power = diff.copy()
        for j in range(6):
            if j:
                power *= diff
            out[sl, j] = power.sum(1)
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite SPU statistic")
    return out


def calibrate(ts):
    """highmean::aSPUperm, including its two rank conventions and tie rule."""
    B = len(ts) - 1
    perm = np.abs(ts[1:])
    marginal = (1 + (perm >= np.abs(ts[0])).sum(0)) / (B + 1)
    # rank() in R defaults to ascending midranks among ONLY the B permutations.
    midrank = np.empty_like(perm, dtype=np.float64)
    for j, col in enumerate(perm.T):
        ordered = np.sort(col)
        lo = np.searchsorted(ordered, col, side="left")
        hi = np.searchsorted(ordered, col, side="right")
        midrank[:, j] = (lo + 1 + hi) / 2
    internal = (B + 1 - midrank) / B
    adaptive = (1 + np.count_nonzero(internal.min(1) <= marginal.min())) / (B + 1)
    return np.append(marginal, adaptive)
