"""Two-sample CPU reference comparator (Wang & Xu, 2022) used to cross-check the GPU implementation."""

import numpy as np


def wx_many(x, y, sx, sy, shifts):
    """Wang and Xu (2022): observed full-sample quadratic with signed adjacent half-differences."""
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
