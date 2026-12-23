"""Production GPU simulation for Section 5.3 Figure 3(b) (raising upper order Q under sparse contamination).

Model:
    One-sample known unit variance, independent coordinates:
        X_{ij} = theta_j / sqrt(n) + eps_{ij},
        eps_{ij} = 0.1 Z_{ij} + sqrt(99) I_{ij} S_{ij},
    with Z_{ij} ~ N(0,1), I_{ij} ~ Bernoulli(0.01), S_{ij} ~ Rademacher, mutually independent.
    Three scales: (n, d) in {(25, 10000), (50, 20000), (100, 40000)} (d = 400 n),
    with w = (7/8) (log d)^{2/3}, k = floor(sqrt(d) exp(-w)) = 2, a = 1.5 sqrt(w),
    and alternating signs theta_j = (-1)^{j-1} a for j = 1, ..., k.

Evaluates calibrated joint tests A_Q = {1, ..., Q, inf} for Q = 1, ..., 12 (plus standalone U_12 and Max)
in double precision (FP64), with B = 1,000 shared Rademacher draws, 2,000 null reps, and 1,000 alt reps.
"""

import json
import math
import os
import pathlib
import sys
import time

try:
    import torch as _torch
    os.environ.setdefault("NVRTC_DIR", str(pathlib.Path(_torch.__file__).resolve().parent / "lib"))
except ImportError:
    pass
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import one_engine
from common import gen, signs, tails, pjoint

B_DRAWS = 1000
NULL_REPS = 2000
ALT_REPS = 1000
Q_MAX = 12

SCALES = [
    (25, 10000),
    (50, 20000),
    (100, 40000),
]

RAW_Q12_FP64_SRC = r"""
extern "C" __global__ void study(
    const double *x, const signed char *s, const int *sh, const double *norms, double *out
) {
    int n = sh[0], d = sh[1];
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    double e[13] = {1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.};
    if (j < d) {
        const signed char *sb = s + (size_t)b * n;
        for (int i = 0; i < n; i++) {
            double w = (double)sb[i] * x[(size_t)i * d + j];
            #pragma unroll
            for (int r = 12; r > 0; r--) e[r] += w * e[r - 1];
        }
    }
    double mx = (j < d) ? fabs(e[1]) * norms[12] : 0.0;
    #pragma unroll
    for (int r = 1; r <= 12; r++) {
        double v = (j < d) ? e[r] * norms[r - 1] : 0.0;
        for (int k = 16; k > 0; k >>= 1) v += __shfl_down_sync(~0u, v, k);
        e[r] = v;
    }
    for (int k = 16; k > 0; k >>= 1) {
        double t = __shfl_down_sync(~0u, mx, k);
        mx = fmax(mx, t);
    }
    if ((threadIdx.x & 31) == 0) {
        int wb = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
        int nw = gridDim.x * (blockDim.x >> 5);
        double *dst = out + ((size_t)b * nw + wb) * 13;
        #pragma unroll
        for (int r = 0; r < 12; r++) dst[r] = e[r + 1];
        dst[12] = mx;
    }
}
"""


def raw_q12_fp64(x_np, s_np):
    n, d = x_np.shape
    B1 = s_np.shape[0] + 1
    s_all = np.ascontiguousarray(np.vstack([np.ones((1, n), dtype=np.int8), s_np]), dtype=np.int8)
    x_f64 = np.ascontiguousarray(x_np, dtype=np.float64)
    norms = np.array(
        [1.0 / math.sqrt(math.comb(n, q)) for q in range(1, Q_MAX + 1)] + [1.0 / math.sqrt(n)],
        dtype=np.float64,
    )
    block = 128
    gx = (d + block - 1) // block
    nw = gx * (block // 32)
    out = np.empty((B1, nw, Q_MAX + 1), dtype=np.float64)
    dev = one_engine._device()
    dev.run(
        dev.kernel(RAW_Q12_FP64_SRC),
        (gx, B1, 1),
        (block, 1, 1),
        [x_f64, s_all, np.array([n, d], np.int32), norms],
        out,
    )
    res = np.empty((B1, Q_MAX + 1), dtype=np.float64)
    res[:, :Q_MAX] = out[:, :, :Q_MAX].sum(axis=1)
    res[:, Q_MAX] = out[:, :, Q_MAX].max(axis=1)
    return res


def raw_q12_cpu_small(x_np, s_np):
    """Exact CPU reference for k <= 10 columns."""
    n, d = x_np.shape
    B1 = s_np.shape[0] + 1
    s_all = np.vstack([np.ones((1, n), dtype=np.float64), s_np.astype(np.float64)])
    norms = np.array(
        [1.0 / math.sqrt(math.comb(n, q)) for q in range(1, Q_MAX + 1)] + [1.0 / math.sqrt(n)],
        dtype=np.float64,
    )
    # w shape: (B1, n, d)
    w = s_all[:, :, None] * x_np[None, :, :]
    e = np.zeros((B1, Q_MAX + 1, d), dtype=np.float64)
    e[:, 0, :] = 1.0
    for i in range(n):
        wi = w[:, i, :]
        for r in range(min(i + 1, Q_MAX), 0, -1):
            e[:, r, :] += wi * e[:, r - 1, :]
    res = np.empty((B1, Q_MAX + 1), dtype=np.float64)
    for r in range(1, Q_MAX + 1):
        res[:, r - 1] = e[:, r, :].sum(axis=1) * norms[r - 1]
    res[:, Q_MAX] = np.max(np.abs(e[:, 1, :]), axis=1) * norms[Q_MAX]
    return res


def run_unit_check():
    rng = np.random.default_rng(2026)
    x = rng.standard_normal((25, 16))
    s = signs(rng, 20, 25)
    g = raw_q12_fp64(x, s)
    c = raw_q12_cpu_small(x, s)
    err = float(np.max(np.abs(g - c)))
    assert err < 1e-11, err
    print(f"Unit check PASSED (raw_q12_fp64 vs exact CPU, max abs err={err:.2e})", flush=True)


def sample_sparse_contam(rng, n, d):
    z = rng.standard_normal((n, d))
    imp = (rng.random((n, d)) < 0.01).astype(np.float64)
    sgn = 2.0 * rng.integers(0, 2, size=(n, d)) - 1.0
    return 0.1 * z + math.sqrt(99.0) * imp * sgn


def main():
    run_unit_check()
    cols = {f"A{Q}": list(range(Q)) + [Q_MAX] for Q in range(1, Q_MAX + 1)}
    cols["U12"] = [Q_MAX - 1]
    cols["Max"] = [Q_MAX]

    results = {"meta": {"B": B_DRAWS, "NULL_REPS": NULL_REPS, "ALT_REPS": ALT_REPS, "Q_MAX": Q_MAX, "precision": "FP64"}, "scales": {}}
    t_all = time.time()
    for n, d in SCALES:
        t0 = time.time()
        w = (7.0 / 8.0) * (math.log(d) ** (2.0 / 3.0))
        k = int(math.floor(math.sqrt(d) * math.exp(-w)))
        a = 1.5 * math.sqrt(w)
        shift_k = (((-1.0) ** np.arange(k)) * (a / math.sqrt(n)))[None, :]  # (1, k)

        acc_null = {m: 0 for m in cols}
        acc_alt = {m: 0 for m in cols}
        for r in range(NULL_REPS):
            rng = gen(71, 1, n, d, r)
            x = sample_sparse_contam(rng, n, d)
            s = signs(gen(72, 1, n, d, r), B_DRAWS, n)
            # Compute base on d - k unchanged columns on GPU, and k active columns on CPU (exact FP64!)
            base = raw_q12_fp64(x[:, k:], s)
            act0 = raw_q12_cpu_small(x[:, :k], s)
            sc0 = base.copy()
            sc0[:, :Q_MAX] += act0[:, :Q_MAX]
            sc0[:, Q_MAX] = np.maximum(base[:, Q_MAX], act0[:, Q_MAX])
            z0 = tails(sc0)
            for m, idx in cols.items():
                acc_null[m] += int(pjoint(z0[:, idx]) <= 0.05 + 1e-12)

            if r < ALT_REPS:
                act1 = raw_q12_cpu_small(x[:, :k] + shift_k, s)
                sc1 = base.copy()
                sc1[:, :Q_MAX] += act1[:, :Q_MAX]
                sc1[:, Q_MAX] = np.maximum(base[:, Q_MAX], act1[:, Q_MAX])
                z1 = tails(sc1)
                for m, idx in cols.items():
                    acc_alt[m] += int(pjoint(z1[:, idx]) <= 0.05 + 1e-12)

        key = f"{n}_{d}"
        rec = {
            "n": n,
            "d": d,
            "w": round(w, 4),
            "k": k,
            "a": round(a, 4),
            "size": {m: round(100.0 * acc_null[m] / NULL_REPS, 2) for m in cols},
            "power": {m: round(100.0 * acc_alt[m] / ALT_REPS, 2) for m in cols},
        }
        results["scales"][key] = rec
        print(
            f"\n(n={n}, d={d}, w={w:.3f}, k={k}, a={a:.3f}) finished in {time.time()-t0:.1f}s\n"
            f"  SIZE : " + " ".join(f"{m}={rec['size'][m]:5.2f}" for m in ["A2", "A4", "A6", "A8", "A10", "A12"]) + "\n"
            f"  POWER: " + " ".join(f"{m}={rec['power'][m]:5.2f}" for m in ["A2", "A4", "A6", "A8", "A10", "A12", "U12", "Max"]),
            flush=True,
        )

    out_path = HERE / "results_fig3b_growing.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nALL FIG 3(b) DONE in {time.time()-t_all:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
