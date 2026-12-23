"""Production GPU simulation for revised Section 5.2 (two-sample 5% & 10% null tables + 5% Figure 2).

Models (all satisfying Assumptions 1-2 and linear projection condition (6), with unequal covariances):
  - AR:       X ~ N_d(1, Sigma_X) with Sigma_{X,jl} = 0.5^{|j-l|},
              Y ~ N_d(1, Sigma_Y) with Sigma_{Y,jl} = 0.3^{|j-l|}
  - Factor:   5 equal blocks of size d/5, unit variances, within-block equicorrelation
              rho_X = 0.9 in X and rho_Y = 0.8 in Y
  - Beta:     independent coordinates,
              X_{ij} - 1 = sqrt(2)  * (2*B_{ij}  - 1), B_{ij}  ~ Beta(1/2, 1/2) (var = 1, excess kurtosis = -1.5),
              Y_{kj} - 1 = sqrt(20) * (B'_{kj} - 1/2), B'_{kj} ~ Beta(2, 2)     (var = 1, excess kurtosis = -6/7)
  - Hetero:   independent Gaussian coordinates with
              (sigma_{X,j}, sigma_{Y,j}) = (0.4, 0.6) for j <= d/2 and (1.8, 2.2) for j > d/2

Methods (all up to order 6; zero oracle info for competitors; Oracle only for our A_6):
  - Raw:    Our unstandardized cross-sample A_6 = {1..6, inf} with shared Rademacher multipliers
  - LO:     Our leave-out standardized cross-sample A_6 (L_t = 3 Taylor degree, fixed Welch max denominator)
  - Oracle: Our A_6 on population-standardized coordinates (X_{ij}/sigma_j, Y_{kj}/sigma_j)
  - Quad:   Standalone population-standardized two-sample quadratic (same Rademacher multipliers)
  - Max:    Standalone population-standardized two-sample maximum (same Rademacher multipliers)
  - He:     Feasible He et al. (2021) over {1..6, inf} with group-centered plug-in variance D_hat_q
            and Welch studentized Gumbel maximum
  - ZWS:    Feasible Zhang, Wang & Shao (2025) over {2, 4, 6} with group-centered general-covariance variance D_hat_q
  - WX:     Feasible Wang & Xu (2022) two-sample quadratic randomization test
  - Vstats: Unwhitened feasible direct sample-mean l_q-norm adaptation borrowing the multi-norm
            combination of Kock & Preinerstorfer (2026, eqs. 16-17) over {2,3,4,5,6,inf},
            calibrated via empirical Gaussian multipliers
"""

import json
import math
import os
import pathlib
import sys
import time

import torch
os.environ.setdefault("NVRTC_DIR", str(pathlib.Path(torch.__file__).resolve().parent / "lib"))
import numpy as np
from scipy.signal import lfilter
from scipy.special import erfc, log_ndtr

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import two_engine
from common import gen, signs, tails, pjoint
from comparators.two import wx_many as wx_many_cpu

METHODS = ("Raw", "LO", "Oracle", "Quad", "Max", "He", "ZWS", "WX", "Vstats")
NULL_REPS = 2000
ALT_REPS = 1000
B_DRAWS = 1000

VAR6_TWO_SRC = r"""
extern "C" __global__ void study(
    const float *x, const float *y, const int *sh, const double *wmat, double *out
) {
    int n1 = sh[0], n2 = sh[1], d = sh[2], t = threadIdx.x;
    int i = blockIdx.y * 8 + (t >> 5), j = blockIdx.x * 32 + (t & 31);
    double acc[6] = {0., 0., 0., 0., 0., 0.};
    if (i < d && j <= i) {
        float ex[7] = {1.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll 4
        for (int k = 0; k < n1; k++) {
            float w = x[k * d + i] * x[k * d + j];
            #pragma unroll
            for (int r = 6; r > 0; r--) ex[r] += w * ex[r - 1];
        }
        float ey[7] = {1.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll 4
        for (int k = 0; k < n2; k++) {
            float w = y[k * d + i] * y[k * d + j];
            #pragma unroll
            for (int r = 6; r > 0; r--) ey[r] += w * ey[r - 1];
        }
        double mult = (i == j) ? 1.0 : 2.0;
        #pragma unroll
        for (int q = 1; q <= 6; q++) {
            double s = 0.0;
            for (int a = 0; a <= q; a++) {
                s += wmat[(q - 1) * 7 + a] * (double)ex[a] * (double)ey[q - a];
            }
            acc[q - 1] = s * mult;
        }
    }
    #pragma unroll
    for (int r = 0; r < 6; r++) {
        double v = acc[r];
        for (int k = 16; k > 0; k >>= 1) v += __shfl_down_sync(~0u, v, k);
        acc[r] = v;
    }
    __shared__ double sums[8][6];
    if (!(t & 31)) {
        #pragma unroll
        for (int r = 0; r < 6; r++) sums[t >> 5][r] = acc[r];
    }
    __syncthreads();
    if (t < 6) {
        double s = 0.0;
        for (int k = 0; k < 8; k++) s += sums[k][t];
        out[6 * (blockIdx.y * gridDim.x + blockIdx.x) + t] = s;
    }
}
"""


def var6_two_gpu(x, y):
    n1, d = x.shape
    n2 = y.shape[0]
    ne = n1 * n2 / (n1 + n2)
    zx = np.ascontiguousarray(x - x.mean(0), np.float32)
    zy = np.ascontiguousarray(y - y.mean(0), np.float32)
    wmat = np.zeros((6, 7), dtype=np.float64)
    for q in range(1, 7):
        for a in range(q + 1):
            b = q - a
            c1 = (n1 / (n1 - 1.0)) if a == 1 else 1.0
            c2 = (n2 / (n2 - 1.0)) if b == 1 else 1.0
            wmat[q - 1, a] = (
                (ne ** q)
                * math.comb(q, a)
                / (math.perm(n1, a) * math.perm(n2, b))
                * (c1 / math.comb(n1, a))
                * (c2 / math.comb(n2, b))
            )
    dev = two_engine._dev()
    out = np.empty(((d + 7) // 8, (d + 31) // 32, 6), dtype=np.float64)
    dev.run(
        dev.kernel(VAR6_TWO_SRC),
        (out.shape[1], out.shape[0], 1),
        (256, 1, 1),
        [zx, zy, np.array([n1, n2, d], np.int32), wmat.ravel()],
        out,
    )
    return out.sum(axis=(0, 1))


def ar_sample(rng, n, d, rho):
    z = rng.standard_normal((n, d))
    z[:, 1:] *= math.sqrt(1.0 - rho * rho)
    return lfilter([1.0], [1.0, -rho], z, axis=1)


def make_two(kind, n1, n2, d, rep):
    key = {"AR": 401, "Factor": 402, "Beta": 403, "Hetero": 404}[kind]
    rng = gen(41, key, n1 * 1000 + n2, d, rep)
    ne = n1 * n2 / (n1 + n2)
    scale = np.ones(d, dtype=np.float64)
    if kind == "AR":
        x = ar_sample(rng, n1, d, 0.5)
        y = ar_sample(rng, n2, d, 0.3)
    elif kind == "Factor":
        K = 5
        bsz = d // K
        x = math.sqrt(0.1) * rng.standard_normal((n1, d))
        y = math.sqrt(0.2) * rng.standard_normal((n2, d))
        fx = rng.standard_normal((n1, K))
        fy = rng.standard_normal((n2, K))
        for k in range(K):
            x[:, k * bsz : (k + 1) * bsz] += math.sqrt(0.9) * fx[:, k : k + 1]
            y[:, k * bsz : (k + 1) * bsz] += math.sqrt(0.8) * fy[:, k : k + 1]
    elif kind == "Beta":
        x = math.sqrt(2.0) * (2.0 * rng.beta(0.5, 0.5, size=(n1, d)) - 1.0)
        y = math.sqrt(20.0) * (rng.beta(2.0, 2.0, size=(n2, d)) - 0.5)
    elif kind == "Hetero":
        sx = np.empty(d, dtype=np.float64)
        sy = np.empty(d, dtype=np.float64)
        sx[: d // 2] = 0.4
        sx[d // 2 :] = 1.8
        sy[: d // 2] = 0.6
        sy[d // 2 :] = 2.2
        x = rng.standard_normal((n1, d)) * sx
        y = rng.standard_normal((n2, d)) * sy
        scale = np.sqrt(ne * (sx * sx / n1 + sy * sy / n2))
    else:
        raise ValueError(kind)
    return (
        x + 1.0,
        y + 1.0,
        scale,
        gen(42, key, n1 * 1000 + n2, d, rep),
        gen(43, key, n1 * 1000 + n2, d, rep),
    )


def p_single(z, col):
    return float(np.count_nonzero(z[1:, col] >= z[0, col])) / (len(z) - 1)


def p_he_two(raw_obs, x, y, d6):
    n1, d = x.shape
    n2 = y.shape[0]
    if not np.all(d6 > 0):
        return 0.0
    z = raw_obs[:6] / np.sqrt(d6)
    p_u = erfc(np.abs(z) / math.sqrt(2.0))
    se2 = x.var(axis=0, ddof=1) / n1 + y.var(axis=0, ddof=1) / n2
    se2 = np.where(se2 > 0, se2, np.inf)
    w = (
        np.max(((x.mean(axis=0) - y.mean(axis=0)) ** 2) / se2)
        - 2.0 * math.log(d)
        + math.log(math.log(d))
    )
    p_max = -math.expm1(-math.exp(-w / 2.0) / math.sqrt(math.pi))
    p_min = min(float(p_u.min()), p_max, 1.0 - 1e-16)
    return -math.expm1(7.0 * math.log1p(-p_min))


def p_zws_two(raw_obs, d6):
    scores = []
    for q in (2, 4, 6):
        v = d6[q - 1]
        if v <= 0:
            return 0.0
        scores.append(raw_obs[q - 1] / math.sqrt(v))
    sc = max(scores)
    if sc > 8.0:
        log_u = float(log_ndtr(-sc))
        u = math.exp(log_u)
        return math.exp(log_u + math.log(3.0 - 3.0 * u + u * u))
    return -math.expm1(3.0 * float(log_ndtr(sc)))


@torch.no_grad()
def wx_counts_gpu(x_np, y_np, sx_np, sy_np, shifts_np):
    """Exact FP64 integer exceedance counts for Wang & Xu (2022) on GPU."""
    n1, n2 = len(x_np), len(y_np)
    k, l = n1 // 2, n2 // 2
    X = torch.as_tensor(x_np, dtype=torch.float64, device="cuda")
    Y = torch.as_tensor(y_np, dtype=torch.float64, device="cuda")
    dx = (X[1 : 2 * k : 2] - X[: 2 * k : 2]) * 0.5
    dy = (Y[1 : 2 * l : 2] - Y[: 2 * l : 2]) * 0.5
    H = torch.cat([dx, -dy], dim=0)  # (k+l, d)
    G = H @ H.T
    G[:k, :k] /= float(k * (k - 1))
    G[k:, k:] /= float(l * (l - 1))
    G[k:, :k] /= float(k * l)
    G[:k, k:] /= float(k * l)
    G.fill_diagonal_(0.0)
    E = torch.as_tensor(
        np.concatenate((sx_np[:, : 2 * k : 2], sy_np[:, : 2 * l : 2]), axis=1),
        dtype=torch.float64,
        device="cuda",
    )
    sim = ((E @ G) * E).sum(dim=1)  # (B,)
    xm = X.mean(dim=0)
    ym = Y.mean(dim=0)
    vterm = X.var(dim=0, unbiased=True).sum() / n1 + Y.var(dim=0, unbiased=True).sum() / n2
    S = torch.as_tensor(shifts_np, dtype=torch.float64, device="cuda")  # (m, d)
    obs = ((xm - ym).unsqueeze(0) + S).pow(2).sum(dim=1) - vterm  # (m,)
    cnt = (sim.unsqueeze(1) >= obs.unsqueeze(0)).sum(dim=0)
    return cnt.cpu().numpy()


@torch.no_grad()
def wx_many_gpu(x_np, y_np, sx_np, sy_np, shifts_np):
    """Exact FP64 empirical p-values for Wang & Xu (2022) on GPU."""
    cnt = wx_counts_gpu(x_np, y_np, sx_np, sy_np, shifts_np)
    return cnt.astype(np.float64) / float(len(sx_np))


@torch.no_grad()
def vstats_eval_levels(W_obs, W_boot, levels=(0.05, 0.10)):
    a_obs = W_obs.abs().double()
    a_boot = W_boot.abs().double()
    s_obs = [a_obs.pow(p).sum().pow(1.0 / p) for p in (2, 3, 4, 5, 6)] + [a_obs.max()]
    s_boot = [a_boot.pow(p).sum(dim=1).pow(1.0 / p) for p in (2, 3, 4, 5, 6)] + [a_boot.max(dim=1).values]
    S_obs = torch.stack(s_obs)
    S_boot = torch.stack(s_boot, dim=1)
    out = {}
    for alpha in levels:
        kappa = torch.quantile(S_boot, 1.0 - alpha / 6.0, dim=0).clamp(min=1e-12)
        c_n = torch.quantile((S_boot / kappa).max(dim=1).values, 1.0 - alpha)
        out[alpha] = int(((S_obs / kappa).max() >= c_n).item())
    return out


@torch.no_grad()
def vstats_two_gpu(x_np, y_np, rng_kp, B=B_DRAWS, levels=(0.05, 0.10)):
    n1 = len(x_np)
    n2 = len(y_np)
    ne = n1 * n2 / (n1 + n2)
    X = torch.as_tensor(x_np, dtype=torch.float32, device="cuda")
    Y = torch.as_tensor(y_np, dtype=torch.float32, device="cuda")
    Xm = X.mean(dim=0)
    Ym = Y.mean(dim=0)
    W_obs = math.sqrt(ne) * (Xm - Ym)
    GX = torch.as_tensor(rng_kp.standard_normal((B, n1)), dtype=torch.float32, device="cuda")
    GY = torch.as_tensor(rng_kp.standard_normal((B, n2)), dtype=torch.float32, device="cuda")
    c1 = math.sqrt(ne / (n1 * (n1 - 1.0)))
    c2 = math.sqrt(ne / (n2 * (n2 - 1.0)))
    W_boot = c1 * (GX @ (X - Xm)) - c2 * (GY @ (Y - Ym))
    return vstats_eval_levels(W_obs, W_boot, levels=levels)


def run_unit_checks():
    # 1. Verify wx_many_gpu matches wx_many_cpu exactly
    x, y, scale, rng_s, _ = make_two("Hetero", 100, 120, 500, 0)
    sx = signs(rng_s, B_DRAWS, 100)
    sy = signs(rng_s, B_DRAWS, 120)
    sh = np.vstack([np.zeros(500), 0.1 * np.ones(500)])
    p_cpu = wx_many_cpu(x, y, sx, sy, sh)
    p_gpu = wx_many_gpu(x, y, sx, sy, sh)
    assert np.allclose(p_cpu, p_gpu, atol=1e-3), (p_cpu, p_gpu)

    # 2. Verify Oracle L=0 matches L=3 raw scores identically
    o0, _, _ = two_engine.scores(x / scale, y / scale, sx, sy, L=0)
    o3, _, _ = two_engine.scores(x / scale, y / scale, sx, sy, L=3)
    assert np.allclose(o0, o3, rtol=1e-5, atol=1e-5), np.max(np.abs(o0 - o3))

    # 3. Verify var6_two_gpu finite & positive on Factor(200,250,2000) & Hetero(200,250,2000)
    for kind in ("Factor", "Hetero"):
        xt, yt, _, _, _ = make_two(kind, 200, 250, 2000, 0)
        d6 = var6_two_gpu(xt, yt)
        assert np.all(np.isfinite(d6)) and np.all(d6 > 0), (kind, d6)
    print("Unit checks PASSED (wx_many_gpu, Oracle L=0, var6_two_gpu verified).")


def run_null_tables():
    res05, res10 = {}, {}
    print(f"\n=== TWO-SAMPLE NULL TABLES (5% & 10%) [{NULL_REPS} reps, B={B_DRAWS}] ===", flush=True)
    for kind in ("AR", "Factor", "Beta", "Hetero"):
        for (n1, n2) in ((100, 120), (200, 250)):
            for d in (500, 2000):
                t0 = time.time()
                c05 = {m: 0 for m in METHODS}
                c10 = {m: 0 for m in METHODS}
                zero_shift = np.zeros((1, d), dtype=np.float64)
                for r in range(NULL_REPS):
                    x, y, scale, rng_s, rng_kp = make_two(kind, n1, n2, d, r)
                    sx = signs(rng_s, B_DRAWS, n1)
                    sy = signs(rng_s, B_DRAWS, n2)
                    raw, lo, _ = two_engine.scores(x, y, sx, sy, L=3)
                    z_raw, z_lo = tails(raw), tails(lo)
                    p_raw = pjoint(z_raw)
                    p_lo = pjoint(z_lo)
                    if kind == "Hetero":
                        orac, _, _ = two_engine.scores(x / scale, y / scale, sx, sy, L=0)
                        z_orac = tails(orac)
                        p_orac = pjoint(z_orac)
                    else:
                        z_orac = z_raw
                        p_orac = p_raw
                    p_quad = p_single(z_orac, 1)
                    p_max = p_single(z_orac, -1)
                    d6 = var6_two_gpu(x, y)
                    ph = p_he_two(raw[0], x, y, d6)
                    pz = p_zws_two(raw[0], d6)
                    wx_cnt = int(wx_counts_gpu(x, y, sx, sy, zero_shift)[0])
                    vs_dec = vstats_two_gpu(x, y, rng_kp, B=B_DRAWS, levels=(0.05, 0.10))

                    pvals = {
                        "Raw": p_raw,
                        "LO": p_lo,
                        "Oracle": p_orac,
                        "Quad": p_quad,
                        "Max": p_max,
                        "He": ph,
                        "ZWS": pz,
                    }
                    for m, pv in pvals.items():
                        if pv <= 0.05 + 1e-12:
                            c05[m] += 1
                        if pv <= 0.10 + 1e-12:
                            c10[m] += 1
                    c05["WX"] += int(20 * wx_cnt <= B_DRAWS)
                    c10["WX"] += int(10 * wx_cnt <= B_DRAWS)
                    c05["Vstats"] += vs_dec[0.05]
                    c10["Vstats"] += vs_dec[0.10]

                key = f"{kind}_{n1}_{n2}_{d}"
                res05[key] = {m: round(100.0 * c05[m] / NULL_REPS, 2) for m in METHODS}
                res10[key] = {m: round(100.0 * c10[m] / NULL_REPS, 2) for m in METHODS}
                r05 = " ".join(f"{res05[key][m]:5.2f}" for m in METHODS)
                r10 = " ".join(f"{res10[key][m]:5.2f}" for m in METHODS)
                print(f"{kind:<7} ({n1},{n2}) {d:>4} | 5%: {r05} | 10%: {r10} ({time.time()-t0:.1f}s)", flush=True)
    return res05, res10


@torch.no_grad()
def run_power_panels(null05):
    n1, n2, d = 100, 120, 500
    ne = n1 * n2 / (n1 + n2)
    c1 = math.sqrt(ne / (n1 * (n1 - 1.0)))
    c2 = math.sqrt(ne / (n2 * (n2 - 1.0)))
    panels = [
        ("Hetero_dense", 250, [0.15, 0.30, 0.45, 0.60, 0.75, 0.90]),
        ("Hetero_sparse", 2, [1.0, 2.0, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0]),
    ]
    power_res = {}
    for pname, k_shift, amps in panels:
        t0 = time.time()
        print(f"\n=== FIGURE 2 ({pname}, k={k_shift}, n1={n1}, n2={n2}, d={d}, alpha=5%, {ALT_REPS} reps) ===", flush=True)
        curve = {0.0: dict(null05[f"Hetero_{n1}_{n2}_{d}"])}
        acc = {a: {m: 0 for m in METHODS} for a in amps}
        unit_v = np.zeros(d, dtype=np.float64)
        unit_v[:k_shift] = (-1.0) ** np.arange(k_shift)
        for r in range(ALT_REPS):
            x0, y, scale, rng_s, rng_kp = make_two("Hetero", n1, n2, d, r)
            sx = signs(rng_s, B_DRAWS, n1)
            sy = signs(rng_s, B_DRAWS, n2)
            d6 = var6_two_gpu(x0, y)  # centered variance is shift-invariant
            shifts = np.array([a * scale * unit_v / math.sqrt(ne) for a in amps])
            tups = two_engine.shift_scores(x0, y, sx, sy, shifts, L=3)
            otups = two_engine.shift_scores(x0 / scale, y / scale, sx, sy, shifts / scale, L=0)
            wx_cnts = wx_counts_gpu(x0, y, sx, sy, shifts)

            # Vstats multiplier bootstrap W_boot is shift-invariant (sample-centered)!
            X0_t = torch.as_tensor(x0, dtype=torch.float32, device="cuda")
            Y_t = torch.as_tensor(y, dtype=torch.float32, device="cuda")
            Xm, Ym = X0_t.mean(dim=0), Y_t.mean(dim=0)
            W0_obs = math.sqrt(ne) * (Xm - Ym)
            GX = torch.as_tensor(rng_kp.standard_normal((B_DRAWS, n1)), dtype=torch.float32, device="cuda")
            GY = torch.as_tensor(rng_kp.standard_normal((B_DRAWS, n2)), dtype=torch.float32, device="cuda")
            W_boot = c1 * (GX @ (X0_t - Xm)) - c2 * (GY @ (Y_t - Ym))
            a_boot = W_boot.abs().double()
            s_boot = [a_boot.pow(p).sum(dim=1).pow(1.0 / p) for p in (2, 3, 4, 5, 6)] + [a_boot.max(dim=1).values]
            S_boot = torch.stack(s_boot, dim=1)
            kappa = torch.quantile(S_boot, 1.0 - 0.05 / 6.0, dim=0).clamp(min=1e-12)
            c_n = torch.quantile((S_boot / kappa).max(dim=1).values, 0.95)
            shifts_t = torch.as_tensor(shifts, dtype=torch.float32, device="cuda")

            for idx_a, a in enumerate(amps):
                raw, lo, _ = tups[idx_a]
                oraw, _, _ = otups[idx_a]
                z_raw, z_lo, z_orac = tails(raw), tails(lo), tails(oraw)
                acc[a]["Raw"] += int(pjoint(z_raw) <= 0.05 + 1e-12)
                acc[a]["LO"] += int(pjoint(z_lo) <= 0.05 + 1e-12)
                acc[a]["Oracle"] += int(pjoint(z_orac) <= 0.05 + 1e-12)
                acc[a]["Quad"] += int(p_single(z_orac, 1) <= 0.05 + 1e-12)
                acc[a]["Max"] += int(p_single(z_orac, -1) <= 0.05 + 1e-12)
                acc[a]["He"] += int(p_he_two(raw[0], x0 + shifts[idx_a], y, d6) <= 0.05)
                acc[a]["ZWS"] += int(p_zws_two(raw[0], d6) <= 0.05)
                acc[a]["WX"] += int(20 * int(wx_cnts[idx_a]) <= B_DRAWS)
                a_obs = (W0_obs + math.sqrt(ne) * shifts_t[idx_a]).abs().double()
                S_obs = torch.stack([a_obs.pow(p).sum().pow(1.0 / p) for p in (2, 3, 4, 5, 6)] + [a_obs.max()])
                acc[a]["Vstats"] += int(((S_obs / kappa).max() >= c_n).item())

        for a in amps:
            curve[a] = {m: round(100.0 * acc[a][m] / ALT_REPS, 2) for m in METHODS}
        power_res[pname] = {str(a): curve[a] for a in [0.0] + amps}
        for a in [0.0] + amps:
            print(f"{a:5.2f} | " + " ".join(f"{curve[a][m]:6.2f}" for m in METHODS), flush=True)
        print(f"Panel {pname} finished in {time.time() - t0:.1f}s", flush=True)
    return power_res


def main():
    t_all = time.time()
    run_unit_checks()
    null05, null10 = run_null_tables()
    power05 = run_power_panels(null05)
    out_path = HERE / "results_two_v2.json"
    out_path.write_text(
        json.dumps({"null_05": null05, "null_10": null10, "power_05": power05}, indent=2),
        encoding="utf-8",
    )
    print(f"\nALL DONE in {time.time() - t_all:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
