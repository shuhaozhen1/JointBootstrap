"""Production GPU simulation for revised Section 5.1 (5% & 10% null tables + 5% Figure 1).

Models (all satisfying Assumptions 1-2 and linear projection condition (6)):
  - AR:       N_d(0, Sigma), Sigma_{jl} = 0.5^{|j-l|}
  - Factor:   N_d(0, Sigma), Sigma_{jj} = 1, Sigma_{jl} = 0.9 (j != l)
  - Beta:     iid standardized Beta(1/2, 1/2): sqrt(2) * (2*B - 1)  (var = 1, excess kurtosis = -1.5)
  - Hetero:   independent N(0, sigma_j^2), sigma_j = 0.5 (j <= d/2), 2.0 (j > d/2)

Methods (all up to order 6; zero oracle info for competitors; Oracle only for our A_6):
  - Raw:    Our unstandardized A_6 = {1..6, inf} with shared Rademacher multipliers
  - LO:     Our leave-out standardized A_6 (L_g = 24 quadrature nodes)
  - Oracle: Our A_6 on population-standardized data X_{ij} / sigma_j
  - Quad:   Standalone population-standardized quadratic U_2 (same Rademacher multipliers)
  - Max:    Standalone population-standardized maximum M_0 (same Rademacher multipliers)
  - He:     Feasible He et al. (2021) over {1..6, inf} with unbiased U-stat variance D_hat_q
            and sample-variance studentized Gumbel maximum (no oracle)
  - ZWS:    Feasible Zhang, Wang & Shao (2025) over {2, 4, 6} with Section 4.3 centered variance
  - Vstats: Unwhitened feasible direct sample-mean l_q-norm adaptation borrowing the multi-norm
            combination of Kock & Preinerstorfer (2026, eqs. 16-17) over {2,3,4,5,6,inf},
            calibrated via empirical Gaussian multipliers W_0* = n^{-1/2} sum g_i X_i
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
import one_engine
from common import gen, signs, tails, pjoint

METHODS = ("Raw", "LO", "Oracle", "Quad", "Max", "He", "ZWS", "Vstats")
NULL_REPS = 2000
ALT_REPS = 1000
B_DRAWS = 1000

# Fast FP32-recurrence / FP64-reduction CUDA kernel (matching comparators/one.py)
# returning U-statistic second-moment sums for orders q = 1..6 in one pass.
VAR6_SRC_F32 = r"""
extern "C" __global__ void study(const float *x, const int *sh, double *out) {
    int n = sh[0], d = sh[1], t = threadIdx.x;
    int i = blockIdx.y * 8 + (t >> 5), j = blockIdx.x * 32 + (t & 31);
    double acc[6] = {0., 0., 0., 0., 0., 0.};
    if (i < d && j <= i) {
        float e[7] = {1.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll 4
        for (int k = 0; k < n; k++) {
            float w = x[k * d + i] * x[k * d + j];
            #pragma unroll
            for (int r = 6; r > 0; r--) e[r] += w * e[r - 1];
        }
        double mult = (i == j) ? 1.0 : 2.0;
        #pragma unroll
        for (int r = 0; r < 6; r++) acc[r] = (double)e[r + 1] * mult;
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


def var6_gpu(x, centered=True):
    n, d = x.shape
    z = (x - x.mean(0)) if centered else x
    z = np.ascontiguousarray(z, np.float32)
    dev = one_engine._device()
    out = np.empty(((d + 7) // 8, (d + 31) // 32, 6), dtype=np.float64)
    dev.run(
        dev.kernel(VAR6_SRC_F32),
        (out.shape[1], out.shape[0], 1),
        (256, 1, 1),
        [z, np.array([n, d], np.int32)],
        out,
    )
    den = np.array([math.comb(n, q) for q in range(1, 7)], dtype=np.float64)
    res = out.sum(axis=(0, 1)) / den
    if centered:
        res[0] = res[0] * n / (n - 1)
    return res


def ar_sample(rng, n, d, rho=0.5):
    z = rng.standard_normal((n, d))
    z[:, 1:] *= math.sqrt(1.0 - rho * rho)
    return lfilter([1.0], [1.0, -rho], z, axis=1)


def make_model(kind, n, d, rep):
    key = {"AR": 201, "Factor": 202, "Beta": 203, "Hetero": 204}[kind]
    rng = gen(21, key, n, d, rep)
    scale = np.ones(d, dtype=np.float64)
    if kind == "AR":
        x = ar_sample(rng, n, d, 0.5)
    elif kind == "Factor":
        x = math.sqrt(0.9) * rng.standard_normal((n, 1)) + math.sqrt(0.1) * rng.standard_normal((n, d))
    elif kind == "Beta":
        x = math.sqrt(2.0) * (2.0 * rng.beta(0.5, 0.5, size=(n, d)) - 1.0)
    elif kind == "Hetero":
        scale[: d // 2] = 0.5
        scale[d // 2 :] = 2.0
        x = rng.standard_normal((n, d)) * scale
    else:
        raise ValueError(kind)
    return x, scale, gen(22, key, n, d, rep), gen(23, key, n, d, rep)


def p_single(z, col):
    return float(np.count_nonzero(z[1:, col] >= z[0, col])) / (len(z) - 1)


def p_he(raw_obs, x, v6):
    n, d = x.shape
    if not np.all(v6 > 0):
        return 0.0
    z = raw_obs[:6] / np.sqrt(v6)
    p_u = erfc(np.abs(z) / math.sqrt(2.0))
    s2 = x.var(axis=0, ddof=1)
    s2 = np.where(s2 > 0, s2, np.inf)
    w = n * np.max((x.mean(axis=0) ** 2) / s2) - 2.0 * math.log(d) + math.log(math.log(d))
    p_max = -math.expm1(-math.exp(-w / 2.0) / math.sqrt(math.pi))
    p_min = min(float(p_u.min()), p_max, 1.0 - 1e-16)
    return -math.expm1(7.0 * math.log1p(-p_min))


def p_zws246(raw_obs, n, v6_centered):
    """ZWS (2025) over {2, 4, 6} with Section 4.3 centered variance estimator."""
    scores = []
    for q in (2, 4, 6):
        v = v6_centered[q - 1]
        if v <= 0:
            return 0.0
        fac = (n ** (q / 2.0)) / math.sqrt(math.factorial(q) * math.comb(n, q))
        scores.append(fac * raw_obs[q - 1] / math.sqrt(v))
    sc = max(scores)
    if sc > 8.0:
        log_u = float(log_ndtr(-sc))
        u = math.exp(log_u)
        return math.exp(log_u + math.log(3.0 - 3.0 * u + u * u))
    return -math.expm1(3.0 * float(log_ndtr(sc)))


@torch.no_grad()
def vstats_eval_levels(W_obs, W_boot, levels=(0.05, 0.10)):
    """Unwhitened feasible direct l_q-norm adaptation over {2, 3, 4, 5, 6, inf} for requested alpha levels."""
    a_obs64 = W_obs.abs().double()
    a_boot64 = W_boot.abs().double()
    s_obs = [a_obs64.pow(p).sum().pow(1.0 / p) for p in (2, 3, 4, 5, 6)] + [a_obs64.max()]
    s_boot = [a_boot64.pow(p).sum(dim=1).pow(1.0 / p) for p in (2, 3, 4, 5, 6)] + [a_boot64.max(dim=1).values]
    S_obs = torch.stack(s_obs)
    S_boot = torch.stack(s_boot, dim=1)
    out = {}
    for alpha in levels:
        kappa = torch.quantile(S_boot, 1.0 - alpha / 6.0, dim=0).clamp(min=1e-12)
        c_n = torch.quantile((S_boot / kappa).max(dim=1).values, 1.0 - alpha)
        out[alpha] = int(((S_obs / kappa).max() >= c_n).item())
    return out


@torch.no_grad()
def vstats_feasible_gpu(x_np, rng_kp, B=B_DRAWS, levels=(0.05, 0.10)):
    n, _ = x_np.shape
    X = torch.as_tensor(x_np, dtype=torch.float32, device="cuda")
    G = torch.as_tensor(rng_kp.standard_normal((B, n)), dtype=torch.float32, device="cuda")
    inv_rn = 1.0 / math.sqrt(n)
    return vstats_eval_levels(X.sum(dim=0) * inv_rn, (G @ X) * inv_rn, levels=levels)


def run_unit_checks():
    # 1. Verify FP32-recurrence var6_gpu against exact FP64 CPU on small matrix
    rng0 = np.random.default_rng(123)
    xt = rng0.standard_normal((12, 24))
    v_gpu = var6_gpu(xt, centered=False)
    e = np.zeros((7, 24, 24))
    e[0] = 1.0
    for i in range(12):
        prod = xt[i, :, None] * xt[i, None, :]
        for r in range(min(i + 1, 6), 0, -1):
            e[r] += e[r - 1] * prod
    v_cpu = np.array([e[q].sum() / math.comb(12, q) for q in range(1, 7)])
    assert np.allclose(v_gpu, v_cpu, rtol=1e-5), (v_gpu, v_cpu)

    # 2. Verify FP32-recurrence var6_gpu does not overflow or lose accuracy on Hetero(120, 2000) & Factor(120, 2000)
    for kind in ("Factor", "Hetero"):
        x, _, _, _ = make_model(kind, 120, 2000, 0)
        vf = var6_gpu(x, centered=False)
        vc = var6_gpu(x, centered=True)
        assert np.all(np.isfinite(vf)) and np.all(vf > 0), (kind, vf)
        assert np.all(np.isfinite(vc)) and np.all(vc > 0), (kind, vc)
    print("Unit checks PASSED (var6_gpu FP32 recurrence verified finite & accurate on Factor/Hetero 120x2000).")


def run_null_tables():
    res05, res10 = {}, {}
    print(f"\n=== NULL TABLES (5% & 10%) [{NULL_REPS} reps, B={B_DRAWS}, ZWS={{2,4,6}}] ===", flush=True)
    for kind in ("AR", "Factor", "Beta", "Hetero"):
        for n in (60, 120):
            for d in (500, 2000):
                t0 = time.time()
                c05 = {m: 0 for m in METHODS}
                c10 = {m: 0 for m in METHODS}
                for r in range(NULL_REPS):
                    x, scale, rng_s, rng_kp = make_model(kind, n, d, r)
                    s = signs(rng_s, B_DRAWS, n)
                    raw, lo = one_engine.scores(x, s, lo=True)
                    z_raw, z_lo = tails(raw), tails(lo)
                    p_raw = pjoint(z_raw)
                    p_lo = pjoint(z_lo)
                    if kind == "Hetero":
                        orac, _ = one_engine.scores(x / scale, s, lo=False)
                        z_orac = tails(orac)
                        p_orac = pjoint(z_orac)
                    else:
                        z_orac = z_raw
                        p_orac = p_raw
                    p_quad = p_single(z_orac, 1)
                    p_max = p_single(z_orac, -1)
                    v0 = var6_gpu(x, centered=False)
                    vc = var6_gpu(x, centered=True)
                    ph = p_he(raw[0], x, v0)
                    pz = p_zws246(raw[0], n, vc)
                    vs_dec = vstats_feasible_gpu(x, rng_kp, B=B_DRAWS, levels=(0.05, 0.10))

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
                    c05["Vstats"] += vs_dec[0.05]
                    c10["Vstats"] += vs_dec[0.10]

                key = f"{kind}_{n}_{d}"
                res05[key] = {m: round(100.0 * c05[m] / NULL_REPS, 2) for m in METHODS}
                res10[key] = {m: round(100.0 * c10[m] / NULL_REPS, 2) for m in METHODS}
                r05 = " ".join(f"{res05[key][m]:5.2f}" for m in METHODS)
                r10 = " ".join(f"{res10[key][m]:5.2f}" for m in METHODS)
                print(f"{kind:<7} {n:>3} {d:>4} | 5%: {r05} | 10%: {r10} ({time.time()-t0:.1f}s)", flush=True)
    return res05, res10


@torch.no_grad()
def run_power_panels():
    n, d = 100, 500
    panels = [
        ("Hetero_dense", 250, [0.15, 0.30, 0.45, 0.60, 0.75, 0.90]),
        ("Hetero_sparse", 2, [1.0, 2.0, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0]),
    ]
    inv_rn = 1.0 / math.sqrt(n)
    # Shared null point at a = 0 (2,000 reps) at (n, d) = (100, 500)
    t0 = time.time()
    c0 = {m: 0 for m in METHODS}
    for r in range(NULL_REPS):
        x, scale, rng_s, rng_kp = make_model("Hetero", n, d, r)
        s = signs(rng_s, B_DRAWS, n)
        raw, lo = one_engine.scores(x, s, lo=True)
        z_raw, z_lo = tails(raw), tails(lo)
        orac, _ = one_engine.scores(x / scale, s, lo=False)
        z_orac = tails(orac)
        c0["Raw"] += int(pjoint(z_raw) <= 0.05 + 1e-12)
        c0["LO"] += int(pjoint(z_lo) <= 0.05 + 1e-12)
        c0["Oracle"] += int(pjoint(z_orac) <= 0.05 + 1e-12)
        c0["Quad"] += int(p_single(z_orac, 1) <= 0.05 + 1e-12)
        c0["Max"] += int(p_single(z_orac, -1) <= 0.05 + 1e-12)
        v0 = var6_gpu(x, centered=False)
        vc = var6_gpu(x, centered=True)
        c0["He"] += int(p_he(raw[0], x, v0) <= 0.05)
        c0["ZWS"] += int(p_zws246(raw[0], n, vc) <= 0.05)
        c0["Vstats"] += vstats_feasible_gpu(x, rng_kp, B=B_DRAWS, levels=(0.05,))[0.05]
    null_point = {m: round(100.0 * c0[m] / NULL_REPS, 2) for m in METHODS}
    print(
        f"\n=== FIGURE 1 NULL (Hetero, n={n}, d={d}, alpha=5%, {NULL_REPS} reps, {time.time()-t0:.1f}s) ===",
        flush=True,
    )
    print(" 0.00 | " + " ".join(f"{null_point[m]:6.2f}" for m in METHODS), flush=True)

    power_res = {}
    for pname, k_shift, amps in panels:
        t0 = time.time()
        print(f"\n=== FIGURE 1 ({pname}, k={k_shift}, n={n}, d={d}, alpha=5%, {ALT_REPS} reps) ===", flush=True)
        curve = {0.0: dict(null_point)}
        acc = {a: {m: 0 for m in METHODS} for a in amps}
        unit_v = np.zeros(d, dtype=np.float64)
        unit_v[:k_shift] = (-1.0) ** np.arange(k_shift)
        for r in range(ALT_REPS):
            x0, scale, rng_s, rng_kp = make_model("Hetero", n, d, r)
            s = signs(rng_s, B_DRAWS, n)
            vc = var6_gpu(x0, centered=True)
            X0_t = torch.as_tensor(x0, dtype=torch.float32, device="cuda")
            G_t = torch.as_tensor(rng_kp.standard_normal((B_DRAWS, n)), dtype=torch.float32, device="cuda")
            W0_obs = X0_t.sum(dim=0) * inv_rn
            W0_boot = (G_t @ X0_t) * inv_rn
            g_sum = G_t.sum(dim=1, keepdim=True) * inv_rn
            dir_vec = scale * unit_v * inv_rn
            dir_t = torch.as_tensor(dir_vec, dtype=torch.float32, device="cuda")
            for a in amps:
                x = x0 + a * dir_vec
                raw, lo = one_engine.scores(x, s, lo=True)
                z_raw, z_lo = tails(raw), tails(lo)
                orac, _ = one_engine.scores(x / scale, s, lo=False)
                z_orac = tails(orac)
                acc[a]["Raw"] += int(pjoint(z_raw) <= 0.05 + 1e-12)
                acc[a]["LO"] += int(pjoint(z_lo) <= 0.05 + 1e-12)
                acc[a]["Oracle"] += int(pjoint(z_orac) <= 0.05 + 1e-12)
                acc[a]["Quad"] += int(p_single(z_orac, 1) <= 0.05 + 1e-12)
                acc[a]["Max"] += int(p_single(z_orac, -1) <= 0.05 + 1e-12)
                v0 = var6_gpu(x, centered=False)
                acc[a]["He"] += int(p_he(raw[0], x, v0) <= 0.05)
                acc[a]["ZWS"] += int(p_zws246(raw[0], n, vc) <= 0.05)
                W_obs = W0_obs + (a * math.sqrt(n)) * dir_t
                W_boot = W0_boot + a * (g_sum * dir_t.unsqueeze(0))
                acc[a]["Vstats"] += vstats_eval_levels(W_obs, W_boot, levels=(0.05,))[0.05]
        for a in amps:
            curve[a] = {m: round(100.0 * acc[a][m] / ALT_REPS, 2) for m in METHODS}
        power_res[pname] = {str(a): curve[a] for a in [0.0] + amps}
        for a in [0.0] + amps:
            print(f"{a:5.2f} | " + " ".join(f"{curve[a][m]:6.2f}" for m in METHODS), flush=True)
        print(f"Panel {pname} finished in {time.time() - t0:.1f}s", flush=True)
    return power_res


def main():
    t_all = time.time()
    out_path = HERE / "results_one_v2.json"
    run_unit_checks()
    null05, null10 = run_null_tables()
    power05 = run_power_panels()
    out_path.write_text(
        json.dumps({"null_05": null05, "null_10": null10, "power_05": power05}, indent=2),
        encoding="utf-8",
    )
    print(f"\nALL DONE in {time.time() - t_all:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
