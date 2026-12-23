"""Production GPU simulation for Proposition 4 unified Gaussian ablation (Section S13.2, Table S3).

Model (Proposition 4):
    X_{ij} ~ iid N(1, 1),   i = 1, ..., n1
    Y_{kj} ~ iid N(1, t^2), k = 1, ..., n2
with (n1, n2) = (50, 50), t in {0.2, 0.5, 1.0}, d in {2000, 5000, 8000, 12000}.

Methods (two-sample quadratic T_2 at nominal 5% level, B = 1,000 shared Rademacher draws, 2,000 reps):
    - Separate: LO observed T_2, naive uncentered separate weighting xi_i^X X_{ij} - xi_k^Y Y_{kj}
                with leave-out denominators V_j(I, J) (matching Proposition 4(a), L_t = 3, FP64)
    - Demean:   LO observed T_2, naive group-centered separate weighting xi_i^X (X_{ij}-Xbar_j) - xi_k^Y (Y_{kj}-Ybar_j)
                with leave-out denominators V_j(I, J) (matching Proposition 4(a), L_t = 3, FP64)
    - Cross LO: Proposed cross-sample bootstrap with leave-out standardization (L_t = 3, FP64)
    - Full:     Cross-sample bootstrap with full-sample Welch denominators V_j (exact closed-form FP64)

All 7 cells are computed directly in double precision (FP64) in a register-resident CUDA kernel
with zero preseeded constants. Also records mechanism diagnostics (mean observed score / sqrt(d)
and median 95th-percentile cutoff / sqrt(d)) at (50, 50), t = 0.2, d = 12,000.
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
import two_engine
from common import gen, signs

REPS = 2000
B_DRAWS = 1000
L_TAYLOR = 3

CELLS = [
    (50, 50, 0.2, 2000),
    (50, 50, 0.2, 5000),
    (50, 50, 0.2, 8000),
    (50, 50, 0.2, 12000),
    (50, 50, 0.5, 5000),
    (50, 50, 0.5, 12000),
    (50, 50, 1.0, 12000),
]


def _poly_delta_coeffs(max_a, n_g):
    """Exact polynomial coefficients of delta_g(i1, i2)^a / (-c_g)^a in powers (s2_g^k, w_{i1}^r, w_{i2}^s)."""
    alpha = 1.0 + 1.0 / (n_g - 2.0)
    beta = 2.0 / (n_g - 2.0)
    base = {(0, 2, 0): alpha, (0, 0, 2): alpha, (0, 1, 1): beta, (1, 0, 0): -2.0}
    terms = [{(0, 0, 0): 1.0}]
    for _ in range(max_a):
        prev = terms[-1]
        nxt = {}
        for (k1, r1, s1), c1 in prev.items():
            for (k2, r2, s2), c2 in base.items():
                key = (k1 + k2, r1 + r2, s1 + s2)
                nxt[key] = nxt.get(key, 0.0) + c1 * c2
        terms.append(nxt)
    return terms


def _build_q2_cuda_src(n1, n2, L_deg=L_TAYLOR):
    """Generate a compact, register-efficient pure-FP64 CUDA kernel.

    Key algebraic compression: writing x_i = w_i + m (with w_i = x_i - m), ALL 11 needed power sums
    (positive/negative subsets and uncentered/demeaned Rademacher weights) are linear combinations of
    just 9 positive-sign power sums P[0..8] and the 9 draw-invariant total power sums A[0..8]!
    """
    assert L_deg == 3
    tx = _poly_delta_coeffs(L_deg, n1)
    ty = _poly_delta_coeffs(L_deg, n2)

    def emit_eval(fn_name, terms):
        # Computes only the needed scalars for one degree a in 0..3 using P[0..8], M[0..8]=A-P, A[0..8], D[0..8]=2*P-A
        # Recall:
        #   P0[r]=P[r], P1[r]=P[r+1]+m*P[r], P2[r]=P[r+2]+2*m*P[r+1]+m2*P[r]
        #   M0[r]=M[r], M1[r]=M[r+1]+m*M[r], M2[r]=M[r+2]+2*m*M[r+1]+m2*M[r]
        #   A0[r]=A[r], A1d[r]=D[r+1], A2d[r]=A[r+2]
        #   A1r[r]=D[r+1]+m*D[r], A2r[r]=A[r+2]+2*m*A[r+1]+m2*A[r]
        # And we only need ONE group's 15x4 output at a time if we combine on the fly, OR store 15x4=60 doubles for X
        # and accumulate directly for Y (zero Y output arrays!).
        lines = [
            f"__device__ __forceinline__ void {fn_name}(",
            f"    const double *P, const double *A, double m, double s2, double neg_c, int a,",
            f"    double &pp0, double &pp1, double &pp2,",
            f"    double &mm0, double &mm1, double &mm2,",
            f"    double &pm0, double &pm1a, double &pm1b, double &pm2,",
            f"    double &s0, double &s1r, double &s2r, double &s1d, double &s2d",
            f") {{",
            f"    double m2 = m * m;",
            f"    double s2p[4] = {{1.0, s2, s2*s2, s2*s2*s2}};",
            f"    double sc = (a==0) ? 1.0 : ((a==1) ? neg_c : ((a==2) ? neg_c*neg_c : neg_c*neg_c*neg_c));",
            f"    pp0=pp1=pp2=mm0=mm1=mm2=pm0=pm1a=pm1b=pm2=s0=s1r=s2r=s1d=s2d=0.0;",
        ]
        for a in range(L_deg + 1):
            lines.append(f"    if (a == {a}) {{")
            for (k, r, s), coef in sorted(terms[a].items()):
                rs = r + s
                lines.append(f"      {{ double w = ({coef:.17e}) * s2p[{k}];")
                lines.append(
                    f"        double pr=P[{r}], ps=P[{s}], prs=P[{rs}], pr1=P[{r+1}], ps1=P[{s+1}], prs1=P[{rs+1}], prs2=P[{rs+2}];"
                )
                lines.append(
                    f"        double ar=A[{r}], as_=A[{s}], ars=A[{rs}], ar1=A[{r+1}], as1=A[{s+1}], ars1=A[{rs+1}], ars2=A[{rs+2}];"
                )
                lines.append(
                    f"        double mr=ar-pr, ms=as_-ps, mrs=ars-prs, mr1=ar1-pr1, ms1=as1-ps1, mrs1=ars1-prs1, mrs2=ars2-prs2;"
                )
                lines.append(
                    f"        double dr=2.0*pr-ar, dr1=2.0*pr1-ar1, ds=2.0*ps-as_, ds1=2.0*ps1-as1, drs=2.0*prs-ars, drs1=2.0*prs1-ars1;"
                )
                lines.append(f"        double p1r=pr1+m*pr, p1s=ps1+m*ps, p1rs=prs1+m*prs, p2rs=prs2+2.0*m*prs1+m2*prs;")
                lines.append(f"        double m1r=mr1+m*mr, m1s=ms1+m*ms, m1rs=mrs1+m*mrs, m2rs=mrs2+2.0*m*mrs1+m2*mrs;")
                lines.append(f"        double a1r=dr1+m*dr, a1s=ds1+m*ds, a1rs=drs1+m*drs, a2rs=ars2+2.0*m*ars1+m2*ars;")
                lines.append(f"        pp0 += w*(pr*ps - prs);")
                lines.append(f"        pp1 += w*(p1r*ps - p1rs);")
                lines.append(f"        pp2 += w*(p1r*p1s - p2rs);")
                lines.append(f"        mm0 += w*(mr*ms - mrs);")
                lines.append(f"        mm1 += w*(m1r*ms - m1rs);")
                lines.append(f"        mm2 += w*(m1r*m1s - m2rs);")
                lines.append(f"        pm0  += w*(pr*ms);")
                lines.append(f"        pm1a += w*(p1r*ms);")
                lines.append(f"        pm1b += w*(pr*m1s);")
                lines.append(f"        pm2  += w*(p1r*m1s);")
                lines.append(f"        s0  += w*(ar*as_ - ars);")
                lines.append(f"        s1r += w*(a1r*as_ - a1rs);")
                lines.append(f"        s2r += w*(a1r*a1s - a2rs);")
                lines.append(f"        s1d += w*(dr1*as_ - drs1);")
                lines.append(f"        s2d += w*(dr1*ds1 - ars2);")
                lines.append(f"      }}")
            lines.append("    }")
        lines.append(
            "    pp0*=sc; pp1*=sc; pp2*=sc; mm0*=sc; mm1*=sc; mm2*=sc;"
            " pm0*=sc; pm1a*=sc; pm1b*=sc; pm2*=sc;"
            " s0*=sc; s1r*=sc; s2r*=sc; s1d*=sc; s2d*=sc;"
        )
        lines.append("}")
        return "\n".join(lines)

    src = f"""
{emit_eval("eval_x_a", tx)}
{emit_eval("eval_y_a", ty)}

extern "C" __global__ void study(
    const double *Wx, const double *Wy,
    const double *xm, const double *ym,
    const double *s2x, const double *s2y,
    const double *Ax_all, const double *Ay_all,
    const signed char *sx, const signed char *sy,
    const int *sh, double *out
) {{
    int n1 = sh[0], n2 = sh[1], d = sh[2];
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    double res_lo = 0.0, res_full = 0.0, res_sep = 0.0, res_dem = 0.0;
    if (j < d) {{
        double ne = (double)n1 * (double)n2 / (double)(n1 + n2);
        double vx = s2x[j], vy = s2y[j];
        double V = ne * (vx / (double)n1 + vy / (double)n2);
        double invV = 1.0 / V;
        double neg_cx = -ne / ((double)n1 * (double)(n1 - 3) * V);
        double neg_cy = -ne / ((double)n2 * (double)(n2 - 3) * V);
        double mx_j = xm[j], my_j = ym[j];

        // Load draw-invariant total power sums A[0..8] for feature j
        double Ax[9], Ay[9], Px[9]={{}}, Py[9]={{}};
        #pragma unroll
        for (int r = 0; r < 9; r++) {{
            Ax[r] = Ax_all[(size_t)r * d + j];
            Ay[r] = Ay_all[(size_t)r * d + j];
        }}

        // Accumulate ONLY positive-sign power sums Px[0..8] and Py[0..8]
        const signed char *sxb = sx + (size_t)b * n1;
        for (int i = 0; i < n1; i++) {{
            if (sxb[i] > 0) {{
                double w = Wx[(size_t)i * d + j];
                double wp = 1.0;
                #pragma unroll
                for (int r = 0; r < 9; r++) {{ Px[r] += wp; wp *= w; }}
            }}
        }}
        const signed char *syb = sy + (size_t)b * n2;
        for (int k = 0; k < n2; k++) {{
            if (syb[k] > 0) {{
                double w = Wy[(size_t)k * d + j];
                double wp = 1.0;
                #pragma unroll
                for (int r = 0; r < 9; r++) {{ Py[r] += wp; wp *= w; }}
            }}
        }}

        // Evaluate Y moments for c = 0..3 and combine on the fly with X moments for a = 0..3-c
        const double binom[4][4] = {{
            {{1., 0., 0., 0.}},
            {{1., 1., 0., 0.}},
            {{1., 2., 1., 0.}},
            {{1., 3., 3., 1.}}
        }};
        double cross_sum = 0.0, cross_l0 = 0.0, sep_sum = 0.0, dem_sum = 0.0;
        for (int a = 0; a <= 3; a++) {{
            double xpp0, xpp1, xpp2, xmm0, xmm1, xmm2, xpm0, xpm1a, xpm1b, xpm2;
            double xs0, xs1r, xs2r, xs1d, xs2d;
            eval_x_a(Px, Ax, mx_j, vx, neg_cx, a,
                     xpp0, xpp1, xpp2, xmm0, xmm1, xmm2, xpm0, xpm1a, xpm1b, xpm2,
                     xs0, xs1r, xs2r, xs1d, xs2d);
            for (int c = 0; c <= 3 - a; c++) {{
                int l = a + c;
                double sgn = (l & 1) ? -1.0 : 1.0;
                double wt = sgn * binom[l][a];
                double ypp0, ypp1, ypp2, ymm0, ymm1, ymm2, ypm0, ypm1a, ypm1b, ypm2;
                double ys0, ys1r, ys2r, ys1d, ys2d;
                eval_y_a(Py, Ay, my_j, vy, neg_cy, c,
                         ypp0, ypp1, ypp2, ymm0, ymm1, ymm2, ypm0, ypm1a, ypm1b, ypm2,
                         ys0, ys1r, ys2r, ys1d, ys2d);
                double t_pp = xpp2*ypp0 - 2.0*xpp1*ypp1 + xpp0*ypp2;
                double t_mm = xmm2*ymm0 - 2.0*xmm1*ymm1 + xmm0*ymm2;
                double t_pm = xpm2*ypm0 - xpm1a*ypm1b - xpm1b*ypm1a + xpm0*ypm2;
                double cl = wt * (t_pp + t_mm - 2.0 * t_pm);
                cross_sum += cl;
                if (l == 0) cross_l0 = cl;
                sep_sum += wt * (xs2r*ys0 - 2.0*xs1r*ys1r + xs0*ys2r);
                dem_sum += wt * (xs2d*ys0 - 2.0*xs1d*ys1d + xs0*ys2d);
            }}
        }}

        double denom_pair = (double)n1 * (double)(n1 - 1) * (double)n2 * (double)(n2 - 1);
        double fac = (ne / sqrt(2.0)) * invV / denom_pair;
        double c_mult = (b == 0) ? 1.0 : 4.0;
        res_lo   = c_mult * cross_sum * fac;
        res_full = c_mult * cross_l0 * fac;
        res_sep  = sep_sum * fac;
        res_dem  = dem_sum * fac;
    }}
    double vals[4] = {{res_lo, res_full, res_sep, res_dem}};
    #pragma unroll
    for (int u = 0; u < 4; u++) {{
        double v = vals[u];
        for (int k = 16; k > 0; k >>= 1) v += __shfl_down_sync(~0u, v, k);
        vals[u] = v;
    }}
    if ((threadIdx.x & 31) == 0) {{
        int wb = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
        int nw = gridDim.x * (blockDim.x >> 5);
        double *dst = out + ((size_t)b * nw + wb) * 4;
        dst[0] = vals[0];
        dst[1] = vals[1];
        dst[2] = vals[2];
        dst[3] = vals[3];
    }}
}}
"""
    return src


_KERNELS = {}


def eval_q2_all_fp64(X_np, Y_np, sx_np, sy_np):
    """Return (lo_all, full_all, sep_boot, dem_boot) in exact FP64 (L_t = 3)."""
    n1, d = X_np.shape
    n2 = Y_np.shape[0]
    B = sx_np.shape[0]
    B1 = B + 1
    key = (n1, n2)
    if key not in _KERNELS:
        dev = one_engine._device()
        _KERNELS[key] = (dev, dev.kernel(_build_q2_cuda_src(n1, n2, L_TAYLOR)))
    dev, kern = _KERNELS[key]

    X = np.asarray(X_np, dtype=np.float64)
    Y = np.asarray(Y_np, dtype=np.float64)
    xm = np.ascontiguousarray(X.mean(axis=0), dtype=np.float64)
    ym = np.ascontiguousarray(Y.mean(axis=0), dtype=np.float64)
    Wx = np.ascontiguousarray(X - xm, dtype=np.float64)
    Wy = np.ascontiguousarray(Y - ym, dtype=np.float64)
    s2x = np.ascontiguousarray((Wx * Wx).sum(axis=0) / (n1 - 1.0), dtype=np.float64)
    s2y = np.ascontiguousarray((Wy * Wy).sum(axis=0) / (n2 - 1.0), dtype=np.float64)

    # Precompute draw-invariant total power sums Ax_all[r, j] = sum_i Wx[i, j]^r for r = 0..8
    Ax_all = np.empty((9, d), dtype=np.float64)
    Ay_all = np.empty((9, d), dtype=np.float64)
    Ax_all[0] = float(n1)
    Ay_all[0] = float(n2)
    px = np.ones_like(Wx)
    py = np.ones_like(Wy)
    for r in range(1, 9):
        px *= Wx
        py *= Wy
        Ax_all[r] = px.sum(axis=0)
        Ay_all[r] = py.sum(axis=0)

    sx_all = np.ascontiguousarray(np.vstack([np.ones((1, n1), dtype=np.int8), sx_np]), dtype=np.int8)
    sy_all = np.ascontiguousarray(np.vstack([np.ones((1, n2), dtype=np.int8), sy_np]), dtype=np.int8)

    block = 128
    gx = (d + block - 1) // block
    nw = gx * (block // 32)
    buf = np.empty((B1, nw, 4), dtype=np.float64)
    dev.run(
        kern,
        (gx, B1, 1),
        (block, 1, 1),
        [Wx, Wy, xm, ym, s2x, s2y, Ax_all, Ay_all, sx_all, sy_all, np.array([n1, n2, d], np.int32)],
        buf,
    )
    red = buf.sum(axis=1)  # (B1, 4)
    return red[:, 0], red[:, 1], red[1:, 2], red[1:, 3]


def brute_force_lo_q2(X, Y, sx, sy):
    """100% exact O(n1^2 n2^2) brute-force enumeration of Separate, Demean, CrossLO at q=2 for unit testing."""
    n1, d = X.shape
    n2 = Y.shape[0]
    B = sx.shape[0]
    ne = n1 * n2 / (n1 + n2)
    Xc = X - X.mean(0)
    Yc = Y - Y.mean(0)
    s2x_all = (Xc * Xc).sum(0)
    s2y_all = (Yc * Yc).sum(0)

    pairs_x = [(i1, i2) for i1 in range(n1) for i2 in range(n1) if i1 != i2]
    pairs_y = [(k1, k2) for k1 in range(n2) for k2 in range(n2) if k1 != k2]
    vx = np.empty((len(pairs_x), d), dtype=np.float64)
    for idx, (i1, i2) in enumerate(pairs_x):
        ux = Xc[i1] + Xc[i2]
        hx = Xc[i1] ** 2 + Xc[i2] ** 2
        vx[idx] = (s2x_all - hx - ux * ux / (n1 - 2.0)) / ((n1 - 3.0) * n1)
    vy = np.empty((len(pairs_y), d), dtype=np.float64)
    for idx, (k1, k2) in enumerate(pairs_y):
        uy = Yc[k1] + Yc[k2]
        hy = Yc[k1] ** 2 + Yc[k2] ** 2
        vy[idx] = (s2y_all - hy - uy * uy / (n2 - 2.0)) / ((n2 - 3.0) * n2)

    sep_out = np.zeros(B, dtype=np.float64)
    dem_out = np.zeros(B, dtype=np.float64)
    cross_obs = 0.0
    cross_boot = np.zeros(B, dtype=np.float64)
    denom = float(len(pairs_x) * len(pairs_y))
    fac = ne / math.sqrt(2.0)

    i1 = np.array([p[0] for p in pairs_x])
    i2 = np.array([p[1] for p in pairs_x])
    k1 = np.array([p[0] for p in pairs_y])
    k2 = np.array([p[1] for p in pairs_y])

    for j in range(d):
        inv_V = 1.0 / (ne * (vx[:, j : j + 1] + vy[None, :, j]))
        diff1 = X[i1, j : j + 1] - Y[k1, j][None, :]
        diff2 = X[i2, j : j + 1] - Y[k2, j][None, :]
        cross_obs += fac * np.sum(diff1 * diff2 * inv_V) / denom
        for b in range(B):
            w1 = sx[b, i1, None] + sy[b, k1][None, :]
            w2 = sx[b, i2, None] + sy[b, k2][None, :]
            cross_boot[b] += fac * np.sum(w1 * diff1 * w2 * diff2 * inv_V) / denom
            sr1 = sx[b, i1, None] * X[i1, j : j + 1] - sy[b, k1][None, :] * Y[k1, j][None, :]
            sr2 = sx[b, i2, None] * X[i2, j : j + 1] - sy[b, k2][None, :] * Y[k2, j][None, :]
            sep_out[b] += fac * np.sum(sr1 * sr2 * inv_V) / denom
            sd1 = sx[b, i1, None] * Xc[i1, j : j + 1] - sy[b, k1][None, :] * Yc[k1, j][None, :]
            sd2 = sx[b, i2, None] * Xc[i2, j : j + 1] - sy[b, k2][None, :] * Yc[k2, j][None, :]
            dem_out[b] += fac * np.sum(sd1 * sd2 * inv_V) / denom

    return cross_obs, cross_boot, sep_out, dem_out


def run_unit_checks():
    rng = np.random.default_rng(2026)
    X = 1.0 + rng.standard_normal((50, 96))
    Y = 1.0 + 0.2 * rng.standard_normal((50, 96))
    sx = signs(rng, 200, 50)
    sy = signs(rng, 200, 50)
    ref0 = two_engine._reduce(two_engine._summands(X, Y, sx, sy, L=0, fp=False, Q=2))[:, 7]
    ref3 = two_engine._reduce(two_engine._summands(X, Y, sx, sy, L=3, fp=False, Q=2))[:, 7]
    lo_all, full_all, _, _ = eval_q2_all_fp64(X, Y, sx, sy)
    err_l0 = float(np.max(np.abs(full_all - ref0)))
    err_l3 = float(np.max(np.abs(lo_all - ref3)))
    assert err_l0 < 1e-11 and err_l3 < 1e-11, (err_l0, err_l3)

    X_s = 1.0 + rng.standard_normal((20, 16))
    Y_s = 1.0 + 0.5 * rng.standard_normal((20, 16))
    sx_s = signs(rng, 10, 20)
    sy_s = signs(rng, 10, 20)
    bf_cobs, bf_cboot, bf_sep, bf_dem = brute_force_lo_q2(X_s, Y_s, sx_s, sy_s)
    k_lo, _, k_sep, k_dem = eval_q2_all_fp64(X_s, Y_s, sx_s, sy_s)
    rel_cobs = abs(k_lo[0] - bf_cobs) / max(1.0, abs(bf_cobs))
    rel_cboot = float(np.max(np.abs(k_lo[1:] - bf_cboot)) / np.max(np.abs(bf_cboot)))
    rel_sep = float(np.max(np.abs(k_sep - bf_sep)) / np.max(np.abs(bf_sep)))
    rel_dem = float(np.max(np.abs(k_dem - bf_dem)) / np.max(np.abs(bf_dem)))
    assert max(rel_cobs, rel_cboot, rel_sep, rel_dem) < 5e-3, (rel_cobs, rel_cboot, rel_sep, rel_dem)
    print(
        f"Unit checks PASSED (register-resident FP64 CUDA, L_t={L_TAYLOR}): "
        f"vs two_engine err=(L0:{err_l0:.2e}, L3:{err_l3:.2e}); "
        f"vs exact-LO brute-force (n=20) rel err=(CrossObs:{rel_cobs:.2e}, CrossBoot:{rel_cboot:.2e}, "
        f"SepLO:{rel_sep:.2e}, DemLO:{rel_dem:.2e})",
        flush=True,
    )


def main():
    run_unit_checks()
    results = {
        "cells": {},
        "diagnostics": {},
        "meta": {"REPS": REPS, "B": B_DRAWS, "L_t": L_TAYLOR, "precision": "FP64"},
    }
    t_all = time.time()
    print(
        f"\n=== TABLE S3 PRODUCTION RUN [ALL 7 CELLS, {REPS} reps, B={B_DRAWS}, cubic LO approximation, FP64, L_t={L_TAYLOR}] ===",
        flush=True,
    )
    for (n1, n2, t, d) in CELLS:
        t0 = time.time()
        c_sep = c_dem = c_lo = c_full = 0
        diag_record = (n1 == 50 and n2 == 50 and abs(t - 0.2) < 1e-9 and d == 12000)
        if diag_record:
            obs_lo_arr = np.empty(REPS)
            obs_full_arr = np.empty(REPS)
            q95_sep = np.empty(REPS)
            q95_dem = np.empty(REPS)
            q95_lo = np.empty(REPS)
            q95_full = np.empty(REPS)
        inv_sd = 1.0 / math.sqrt(d)
        k_q = int(math.ceil(0.95 * B_DRAWS)) - 1  # 0-indexed 95th percentile

        for r in range(REPS):
            rng = gen(61, int(round(t * 100)), n1 * 1000 + n2, d, r)
            X = 1.0 + rng.standard_normal((n1, d))
            Y = 1.0 + t * rng.standard_normal((n2, d))
            rs = gen(62, int(round(t * 100)), n1 * 1000 + n2, d, r)
            sx = signs(rs, B_DRAWS, n1)
            sy = signs(rs, B_DRAWS, n2)

            lo_all, full_all, sep_boot, dem_boot = eval_q2_all_fp64(X, Y, sx, sy)
            obs_lo, lo_boot = lo_all[0], lo_all[1:]
            f_obs, f_boot = full_all[0], full_all[1:]

            c_sep += int(np.count_nonzero(sep_boot >= obs_lo) / B_DRAWS <= 0.05 + 1e-12)
            c_dem += int(np.count_nonzero(dem_boot >= obs_lo) / B_DRAWS <= 0.05 + 1e-12)
            c_lo += int(np.count_nonzero(lo_boot >= obs_lo) / B_DRAWS <= 0.05 + 1e-12)
            c_full += int(np.count_nonzero(f_boot >= f_obs) / B_DRAWS <= 0.05 + 1e-12)

            if diag_record:
                obs_lo_arr[r] = obs_lo * inv_sd
                obs_full_arr[r] = f_obs * inv_sd
                q95_sep[r] = np.partition(sep_boot, k_q)[k_q] * inv_sd
                q95_dem[r] = np.partition(dem_boot, k_q)[k_q] * inv_sd
                q95_lo[r] = np.partition(lo_boot, k_q)[k_q] * inv_sd
                q95_full[r] = np.partition(f_boot, k_q)[k_q] * inv_sd

        key = f"{n1}_{n2}_{t:.1f}_{d}"
        rec = {
            "Separate": round(100.0 * c_sep / REPS, 2),
            "Demean": round(100.0 * c_dem / REPS, 2),
            "CrossLO": round(100.0 * c_lo / REPS, 2),
            "Full": round(100.0 * c_full / REPS, 2),
        }
        results["cells"][key] = rec
        print(
            f"({n1},{n2}) t={t:.1f} d={d:>5d} | Sep={rec['Separate']:5.2f}% Dem={rec['Demean']:5.2f}% "
            f"CrossLO={rec['CrossLO']:5.2f}% Full={rec['Full']:5.2f}% ({time.time()-t0:.1f}s)",
            flush=True,
        )
        if diag_record:
            theo_mean = (math.sqrt(d) / (math.sqrt(2.0) * n1)) * (2.0 * (1.0 + t ** 4) / ((1.0 + t * t) ** 2))
            diag = {
                "mean_obs_lo": round(float(obs_lo_arr.mean()), 3),
                "mean_obs_full": round(float(obs_full_arr.mean()), 3),
                "theo_mean_full": round(float(theo_mean), 3),
                "med_q95_sep": round(float(np.median(q95_sep)), 2),
                "med_q95_dem": round(float(np.median(q95_dem)), 2),
                "med_q95_lo": round(float(np.median(q95_lo)), 2),
                "med_q95_full": round(float(np.median(q95_full)), 2),
            }
            results["diagnostics"][key] = diag
            print(f"  Diagnostics ({key}): {diag}", flush=True)

    out_path = HERE / "results_54_n50.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved to {out_path} in {time.time()-t_all:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
