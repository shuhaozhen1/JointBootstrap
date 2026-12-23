"""Final reproducible analysis of GSE25066 (Hatzis et al., 2011, JAMA)
across the 50 official MSigDB Hallmark pathways (Liberzon et al., 2015).

Primary comparison: IHC-confirmed ER-negative invasive breast cancer patients
achieving pathologic complete response (pCR, n1=68) versus residual disease
(RD, n2=129) following neoadjuvant taxane-anthracycline chemotherapy.
"""

import gzip
import json
import math
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import chi2_contingency

os.environ.setdefault("NVRTC_DIR", str(Path(torch.__file__).resolve().parent / "lib"))

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "simulation"))
import two_engine
from run_two_v2 import tails, var6_two_gpu, p_he_two, p_zws_two, wx_many_gpu


def load_data():
    sample_meta = None
    probe_ids = []
    rows = []
    in_table = False
    with gzip.open(HERE / "GSE25066_series_matrix.txt.gz", "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("!Sample_geo_accession"):
                sids = [v.strip('"') for v in line.strip().split("\t")[1:]]
                sample_meta = [{"gsm": s} for s in sids]
            elif line.startswith("!Sample_characteristics_ch1"):
                vals = [v.strip('"') for v in line.strip().split("\t")[1:]]
                for i, v in enumerate(vals):
                    if ":" in v:
                        k, val = v.split(":", 1)
                        sample_meta[i][k.strip()] = val.strip()
            elif line.startswith("!series_matrix_table_begin"):
                in_table = True
                f.readline()
            elif line.startswith("!series_matrix_table_end"):
                break
            elif in_table:
                parts = line.strip().split("\t")
                if len(parts) < 2:
                    continue
                probe_ids.append(parts[0].strip('"'))
                rows.append([float(v) for v in parts[1:]])
    meta = pd.DataFrame(sample_meta)
    X_probe = np.array(rows, dtype=np.float64)

    probe_to_sym = {}
    with gzip.open(HERE / "GPL96.annot.gz", "rt", encoding="utf-8", errors="replace") as f:
        in_gpl = False
        sym_col = None
        for line in f:
            if line.startswith("!platform_table_begin"):
                in_gpl = True
                hdr = f.readline().strip().split("\t")
                sym_col = hdr.index("Gene symbol")
                continue
            if line.startswith("!platform_table_end"):
                break
            if in_gpl:
                parts = line.rstrip("\n").split("\t")
                if len(parts) > sym_col:
                    pid = parts[0].strip()
                    sym = parts[sym_col].strip()
                    if sym and "///" not in sym:
                        probe_to_sym[pid] = sym

    sym_to_idx = {}
    for idx, pid in enumerate(probe_ids):
        sym = probe_to_sym.get(pid)
        if sym:
            sym_to_idx.setdefault(sym, []).append(idx)
    genes = sorted(sym_to_idx.keys())
    X_gene = np.vstack([X_probe[sym_to_idx[g]].mean(axis=0) for g in genes]).T
    gene_to_col = {g: i for i, g in enumerate(genes)}

    hallmarks = {}
    with open(HERE / "h.all.symbols.gmt", "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            name = parts[0].replace("HALLMARK_", "")
            cols = [gene_to_col[g] for g in parts[2:] if g in gene_to_col]
            hallmarks[name] = sorted(set(cols))
    all_hm_cols = sorted(set(c for v in hallmarks.values() for c in v))
    return X_gene, genes, meta, hallmarks, all_hm_cols


@torch.no_grad()
def vstats_two_pval_gpu(x, y, rng, B=5000, alpha=0.05):
    """Unwhitened feasible direct sample-mean l_q-norm competitor (Vstats) over {2,3,4,5,6,inf}
    with fixed alpha=0.05 calibration weights and empirical Gaussian multiplier draws."""
    n1, d = x.shape
    n2 = y.shape[0]
    ne = n1 * n2 / (n1 + n2)
    X_t = torch.as_tensor(x, dtype=torch.float64, device="cuda")
    Y_t = torch.as_tensor(y, dtype=torch.float64, device="cuda")
    Xm = X_t.mean(dim=0)
    Ym = Y_t.mean(dim=0)
    W_obs = math.sqrt(ne) * (Xm - Ym)
    a_obs = W_obs.abs()
    S_obs = torch.stack([a_obs.pow(p).sum().pow(1.0 / p) for p in (2, 3, 4, 5, 6)] + [a_obs.max()])

    c1 = math.sqrt(ne / (n1 * (n1 - 1.0)))
    c2 = math.sqrt(ne / (n2 * (n2 - 1.0)))
    GX = torch.as_tensor(rng.standard_normal((B, n1)), dtype=torch.float64, device="cuda")
    GY = torch.as_tensor(rng.standard_normal((B, n2)), dtype=torch.float64, device="cuda")
    W_boot = c1 * (GX @ (X_t - Xm)) - c2 * (GY @ (Y_t - Ym))
    a_boot = W_boot.abs()
    S_boot = torch.stack(
        [a_boot.pow(p).sum(dim=1).pow(1.0 / p) for p in (2, 3, 4, 5, 6)] + [a_boot.max(dim=1).values],
        dim=1,
    )
    kappa = torch.quantile(S_boot, 1.0 - alpha / 6.0, dim=0).clamp(min=1e-12)
    T_boot = (S_boot / kappa).max(dim=1).values
    T_obs = (S_obs / kappa).max()
    pval = float((T_boot >= T_obs).double().mean().item())
    rej05 = int((T_obs >= torch.quantile(T_boot, 1.0 - alpha)).item())
    return pval, rej05


def pjoint_alg1(z):
    """Exact Algorithm 1 (equation (11)): marginal p-values and joint p-value over B draws."""
    B = z.shape[0] - 1
    S_obs = z[0]          # (s,)
    S_boot = z[1:]        # (B, s)
    p_obs_marg = (S_boot >= S_obs[None, :]).mean(axis=0)
    p_min_obs = float(p_obs_marg.min())
    s = z.shape[1]
    p_boot_marg = np.empty((B, s), dtype=np.float64)
    for j in range(s):
        col = S_boot[:, j]
        srt = np.sort(col)
        less = np.searchsorted(srt, col, side="left")
        p_boot_marg[:, j] = (B - less) / float(B)
    p_min_boot = p_boot_marg.min(axis=1)
    p_joint = float((p_min_boot <= p_min_obs + 1e-15).mean())
    return p_joint, p_obs_marg


def alg_s1_coverage(S_boot, alpha=0.05):
    """Exact Algorithm S1 (Section S4) simultaneous marginal cutoff calibration on B bootstrap draws."""
    B, s = S_boot.shape
    J_B = int(math.floor(B * alpha))  # e.g., 250 for B=5000, alpha=0.05
    # Initial cutoffs c_l(J_B) = (B - J_B)-th ascending order statistic (0-indexed: B - J_B - 1)
    srt = np.sort(S_boot, axis=0)
    c_init = srt[B - J_B - 1, :]
    cov_init_count = int(np.all(S_boot <= c_init[None, :], axis=1).sum())

    # Exact upper-tail counts N_l(S_l^{*(b)}) = #{b' : S_l^{*(b')} >= S_l^{*(b)}}
    N_mat = np.empty((B, s), dtype=np.int64)
    for j in range(s):
        col = S_boot[:, j]
        less = np.searchsorted(srt[:, j], col, side="left")
        N_mat[:, j] = B - less
    r_b = N_mat.min(axis=1)
    r_sorted = np.sort(r_b)
    j_star = int(r_sorted[J_B]) - 1  # r_{(J_B+1)} - 1 (0-indexed J_B)
    j_hat = min(J_B, j_star)
    rank_hat = B - j_hat
    u_hat = rank_hat / float(B)
    c_hat = srt[rank_hat - 1, :]
    cov_hat_count = int(np.all(S_boot <= c_hat[None, :], axis=1).sum())

    # Bonferroni comparison at nominal alpha / s
    bonf_j = int(math.floor(B * alpha / s))
    bonf_rank = B - bonf_j
    return {
        "B": B,
        "s": s,
        "init_rank": B - J_B,
        "cov_init_count": cov_init_count,
        "cov_init_pct": round(100.0 * cov_init_count / B, 2),
        "j_hat": j_hat,
        "rank_hat": rank_hat,
        "u_hat": round(u_hat, 4),
        "marg_tail_joint": round(j_hat / float(B), 4),
        "cov_hat_count": cov_hat_count,
        "cov_hat_pct": round(100.0 * cov_hat_count / B, 2),
        "bonf_rank": bonf_rank,
        "marg_tail_bonf": round(alpha / s, 5),
    }


def bh_adjust(pvals):
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    ranks = np.arange(1, m + 1)
    q = np.empty(m, dtype=np.float64)
    q_sorted = np.minimum.accumulate((p[order] * m / ranks)[::-1])[::-1]
    q[order] = np.minimum(q_sorted, 1.0)
    return q


def main():
    t0 = time.time()
    X_gene, genes, meta, hallmarks, all_hm_cols = load_data()
    er_n = (meta["er_status_ihc"] == "N").values
    pcr = (meta["pathologic_response_pcr_rd"] == "pCR").values
    rd = (meta["pathologic_response_pcr_rd"] == "RD").values

    # Cohort summary & center balance check
    sub = meta.loc[er_n & (pcr | rd)]
    ct = np.array([
        [((sub["source"] == s) & (sub["pathologic_response_pcr_rd"] == "pCR")).sum(),
         ((sub["source"] == s) & (sub["pathologic_response_pcr_rd"] == "RD")).sum()]
        for s in sorted(sub["source"].unique())
    ])
    center_chi2_p = float(chi2_contingency(ct)[1])
    her2_counts = sub["her2_status"].value_counts(dropna=False).to_dict() if "her2_status" in sub.columns else {}
    print(f"ER- cohort: n1(pCR)={(er_n & pcr).sum()}, n2(RD)={(er_n & rd).sum()}, center chi2 p={center_chi2_p:.4f}")
    print(f"HER2 breakdown: {her2_counts}")

    X1 = X_gene[er_n & pcr]
    X0 = X_gene[er_n & rd]
    n1, n2 = len(X1), len(X0)
    B = 5000
    rng = np.random.default_rng(20261223)
    sx = 2.0 * rng.integers(0, 2, size=(B, n1)) - 1.0
    sy = 2.0 * rng.integers(0, 2, size=(B, n2)) - 1.0

    records = []
    cal_diag = None
    # Sensitivity across L_t in {3, 4, 5}
    lt_pvals = {3: {}, 4: {}, 5: {}}

    for name, cols in list(hallmarks.items()) + [("ALL_HALLMARK_UNION", all_hm_cols)]:
        x, y = X1[:, cols], X0[:, cols]
        # True FP64 evaluation (fp=False!) at L_t = 3 (primary), plus L_t = 4, 5 sensitivity
        raw, lo, _ = two_engine.scores(x, y, sx, sy, L=3, fp=False)
        zr, zl = tails(raw), tails(lo)
        p_lo, pm_lo = pjoint_alg1(zl)
        p_raw, pm_raw = pjoint_alg1(zr)
        # Drop order 1 recalibrated LO joint p-value using the exact same multipliers
        p_lo_no1, _ = pjoint_alg1(zl[:, 1:])

        lt_pvals[3][name] = p_lo
        for lt in (4, 5):
            _, lo_lt, _ = two_engine.scores(x, y, sx, sy, L=lt, fp=False)
            p_lt, _ = pjoint_alg1(tails(lo_lt))
            lt_pvals[lt][name] = p_lt

        if name == "ALL_HALLMARK_UNION":
            cal_diag = alg_s1_coverage(zl[1:], alpha=0.05)
            print(f"[ALL_HALLMARK_UNION Algorithm S1 calibration] {cal_diag}")

        d6 = var6_two_gpu(x, y)
        p_he = float(p_he_two(raw[0], x, y, d6))
        p_zws = float(p_zws_two(raw[0], d6))
        wx_raw_p = float(wx_many_gpu(x, y, sx, sy, np.zeros((1, len(cols))))[0])
        p_vstats, vstats_rej05 = vstats_two_pval_gpu(x, y, rng, B=B, alpha=0.05)

        stds = np.vstack([x, y]).std(axis=0, ddof=1)
        vratio = float((stds.max() / stds.min()) ** 2)
        C = np.corrcoef(np.vstack([x, y]), rowvar=False)
        np.fill_diagonal(C, 0.0)
        mean_abs_r = float(np.abs(C).mean())
        se = np.sqrt(x.var(0, ddof=1) / n1 + y.var(0, ddof=1) / n2)
        diff = x.mean(0) - y.mean(0)
        tstat = diff / se
        jmax = int(np.argmax(np.abs(tstat)))
        frac_pos = float((tstat > 0).mean())

        records.append({
            "pathway": name,
            "d": len(cols),
            "vratio": round(vratio, 1),
            "mean_abs_r": round(mean_abs_r, 3),
            "obs_T1_signed": round(float(lo[0, 0]), 2),
            "p_LO": p_lo,
            "p_LO_no1": p_lo_no1,
            "p_LO_L4": lt_pvals[4][name],
            "p_LO_L5": lt_pvals[5][name],
            "p_T1": float(pm_lo[0]),
            "p_T2": float(pm_lo[1]),
            "p_T3": float(pm_lo[2]),
            "p_T4": float(pm_lo[3]),
            "p_T5": float(pm_lo[4]),
            "p_T6": float(pm_lo[5]),
            "p_M": float(pm_lo[6]),
            "p_Raw": p_raw,
            "p_He": p_he,
            "p_ZWS": p_zws,
            "p_WX": wx_raw_p,
            "p_Vstats": p_vstats,
            "vstats_rej05": vstats_rej05,
            "top_gene": genes[cols[jmax]],
            "top_t": round(float(tstat[jmax]), 2),
            "top_diff": round(float(diff[jmax]), 3),
            "frac_pos": round(frac_pos, 3),
        })

    # Compute BH-FDR q-values across the 50 Hallmark pathways
    p50 = [r for r in records if r["pathway"] != "ALL_HALLMARK_UNION"]
    summary = {}
    for m in ["p_LO", "p_LO_L4", "p_LO_L5", "p_LO_no1", "p_T1", "p_T2", "p_T6", "p_M", "p_Raw", "p_He", "p_ZWS", "p_WX", "p_Vstats"]:
        ps = [r[m] for r in p50]
        qs = bh_adjust(ps)
        for r, qv in zip(p50, qs):
            r["q_" + m[2:]] = float(qv)
        summary[m[2:]] = {
            "p05": int(sum(v <= 0.05 for v in ps)),
            "bh05": int(sum(v <= 0.05 for v in qs)),
            "bh10": int(sum(v <= 0.10 for v in qs)),
        }
    summary["Vstats_rej05"] = int(sum(r["vstats_rej05"] for r in p50))

    # Verify exact discovery-set agreement across L_t = 3, 4, 5
    lt_sens = {}
    for lt, col_p, col_q in [(3, "p_LO", "q_LO"), (4, "p_LO_L4", "q_LO_L4"), (5, "p_LO_L5", "q_LO_L5")]:
        lt_sens[f"L{lt}"] = {
            "nom05_set": sorted(r["pathway"] for r in p50 if r[col_p] <= 0.05),
            "bh05_set": sorted(r["pathway"] for r in p50 if r[col_q] <= 0.05),
        }
    same_nom = (lt_sens["L3"]["nom05_set"] == lt_sens["L4"]["nom05_set"] == lt_sens["L5"]["nom05_set"])
    same_bh = (lt_sens["L3"]["bh05_set"] == lt_sens["L4"]["bh05_set"] == lt_sens["L5"]["bh05_set"])
    max_diff_L4 = max(abs(r["p_LO_L4"] - r["p_LO"]) for r in records)
    max_diff_L5 = max(abs(r["p_LO_L5"] - r["p_LO"]) for r in records)

    records.sort(key=lambda r: r["p_LO"])
    print(f"\nCompleted in {time.time() - t0:.1f}s (B={B}, FP64)")
    print("Summary across 50 Hallmark pathways:", json.dumps(summary, indent=2))
    print(f"L_t sensitivity: identical nom05={same_nom}, identical bh05={same_bh}, max|L4-L3|={max_diff_L4:.4f}, max|L5-L3|={max_diff_L5:.4f}")
    for r in records:
        if r["pathway"] in ("APICAL_SURFACE", "P53_PATHWAY", "ALL_HALLMARK_UNION", "E2F_TARGETS", "MYC_TARGETS_V1", "G2M_CHECKPOINT", "ESTROGEN_RESPONSE_EARLY", "HYPOXIA"):
            print(
                f"  {r['pathway']:26s} d={r['d']:4d} T1={r['obs_T1_signed']:+7.2f} "
                f"LO={r['p_LO']:.4f} (no1={r['p_LO_no1']:.4f}, L4={r['p_LO_L4']:.4f}, L5={r['p_LO_L5']:.4f}) "
                f"T1p={r['p_T1']:.4f} T2p={r['p_T2']:.4f} T6p={r['p_T6']:.4f} Mp={r['p_M']:.4f} "
                f"Raw={r['p_Raw']:.4f} He={r['p_He']:.4f} ZWS={r['p_ZWS']:.4f} WX={r['p_WX']:.4f} Vstats={r['p_Vstats']:.4f} "
                f"top={r['top_gene']}({r['top_diff']:+.3f}, t={r['top_t']:+.2f})"
            )

    out = {
        "n1_pCR": n1,
        "n2_RD": n2,
        "B": B,
        "precision": "FP64",
        "center_chi2_p": center_chi2_p,
        "her2_counts": {str(k): int(v) for k, v in her2_counts.items()},
        "calibration_union": cal_diag,
        "lt_sensitivity": {
            "same_nom05": same_nom,
            "same_bh05": same_bh,
            "max_diff_L4_L3": round(max_diff_L4, 4),
            "max_diff_L5_L3": round(max_diff_L5, 4),
        },
        "summary_50": summary,
        "records": records,
    }
    (HERE / "results_gse25066_final.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {HERE / 'results_gse25066_final.json'}")


if __name__ == "__main__":
    main()
