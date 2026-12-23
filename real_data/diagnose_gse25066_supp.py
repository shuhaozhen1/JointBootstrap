"""Standalone CPU diagnostic script reproducing the supplementary GSE25066
diagnostics in Section 6 and Section S13.4 without requiring a GPU:
  1. Gene-wise sample variance ratios across all 197 ER-negative patients
     (ignoring response group) within the 50 Hallmark pathways and their union.
  2. Exact range of deletion-specific contrast variance changes
     delta = V_j(I, J) / V_j - 1 for q = 1, ..., 6 across all 3,977 union genes.
  3. Empirical odd-order contrast correlation cancellation ratios kappa_hat_q
     for q in {1, 3, 5}, using A = Sigma_hat_X / 68 + Sigma_hat_Y / 129 and
     R_hat = diag(A)^{-1/2} A diag(A)^{-1/2} with diagonal terms included.
"""

import gzip
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def load_cohort():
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
    X_probe = np.asarray(rows, dtype=np.float64)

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
    union_cols = sorted(set(c for v in hallmarks.values() for c in v))

    idx_pcr = [
        i for i, m in enumerate(sample_meta)
        if m.get("er_status_ihc") == "N" and m.get("pathologic_response_pcr_rd") == "pCR"
    ]
    idx_rd = [
        i for i, m in enumerate(sample_meta)
        if m.get("er_status_ihc") == "N" and m.get("pathologic_response_pcr_rd") == "RD"
    ]
    X1 = X_gene[idx_pcr]
    X0 = X_gene[idx_rd]
    return X1, X0, genes, hallmarks, union_cols


def min_max_deleted_unbiased_var(col, q):
    """Exact minimum and maximum unbiased variance over all subsets of size n - q.
    Minimum variance is achieved by retaining a contiguous sorted block of length m = n - q;
    maximum variance is achieved by deleting a contiguous sorted block of length q."""
    s = np.sort(col)
    n = len(s)
    m = n - q
    cs = np.concatenate(([0.0], np.cumsum(s)))
    cs2 = np.concatenate(([0.0], np.cumsum(s * s)))
    # Retained contiguous windows of length m (for exact minimum)
    sums_keep = cs[m:] - cs[:-m]
    sums2_keep = cs2[m:] - cs2[:-m]
    sse_min = float(np.min(np.maximum(0.0, sums2_keep - (sums_keep * sums_keep) / m)))
    # Deleted contiguous windows of length q (for exact maximum)
    tot_sum, tot_sum2 = cs[-1], cs2[-1]
    sums_rem = tot_sum - (cs[q:] - cs[:-q])
    sums2_rem = tot_sum2 - (cs2[q:] - cs2[:-q])
    sse_max = float(np.max(np.maximum(0.0, sums2_rem - (sums_rem * sums_rem) / m)))
    return sse_min / (m - 1), sse_max / (m - 1)


def kappa_ratios(X1, X0, cols):
    """Compute empirical odd-order cancellation ratios kappa_hat_q for q in (1, 3, 5)."""
    n1, n2 = X1.shape[0], X0.shape[0]
    S1 = np.cov(X1[:, cols], rowvar=False, ddof=1)
    S0 = np.cov(X0[:, cols], rowvar=False, ddof=1)
    A = S1 / n1 + S0 / n2
    sd = np.sqrt(np.diag(A))
    R = A / np.outer(sd, sd)
    out = {}
    for q in (1, 3, 5):
        Rq = R ** q
        out[q] = float(np.sum(np.abs(Rq)) / np.sum(Rq))
    return out


def main():
    X1, X0, genes, hallmarks, union_cols = load_cohort()
    n1, n2 = X1.shape[0], X0.shape[0]
    X_all = np.vstack([X1, X0])
    print(f"Cohort: n1(pCR)={n1}, n2(RD)={n2}, total={n1+n2}, genes={len(genes)}, union={len(union_cols)}")

    # 1. Pooled 197-patient variance ratios (ignoring response group)
    v_all = np.var(X_all, axis=0, ddof=1)
    pw_vratios = [float(v_all[cols].max() / v_all[cols].min()) for cols in hallmarks.values()]
    union_vratio = float(v_all[union_cols].max() / v_all[union_cols].min())
    print(
        f"Pooled 197-patient variance ratios: pathways=[{min(pw_vratios):.2f}, {max(pw_vratios):.2f}], "
        f"union={union_vratio:.2f}"
    )

    # 2. Exact deletion-specific contrast variance change range across all 3,977 union genes
    v1_full = np.var(X1[:, union_cols], axis=0, ddof=1)
    v0_full = np.var(X0[:, union_cols], axis=0, ddof=1)
    V_full = v1_full / n1 + v0_full / n2
    print("Exact deletion-specific delta = V_j(I,J)/V_j - 1 across 3,977 union genes:")
    for q in range(1, 7):
        min_delta, max_delta = 0.0, 0.0
        min_gene, max_gene = "", ""
        for idx, col_idx in enumerate(union_cols):
            v1_min, v1_max = min_max_deleted_unbiased_var(X1[:, col_idx], q)
            v0_min, v0_max = min_max_deleted_unbiased_var(X0[:, col_idx], q)
            delta_min = (v1_min / n1 + v0_min / n2) / V_full[idx] - 1.0
            delta_max = (v1_max / n1 + v0_max / n2) / V_full[idx] - 1.0
            if delta_min < min_delta:
                min_delta = delta_min
                min_gene = genes[col_idx]
            if delta_max > max_delta:
                max_delta = delta_max
                max_gene = genes[col_idx]
        print(
            f"  q={q}: min_delta={min_delta:.6f} ({min_gene}), max_delta={max_delta:.6f} ({max_gene}), "
            f"max|delta|<1: {max(abs(min_delta), abs(max_delta)) < 1.0}"
        )

    # 3. Empirical odd-order cancellation ratios kappa_hat_q
    pw_kappas = {1: [], 3: [], 5: []}
    max_k1_pw = ("", 0.0)
    for name, cols in hallmarks.items():
        kr = kappa_ratios(X1, X0, cols)
        for q in (1, 3, 5):
            pw_kappas[q].append(kr[q])
        if kr[1] > max_k1_pw[1]:
            max_k1_pw = (name, kr[1])
    union_kr = kappa_ratios(X1, X0, union_cols)
    print("Empirical odd-order cancellation ratios kappa_hat_q:")
    for q in (1, 3, 5):
        arr = np.asarray(pw_kappas[q])
        print(
            f"  q={q}: 50 pathways min={arr.min():.4f}, median={np.median(arr):.4f}, "
            f"max={arr.max():.4f}; union={union_kr[q]:.4f}"
        )
    print(f"  Max pathway kappa_hat_1: {max_k1_pw[0]} ({max_k1_pw[1]:.4f})")


if __name__ == "__main__":
    main()
