# JointBootstrap

Replication code, saved numerical outputs, and public datasets for:

**Joint Multiplier Bootstrap With Leave-Out Standardization for Growing-Order U-Statistics and Maxima**

## Directory Structure

```text
JointBootstrap/
├── README.md
├── simulation/
│   ├── common.py                           # Deterministic RNG streams, Rademacher signs, Algorithm 1
│   ├── cuda.py                             # NVRTC CUDA runtime compilation helper
│   ├── one_engine.py                       # One-sample raw & LO (Gamma quadrature) GPU engine
│   ├── two_engine.py                       # Two-sample raw & LO (Taylor recursion) GPU engine
│   ├── two_engine_fast.py                  # Symbolic monomial/pairing generator imported by two_engine.py
│   ├── comparators/                        # CPU reference implementations (WX, permutation utilities)
│   ├── run_one_v2.py                       # Section 5.1: Table 2, Table S1, Figure 1
│   ├── run_two_v2.py                       # Section 5.2: Table 3, Table S2, Figure 2
│   ├── run_53_54_v2.py                     # Section 5.3: Figure 3(a) (omitting order 1)
│   ├── run_fig3b_growing.py                # Section 5.3 & S13.3: Figure 3(b) & Table S4 (FP64)
│   ├── run_54_n50.py                       # Section S13.2: Table S3 & diagnostics (degree-3 LO weights, FP64)
│   ├── run_accuracy_sensitivity.py         # Section S13.1: L_g=24 vs 40 & L_t=3 vs 5 checks (FP64)
│   ├── results_one_v2.json                 # Saved outputs for Table 2, Table S1, Figure 1
│   ├── results_two_v2.json                 # Saved outputs for Table 3, Table S2, Figure 2
│   ├── results_53_54_v2.json               # Saved outputs for Figure 3(a)
│   ├── results_fig3b_growing.json          # Saved outputs for Figure 3(b) & Table S4
│   ├── results_54_n50.json                 # Saved outputs for Table S3 & diagnostics
│   └── results_accuracy_sensitivity.json   # Saved outputs for L_g / L_t sensitivity checks
└── real_data/
    ├── GSE25066_series_matrix.txt.gz       # NCBI GEO GSE25066 (Hatzis et al., 2011, JAMA; MAS 5.0 log2)
    ├── GPL96.annot.gz                      # Affymetrix HG-U133A probe-to-gene annotation
    ├── h.all.symbols.gmt                   # MSigDB 50 Hallmark gene sets (Liberzon et al., 2015; SHA-256: ee246354...)
    ├── run_gse25066_final.py               # Section 6 & S13.4: Table 4, Alg 1 coverage, L_t=3,4,5, drop-order-1 (FP64)
    ├── diagnose_gse25066_supp.py           # Section 6 & S13.4: variance ratios, deletion-delta range, kappa_hat_q (CPU)
    └── results_gse25066_final.json         # Saved FP64 outputs for Section 6 & S13.4
```

## Software Environment and Reproducing Results

- **Requirements**: Python 3.10+, NumPy, SciPy, Pandas, PyTorch (with CUDA), and an NVIDIA CUDA-capable GPU with NVRTC shared libraries.
- **NVRTC path**: Set the environment variable `NVRTC_DIR` to the directory containing `nvrtc64_*.dll` (Windows) or `libnvrtc.so` (Linux) if it is not on the default library path (by default, scripts detect PyTorch's `lib` directory automatically).
- **Precision and support**: `run_54_n50.py`, `run_fig3b_growing.py`, and `run_accuracy_sensitivity.py` run in full double precision (`FP64`), and in `run_gse25066_final.py` all Raw, LO, WX, and Vstats computations run in `FP64` (while the auxiliary `var6_two_gpu` variance helper for He and ZWS uses `FP32` per-pair recurrences with `FP64` cross-feature reductions). In the default `run_one_v2.py` runs, local recurrences use `FP32` while warp and cross-warp reductions use `FP64`; in the default `run_two_v2.py` runs, `FP32` is retained through the 32-feature warp reduction with `FP64` cross-warp aggregation, and WX runs in `FP64` with exact integer exceedance counts. `run_accuracy_sensitivity.py` compares approximation settings in `FP64` (`200/200` identical 5% decisions across all four models when raising `(L_g, T)` from `(24, 22)` to `(40, 38)` in one sample or raising `L_t` from 3 to 5 in two samples). The two-sample Taylor GPU kernel in `two_engine.py` assumes strictly positive full-sample contrast variances `V_j > 0` for every feature.

All JSON outputs can be regenerated directly from standalone scripts:

| Manuscript Item | Command | Output JSON |
|---|---|---|
| Table 2, Table S1, Figure 1 (Section 5.1) | `python simulation/run_one_v2.py` | `simulation/results_one_v2.json` |
| Table 3, Table S2, Figure 2 (Section 5.2) | `python simulation/run_two_v2.py` | `simulation/results_two_v2.json` |
| Figure 3(a) (Section 5.3, omitting order 1) | `python simulation/run_53_54_v2.py` | `simulation/results_53_54_v2.json` |
| Figure 3(b) & Table S4 (Section 5.3 & S13.3) | `python simulation/run_fig3b_growing.py` | `simulation/results_fig3b_growing.json` |
| Table S3 & diagnostics (Section S13.2, Prop. 4) | `python simulation/run_54_n50.py` | `simulation/results_54_n50.json` |
| `L_g` / `L_t` precision sensitivity (Section S13.1) | `python simulation/run_accuracy_sensitivity.py` | `simulation/results_accuracy_sensitivity.json` |
| Table 4 & S13.4 breast cancer diagnostics | `python real_data/run_gse25066_final.py` | `real_data/results_gse25066_final.json` |
| Section 6 variance ratios, S13.4 deletion-delta & `kappa_hat_q` (CPU) | `python real_data/diagnose_gse25066_supp.py` | stdout summary |

## Data Provenance

- **GSE25066**: Pre-treatment breast cancer microarray profiles from Hatzis et al. (2011, *JAMA*), publicly available from NCBI Gene Expression Omnibus (accession `GSE25066`).
- **GPL96**: Affymetrix HG-U133A platform annotation from NCBI GEO (`GPL96`).
- **Hallmark Gene Sets**: MSigDB 50 Hallmark gene sets from Liberzon et al. (2015, *Cell Systems*).
