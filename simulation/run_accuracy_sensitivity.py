"""Numerical precision sensitivity check for current Section 5.1 & 5.2 simulation designs:
  - One sample: L_g = 24 vs L_g = 40 Gamma quadrature nodes (AR, Factor, Beta, Hetero at n=60, d=500)
  - Two samples: L_t = 3 vs L_t = 5 Taylor series degree (AR, Factor, Beta, Hetero at n1=100, n2=120, d=500)
Reports 5% joint decision agreement and maximum absolute joint p-value difference across 50 reps per model
(200 datasets per setting) using B = 1,000 shared Rademacher draws in FP64.
"""

import json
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
from common import signs, tails, pjoint
from run_one_v2 import make_model as make_one
from run_two_v2 import make_two

REPS_PER_MODEL = 50
B_DRAWS = 1000
MODELS = ("AR", "Factor", "Beta", "Hetero")


def main():
    t0 = time.time()
    out = {"one_sample": {}, "two_sample": {}}

    # 1. One-sample L_g = 24 vs 40 (n=60, d=500, FP64)
    tot_1 = agree_1 = 0
    max_dp_1 = 0.0
    for kind in MODELS:
        ag = 0
        mdp = 0.0
        for r in range(REPS_PER_MODEL):
            x, _, rng_s, _ = make_one(kind, 60, 500, r)
            s = signs(rng_s, B_DRAWS, 60)
            _, lo24 = one_engine.scores(x, s, L=24, lo=True, precision="double")
            _, lo40 = one_engine.scores(x, s, L=40, lo=True, precision="double")
            p24 = pjoint(tails(lo24))
            p40 = pjoint(tails(lo40))
            d24 = int(p24 <= 0.05 + 1e-12)
            d40 = int(p40 <= 0.05 + 1e-12)
            ag += int(d24 == d40)
            mdp = max(mdp, abs(p24 - p40))
        out["one_sample"][kind] = {"reps": REPS_PER_MODEL, "agree": ag, "max_p_diff": round(mdp, 6)}
        tot_1 += REPS_PER_MODEL
        agree_1 += ag
        max_dp_1 = max(max_dp_1, mdp)
    out["one_sample"]["total"] = {"reps": tot_1, "agree": agree_1, "max_p_diff": round(max_dp_1, 6)}
    print(f"One-sample (L_g=24 vs 40, n=60, d=500, FP64): {agree_1}/{tot_1} decisions identical, max|dp|={max_dp_1:.6f}", flush=True)

    # 2. Two-sample L_t = 3 vs 5 (n1=100, n2=120, d=500, FP64)
    tot_2 = agree_2 = 0
    max_dp_2 = 0.0
    for kind in MODELS:
        ag = 0
        mdp = 0.0
        for r in range(REPS_PER_MODEL):
            x, y, _, rng_s, _ = make_two(kind, 100, 120, 500, r)
            sx = signs(rng_s, B_DRAWS, 100)
            sy = signs(rng_s, B_DRAWS, 120)
            _, lo3, _ = two_engine.scores(x, y, sx, sy, L=3, fp=False)
            _, lo5, _ = two_engine.scores(x, y, sx, sy, L=5, fp=False)
            p3 = pjoint(tails(lo3))
            p5 = pjoint(tails(lo5))
            d3 = int(p3 <= 0.05 + 1e-12)
            d5 = int(p5 <= 0.05 + 1e-12)
            ag += int(d3 == d5)
            mdp = max(mdp, abs(p3 - p5))
        out["two_sample"][kind] = {"reps": REPS_PER_MODEL, "agree": ag, "max_p_diff": round(mdp, 6)}
        tot_2 += REPS_PER_MODEL
        agree_2 += ag
        max_dp_2 = max(max_dp_2, mdp)
    out["two_sample"]["total"] = {"reps": tot_2, "agree": agree_2, "max_p_diff": round(max_dp_2, 6)}
    print(f"Two-sample (L_t=3 vs 5, n1=100, n2=120, d=500, FP64): {agree_2}/{tot_2} decisions identical, max|dp|={max_dp_2:.6f}", flush=True)

    out_path = HERE / "results_accuracy_sensitivity.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path} in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
