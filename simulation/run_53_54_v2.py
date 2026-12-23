"""Production GPU simulation for Section 5.3 Figure 3(a) (omitting order 1 at n=120, d=10,000)."""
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

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import one_engine
from common import gen, signs, tails, pjoint


def run_sec53_panel_a():
    """Panel (a): Omitting order 1 under I_d at n=120, d=10,000, uniform shift theta_j = a / sqrt(d)."""
    n, d, B = 120, 10000, 1000
    amps = [0.0, 1.0, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]
    cols = {"A6": [0, 1, 2, 3, 4, 5, 6], "A6_no1": [1, 2, 3, 4, 5, 6], "U1": [0], "Max": [6]}
    out = {}
    print("\n=== SEC 5.3 PANEL (a): Omitting order 1 (I_d, n=120, d=10,000) ===", flush=True)
    for a in amps:
        reps = 2000 if a == 0.0 else 1000
        acc = {m: 0 for m in cols}
        shift_val = a / math.sqrt(n * d)
        t0 = time.time()
        for r in range(reps):
            rng = gen(51, 501, n, d, r)
            x = rng.standard_normal((n, d)) + shift_val
            s = signs(gen(52, 501, n, d, r), B, n)
            raw, _ = one_engine.scores(x, s, lo=False)
            z = tails(raw)
            for m, idx in cols.items():
                acc[m] += int(pjoint(z[:, idx]) <= 0.05 + 1e-12)
        out[str(a)] = {m: round(100.0 * acc[m] / reps, 2) for m in cols}
        print(
            f"  a={a:4.1f} ({reps} reps, {time.time()-t0:.1f}s) | "
            + " ".join(f"{m}={out[str(a)][m]:5.2f}" for m in cols),
            flush=True,
        )
    return out


def main():
    t_all = time.time()
    p_a = run_sec53_panel_a()
    out_path = HERE / "results_53_54_v2.json"
    out_path.write_text(json.dumps({"panel_a": p_a}, indent=2), encoding="utf-8")
    print(f"\nFigure 3(a) DONE in {time.time()-t_all:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
