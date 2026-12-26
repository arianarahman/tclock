"""Which interval method actually reaches 95% coverage at these sample sizes.

The percentile bootstrap used in the first run of the benchmark covers far less
than its nominal level at six pairs. This script simulates the same way the
benchmark does and measures, for each interval method, how often the interval
contains the quantity the estimator is targeting, plus the mean width.

The target is the estimator's own expected value, not the injected shift,
because the estimator is known to shrink towards zero; coverage of the injected
shift is reported by benchmark.py and is a separate question.

Writes results/ci_coverage.csv.

Author: Ariana Rahman
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchmark as B                                    # noqa: E402
from tclock import CI_METHODS                            # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "results")
N_SIM = int(os.environ.get("N_SIM", 200))
N_BOOT = int(os.environ.get("N_BOOT", 2000))
LEVEL = 0.95


def interval(name, d):
    fn = CI_METHODS[name]
    if name in ("percentile", "bca"):
        return fn(d, level=LEVEL, n_boot=N_BOOT)
    return fn(d, level=LEVEL)


def main():
    B.N_SIM, B.N_BOOT = N_SIM, N_BOOT
    mean_t, noise_sd = B.load_reference()
    rows = []
    settings = [dict(n_donors=3, n_times=5, shift=-12.0),
                dict(n_donors=3, n_times=4, shift=-12.0),
                dict(n_donors=4, n_times=5, shift=-12.0),
                dict(n_donors=6, n_times=5, shift=-12.0),
                dict(n_donors=3, n_times=5, shift=-6.0)]
    for s in settings:
        times = {4: np.array([0.0, 24.0, 72.0, 168.0]),
                 5: B.BASE_TIMES}[s["n_times"]]
        rng = np.random.default_rng(B.SEED)
        diffs, ests = [], []
        donor_of_pair = np.repeat(np.arange(s["n_donors"]), len(times))
        for _ in range(N_SIM):
            L, meta = B.simulate(mean_t, noise_sd, rng, s["n_donors"], times,
                                 s["shift"], 1.0, 0.0, shift_sd=5.0)
            r = B.one_run(L, meta, times)
            diffs.append(r.differences)
            ests.append(r.shift)
        target = float(np.mean(ests))
        n_pairs = s["n_donors"] * len(times)
        for name in ("percentile", "bca", "t", "permutation",
                     "t + donor clusters", "permutation + donor clusters"):
            clustered = name.endswith("clusters")
            base = name.split(" ")[0]
            cov, widths, infinite = 0, [], 0
            for d in diffs:
                dd = (np.array([d[donor_of_pair == u].mean()
                                for u in range(s["n_donors"])])
                      if clustered else d)
                lo, hi = interval(base, dd)
                if not np.isfinite(lo) or not np.isfinite(hi):
                    infinite += 1
                    cov += 1          # an infinite interval does contain it
                    continue
                cov += int(lo <= target <= hi)
                widths.append(hi - lo)
            rows.append(dict(n_pairs=n_pairs, n_donors=s["n_donors"],
                             n_times=s["n_times"], shift=s["shift"],
                             method=name, coverage=round(cov / N_SIM, 3),
                             mean_width=(round(float(np.mean(widths)), 2)
                                         if widths else None),
                             infinite=infinite, target=round(target, 2),
                             n_sim=N_SIM))
            print(f"{n_pairs:>3d} pairs  shift {s['shift']:+6.1f}  "
                  f"{name:<12s} coverage {cov / N_SIM:.3f}  "
                  f"width {np.mean(widths) if widths else float('nan'):6.2f}"
                  f"{'  (' + str(infinite) + ' infinite)' if infinite else ''}",
                  flush=True)
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "ci_coverage.csv"), index=False)
    print(f"\nwrote {os.path.join(OUT, 'ci_coverage.csv')}")


if __name__ == "__main__":
    main()
