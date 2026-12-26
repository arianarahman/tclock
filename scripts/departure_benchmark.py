"""Does the alignment test separate a delay from a departure where distance cannot?

The residual tells you how far off the trajectory a sample sits. A paired test
on it has essentially no power at six pairs, and against a control-only
reference it is biased positive by construction, which is where the earlier
GSK-J4 claim came from. `tclock.test_departure` replaces the distance with the
agreement in direction between pairs, which noise cannot fake.

This script measures both tests over the same simulated experiments, built from
the real CD8 trajectory, in four situations:

    nothing       the two arms are identical apart from noise
    delay only    the perturbed arm is sampled at a shifted time
    departure     the perturbed arm is pushed off the path, no delay
    both          a delay and a departure together

For each the table reports the false-positive rate or the power of the old
residual test and of the alignment test, against a fair pooled reference and
against a control-only one, so the bias can be seen as well as the power.

Writes results/departure_benchmark.csv.

Author: Ariana Rahman
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from benchmark import load_reference, simulate, BASE_TIMES      # noqa: E402

from tclock import make_path, place, estimate, test_departure   # noqa: E402

OUT = os.path.join(os.path.dirname(HERE), "results")
N_SIM = int(os.environ.get("N_SIM_DEP", 200))
N_GENES = 2000
SEED = 20261226
TIMES = BASE_TIMES


def one_run(L, meta, reference_arms):
    arms = ["Pert", "Ctrl"] if reference_arms == "pooled" else ["Ctrl"]
    res_t, res_c, units = [], [], []
    Vs = []
    for donor in sorted(meta.donor.unique()):
        keep = meta.index[(meta.donor != donor) & meta.arm.isin(arms)]
        ref = np.stack([L[keep[meta.loc[keep, "hours"] == t]].mean(axis=1).values
                        for t in TIMES], axis=1)
        path = make_path(ref, TIMES, n_grid=401, n_genes=N_GENES)
        tc, cc = [], []
        for t in TIMES:
            sel = (meta.donor == donor) & (meta.hours == t)
            tc.append(meta.index[sel & (meta.arm == "Pert")][0])
            cc.append(meta.index[sel & (meta.arm == "Ctrl")][0])
        _, ot = place(path, L[tc].values)
        _, oc = place(path, L[cc].values)
        res_t.extend(ot); res_c.extend(oc)
        units.extend([donor] * len(tc))
        d = test_departure(path, L[tc].values, L[cc].values)
        Vs.append(d)
        # keep the per-donor deviation vectors for a single pooled test
        from tclock.departure import deviation_vectors, _unit
        V = deviation_vectors(path, L[tc].values, L[cc].values)
        Vs[-1] = _unit(V.mean(axis=1, keepdims=True), axis=0)
    V = np.concatenate(Vs, axis=1)
    from tclock.departure import alignment, alignment_p
    a = alignment(V)
    p_align, floor, _ = alignment_p(V, seed=SEED)
    r = estimate(np.array(res_t), np.array(res_c), cluster=np.array(units))
    return r, a, p_align, floor


# Seven donors, because the exact sign-flip floor at three units is 0.25 and no
# test of any kind can return 0.05 there. Seven puts the floor at 0.0156.
N_DONORS = int(os.environ.get("N_DONORS_DEP", 7))

CASES = [
    ("nothing",      0.0,  0.00),
    ("delay only",  -12.0, 0.00),
    ("small departure", 0.0, 0.15),
    ("departure",    0.0,  0.30),
    ("large departure", 0.0, 0.60),
    ("both",        -12.0, 0.30),
]


if __name__ == "__main__":
    mean_t, noise_sd = load_reference()
    only = os.environ.get("DEP_CASES")
    cases = [c for c in CASES if c[0] in only.split(",")] if only else CASES
    refs = os.environ.get("DEP_REFS", "pooled,control").split(",")
    rows = []
    for label, shift, off in cases:
        for ref_mode in refs:
            rng = np.random.default_rng(SEED)
            res_sig = align_sig = 0
            res_vals, align_vals = [], []
            for _ in range(N_SIM):
                L, meta = simulate(mean_t, noise_sd, rng, N_DONORS, TIMES, shift,
                                   1.0, off, shift_sd=5.0)
                r, a, p_align, floor = one_run(L, meta, ref_mode)
                res_sig += int(r.p_value <= 0.05)
                align_sig += int(p_align <= 0.05)
                res_vals.append(r.shift)
                align_vals.append(a)
            row = dict(case=label, true_shift=shift, true_off_path=off,
                       reference=ref_mode, n_donors=N_DONORS, n_sim=N_SIM,
                       mean_residual_difference=round(float(np.mean(res_vals)), 4),
                       residual_test_rate=round(res_sig / N_SIM, 3),
                       mean_alignment=round(float(np.mean(align_vals)), 4),
                       alignment_test_rate=round(align_sig / N_SIM, 3),
                       floor=round(float(floor), 4))
            rows.append(row)
            print(f"{label:<11s} {ref_mode:<8s} residual "
                  f"{row['mean_residual_difference']:+.4f} rate "
                  f"{row['residual_test_rate']:.2f} | alignment "
                  f"{row['mean_alignment']:+.3f} rate "
                  f"{row['alignment_test_rate']:.2f}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "departure_benchmark.csv"),
                              index=False)
    print(f"\nwrote {os.path.join(OUT, 'departure_benchmark.csv')}")
