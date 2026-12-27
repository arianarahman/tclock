"""A paired test on distance from the path against the test on direction.

The residual says how far off the trajectory a sample sits. This script runs a
paired test on the difference in residual between the arms, and the direction
test of `tclock.test_departure`, over the same simulated experiments. Seven
donors, so that the exact floor of both tests is 0.0156. Seven situations:

    identical arms           no difference of any kind between the arms
    timing differs by donor  each donor's perturbed arm is early or late by its
                             own amount, with no shift on average
    delay                    the perturbed arm is twelve hours behind on average
    departure 0.1            the perturbed arm is moved off the path by 0.1 of
                             the distance the trajectory covers in twelve hours
    departure 0.2            the same, by 0.2
    delay and departure      twelve hours behind and a departure of 0.2
    delay, unsampled bend    twelve hours behind, with the 24 hour timepoint
                             left out of the design, so that the trajectory
                             bends between two sampled timepoints and a delayed
                             sample lies outside what the path spans

For each it reports how often each test rejects at 0.05, against a pooled
reference and against a control-only one. Cases run in parallel when N_PROC is
set. Writes results/departure_benchmark.csv.

Author: Ariana Rahman
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from simulate import (load_reference, simulate, BASE_TIMES,     # noqa: E402
                      DONOR_SPREAD, N_GRID)

from tclock import make_path, place, estimate                   # noqa: E402
from tclock.departure import (deviation_vectors, alignment,     # noqa: E402
                              alignment_p, _unit)

OUT = os.path.join(os.path.dirname(HERE), "results")
N_SIM = int(os.environ.get("N_SIM_DEP", 300))
N_GENES = 2000
SEED = 20261226


def one_run(L, meta, reference_arms, TIMES=BASE_TIMES):
    """Both tests on one simulated experiment, with the donor as the unit."""
    arms = ["Pert", "Ctrl"] if reference_arms == "pooled" else ["Ctrl"]
    res_t, res_c, units, per_donor = [], [], [], []
    for donor in sorted(meta.donor.unique()):
        keep = meta.index[(meta.donor != donor) & meta.arm.isin(arms)]
        ref = np.stack([L[keep[meta.loc[keep, "hours"] == t]].mean(axis=1).values
                        for t in TIMES], axis=1)
        path = make_path(ref, TIMES, n_grid=N_GRID, n_genes=N_GENES)
        tc, cc = [], []
        for t in TIMES:
            sel = (meta.donor == donor) & (meta.hours == t)
            tc.append(meta.index[sel & (meta.arm == "Pert")][0])
            cc.append(meta.index[sel & (meta.arm == "Ctrl")][0])
        _, ot = place(path, L[tc].values)
        _, oc = place(path, L[cc].values)
        res_t.extend(ot)
        res_c.extend(oc)
        units.extend([donor] * len(tc))
        # each donor's path is its own and keeps its own genes, so its
        # deviation vectors are written into the space of all genes, averaged
        # here, and the donors brought together afterwards gene by gene
        V = deviation_vectors(path, L[tc].values, L[cc].values, all_genes=True)
        per_donor.append(_unit(V.mean(axis=1, keepdims=True), axis=0))
    V = np.concatenate(per_donor, axis=1)
    a = alignment(V)
    p_align, floor, _ = alignment_p(V, seed=SEED)
    r = estimate(np.array(res_t), np.array(res_c), cluster=np.array(units))
    return r, a, p_align, floor


# Seven donors, because the exact sign-flip floor at three units is 0.25 and no
# test of any kind can return 0.05 there. Seven puts the floor at 0.0156.
N_DONORS = int(os.environ.get("N_DONORS_DEP", 7))

# label, mean shift in hours, departure, spread of the donors' own shifts
CASES = [
    ("identical arms",            0.0, 0.0, 0.0),
    ("timing differs by donor",   0.0, 0.0, DONOR_SPREAD),
    ("delay",                   -12.0, 0.0, DONOR_SPREAD),
    ("departure 0.1",             0.0, 0.1, DONOR_SPREAD),
    ("departure 0.2",             0.0, 0.2, DONOR_SPREAD),
    ("delay and departure",     -12.0, 0.2, DONOR_SPREAD),
    ("delay, unsampled bend",   -12.0, 0.0, DONOR_SPREAD),
]
SAMPLED = {"delay, unsampled bend": np.array([0.0, 72.0, 168.0, 240.0])}


def run_case(args):
    (label, shift, off, shift_sd), ref_mode, mean_t, noise_sd = args
    rng = np.random.default_rng(SEED)
    times = SAMPLED.get(label, BASE_TIMES)
    res_sig = align_sig = 0
    res_vals, align_vals = [], []
    floor = np.nan
    for _ in range(N_SIM):
        L, meta = simulate(mean_t, noise_sd, rng, N_DONORS, times, shift,
                           departure=off, donor_spread=shift_sd)
        r, a, p_align, floor = one_run(L, meta, ref_mode, times)
        res_sig += int(r.p_value <= 0.05)
        align_sig += int(p_align <= 0.05)
        res_vals.append(r.shift)
        align_vals.append(a)
    row = dict(case=label, true_shift=shift, departure=off,
               donor_spread_h=shift_sd,
               sampled_at=", ".join(f"{t:g}" for t in times),
               reference=ref_mode, n_donors=N_DONORS,
               n_sim=N_SIM,
               mean_residual_difference=round(float(np.mean(res_vals)), 4),
               residual_test_rate=round(res_sig / N_SIM, 3),
               mean_alignment=round(float(np.mean(align_vals)), 4),
               alignment_test_rate=round(align_sig / N_SIM, 3),
               floor=round(float(floor), 4))
    print(f"{label:<24s} {ref_mode:<8s} distance "
          f"{row['mean_residual_difference']:+.4f} rate "
          f"{row['residual_test_rate']:.3f} | direction "
          f"{row['mean_alignment']:+.3f} rate "
          f"{row['alignment_test_rate']:.3f}", flush=True)
    return row


if __name__ == "__main__":
    mean_t, noise_sd = load_reference()
    only = os.environ.get("DEP_CASES")
    cases = [c for c in CASES if c[0] in only.split(";")] if only else CASES
    refs = os.environ.get("DEP_REFS", "pooled,control").split(",")
    todo = [(c, ref, mean_t, noise_sd) for c in cases for ref in refs]
    n_proc = min(int(os.environ.get("N_PROC", 1)), len(todo))
    if n_proc > 1:
        from multiprocessing import Pool
        with Pool(n_proc) as pool:
            rows = pool.map(run_case, todo, chunksize=1)
    else:
        rows = [run_case(t) for t in todo]
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "departure_benchmark.csv"),
                              index=False)
    print(f"\nwrote {os.path.join(OUT, 'departure_benchmark.csv')}")
