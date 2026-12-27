"""Interval coverage and false positives against the correlation within a donor.

Every simulated donor responds to the perturbation with its own shift, drawn
around the mean with a given spread. A spread of zero makes a donor's pairs
independent of one another; a larger spread makes them share more. For each
spread, with a true mean shift of twelve hours and with none, and with three
and six donors, the script measures over many simulated experiments:

    the intraclass correlation of the paired differences, estimated exactly as
    donor_correlation.py estimates it in real data;
    how often a nominal 95% interval contains the estimator's expected value,
    for a t interval on donor means and for four intervals that take the pairs
    as independent (t, percentile bootstrap, BCa bootstrap, and the interval
    that inverts the sign-flip test);
    the mean width of the two t intervals and how often each excludes zero;
    how often the exact sign-flip test returns p <= 0.05, with the pair and
    with the donor as the unit.

The target of the intervals is the estimator's own expected value and not the
simulated shift, because the two differ (see recovery.py) and an interval can
only be asked to cover what the estimator estimates. Pairs at 0 h are left out,
because a delay cannot precede the stimulus. Cells run in parallel when N_PROC
is set. Writes results/coverage_sweep.csv.

Author: Ariana Rahman
"""
import os

import numpy as np
import pandas as pd

from tclock import estimate, CI_METHODS
import simulate as B
import recovery as R

OUT = B.OUT
N_SIM = int(os.environ.get("N_SIM_SWEEP", 400))
N_BOOT = 2000
SPREADS = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 10.0]
DONORS = [3, 6]
SHIFTS = [-12.0, 0.0]
OTHER_INTERVALS = ["percentile", "bca", "permutation"]


def intraclass(w):
    """Share of the variance of time-centred differences that is the donor's."""
    r = w["diff"] - w.groupby("hours")["diff"].transform("mean")
    k, n, t = w.donor.nunique(), len(w), w.hours.nunique()
    m = n / k
    means = r.groupby(w.donor).mean()
    msb = float(m * (means ** 2).sum() / (k - 1))
    msw = float(((r - r.groupby(w.donor).transform("mean")) ** 2).sum()
                / (n - k - (t - 1)))
    return (msb - msw) / (msb + (m - 1) * msw)


def run_cell(args):
    n_donors, spread, shift, mean_t, noise_sd = args
    rng = np.random.default_rng(B.SEED)
    times = B.BASE_TIMES
    pairs, donors, iccs, other = [], [], [], {m: [] for m in OTHER_INTERVALS}
    for _ in range(N_SIM):
        L, meta = B.simulate(mean_t, noise_sd, rng, n_donors, times, shift,
                             donor_spread=spread)
        w, _ = R.placements(L, meta, times)
        w = w[w.hours > 0]
        d = (w.Pert - w.Ctrl).values
        pairs.append(estimate(w.Pert.values, w.Ctrl.values))
        donors.append(estimate(w.Pert.values, w.Ctrl.values,
                               cluster=w.donor.values))
        iccs.append(intraclass(w))
        for m in OTHER_INTERVALS:
            other[m].append(CI_METHODS[m](d, n_boot=N_BOOT)
                            if m != "permutation" else CI_METHODS[m](d))
    target = float(np.mean([r.shift for r in pairs]))

    def cover(rs):
        return float(np.mean([r.ci_low <= target <= r.ci_high for r in rs]))

    def width(rs):
        return float(np.mean([r.ci_high - r.ci_low for r in rs]))

    def excludes_zero(rs):
        return float(np.mean([r.ci_low > 0 or r.ci_high < 0 for r in rs]))

    def rejects(rs):
        return float(np.mean([r.p_value <= 0.05 for r in rs]))

    row = dict(n_donors=n_donors, pairs_per_donor=len(times) - 1,
               donor_spread_h=spread, true_shift=shift,
               target=round(target, 2),
               intraclass_correlation=round(float(np.mean(iccs)), 3),
               coverage_donor_as_unit=round(cover(donors), 3),
               coverage_pairs_as_units=round(cover(pairs), 3),
               width_donor_as_unit=round(width(donors), 2),
               width_pairs_as_units=round(width(pairs), 2),
               excludes_zero_donor_as_unit=round(excludes_zero(donors), 3),
               excludes_zero_pairs_as_units=round(excludes_zero(pairs), 3),
               signflip_rejects_donor_as_unit=round(rejects(donors), 3),
               signflip_rejects_pairs_as_units=round(rejects(pairs), 3))
    for m in OTHER_INTERVALS:
        row[f"coverage_pairs_{m}"] = round(float(np.mean(
            [lo <= target <= hi for lo, hi in other[m]])), 3)
    row["n_sim"] = N_SIM
    print(row, flush=True)
    return row


if __name__ == "__main__":
    mean_t, noise_sd = B.load_reference()
    todo = [(n, s, shift, mean_t, noise_sd)
            for shift in SHIFTS for n in DONORS for s in SPREADS]
    n_proc = min(int(os.environ.get("N_PROC", 1)), len(todo))
    if n_proc > 1:
        from multiprocessing import Pool
        with Pool(n_proc) as pool:
            rows = pool.map(run_cell, todo, chunksize=1)
    else:
        rows = [run_cell(t) for t in todo]
    out = pd.DataFrame(rows).sort_values(["true_shift", "n_donors",
                                          "donor_spread_h"])
    out.to_csv(os.path.join(OUT, "coverage_sweep.csv"), index=False)
    print(f"wrote {os.path.join(OUT, 'coverage_sweep.csv')}")
