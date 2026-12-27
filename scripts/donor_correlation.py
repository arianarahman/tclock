"""Do pairs from one donor share that donor's response? The real-data check.

The case for taking the donor as the unit rests on paired differences from one
donor being correlated. This script measures that correlation in the three
experiments with six or more donors, where it can be estimated.

For each experiment the paired differences in position are centred within
timepoint, so that a shift which grows over time is not mistaken for a donor
effect. The intraclass correlation of what is left is the share of its
variance that belongs to the donor. Its p value comes from permuting donors
within each timepoint, which is exact under the hypothesis that a donor's pairs
are unrelated. The table also gives the width of the 95% interval with the pair
and with the donor as the unit.

Writes results/donor_correlation.csv.

Author: Ariana Rahman
"""
import os

import numpy as np
import pandas as pd

from tclock import estimate
from datasets import comparisons
from run_estimates import OUT, place_all, pair_up

SEED = 20261226
N_PERM = 20000
MIN_DONORS = 6


def differences(c):
    """One row per pair: donor, time and the difference in position."""
    p = pair_up(c, place_all(c))
    return pd.DataFrame(dict(donor=p.unit, time=p.time,
                             diff=p.treated - p.control))


def between_donor_ms(d):
    g = d.groupby("donor").resid
    return float((g.size() * (g.mean() - d.resid.mean()) ** 2).sum()
                 / (d.donor.nunique() - 1))


def icc(d, rng):
    d = d.assign(resid=d["diff"] - d.groupby("time")["diff"].transform("mean"))
    k, n, t = d.donor.nunique(), len(d), d.time.nunique()
    sizes = d.groupby("donor").size()
    msb = between_donor_ms(d)
    within = float(((d.resid - d.groupby("donor").resid.transform("mean")) ** 2).sum())
    msw = within / (n - k - (t - 1))
    n0 = (n - (sizes ** 2).sum() / n) / (k - 1)
    value = (msb - msw) / (msb + (n0 - 1) * msw)
    hits = 0
    for _ in range(N_PERM):
        shuffled = d.assign(resid=d.groupby("time").resid.transform(
            lambda z: rng.permutation(z.values)))
        hits += between_donor_ms(shuffled) >= msb - 1e-12
    return float(value), (hits + 1) / (N_PERM + 1)


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    rows = []
    for c in comparisons():
        if c.meta.unit.nunique() < MIN_DONORS:
            continue
        d = differences(c)
        value, p = icc(d, rng)
        pairs = estimate(d["diff"].values, np.zeros(len(d)))
        donors = estimate(d["diff"].values, np.zeros(len(d)),
                          cluster=d.donor.values)
        rows.append(dict(dataset=c.label, n_donors=d.donor.nunique(),
                         n_pairs=len(d), intraclass_correlation=round(value, 3),
                         permutation_p=round(p, 5),
                         width_pairs_as_units=round(pairs.ci_high - pairs.ci_low, 3),
                         width_donor_as_unit=round(donors.ci_high - donors.ci_low, 3)))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "donor_correlation.csv"),
                              index=False)
