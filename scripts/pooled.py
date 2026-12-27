"""Combining the two CAR T knockout studies, with the donor as the unit.

One study with three donors has three independent units, and no exact test on
three units can return a p value below 0.25. Combining studies is the only way
to raise the number of units without new data.

Each donor's shift, from results/unit_shifts.csv, is expressed as a fraction of
its own study's trajectory, because the studies cover different lengths of
time. The three knockouts of GSE272885 share one control set, so they are
averaged within each replicate into one value rather than counted three times,
and GSE266618 contributes its CD8 series only, because its CD4 series comes
from the same donors.

Reports the exact sign-flip p value over the six units, and a random-effects
estimate of the size with its heterogeneity, for each choice of timepoints.
Writes results/pooled.csv.

Author: Ariana Rahman
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

from tclock import estimate

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "results")
STUDIES = {"GSE266618": ["GSE266618 CD8 RHOG knockout"],
           "GSE272885": ["GSE272885 NR4A1 knockout", "GSE272885 SOCS3 knockout",
                         "GSE272885 NR4A1+SOCS3 knockout"]}


def pooled(units):
    """Random-effects pooling of study means, DerSimonian and Laird."""
    g = units.groupby("accession").fraction
    means, ses = g.mean().values, (g.std(ddof=1) / np.sqrt(g.size())).values
    w = 1.0 / ses ** 2
    fixed = float(np.sum(w * means) / np.sum(w))
    q = float(np.sum(w * (means - fixed) ** 2))
    dfree = len(means) - 1
    c = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
    tau2 = max(0.0, (q - dfree) / c) if c > 0 else 0.0
    wr = 1.0 / (ses ** 2 + tau2)
    est = float(np.sum(wr * means) / np.sum(wr))
    half = stats.t.ppf(0.975, max(dfree, 1)) * float(np.sqrt(1.0 / np.sum(wr)))
    i2 = max(0.0, 100.0 * (q - dfree) / q) if q > 0 else 0.0
    return est, est - half, est + half, tau2, i2


if __name__ == "__main__":
    shifts = pd.read_csv(os.path.join(OUT, "unit_shifts.csv"))
    rows = []
    for rule in ("all paired timepoints", "after baseline", "late timepoints"):
        s = shifts[(shifts.timepoints == rule)
                   & shifts.dataset.isin(sum(STUDIES.values(), []))]
        units = (s.groupby(["accession", "unit"]).fraction_of_span.mean()
                 .rename("fraction").reset_index())
        r = estimate(units.fraction.values, np.zeros(len(units)))
        est, lo, hi, tau2, i2 = pooled(units)
        rows.append(dict(
            timepoints=rule, n_units=len(units), n_studies=units.accession.nunique(),
            units_behind=int((units.fraction < 0).sum()),
            signflip_p=round(r.p_value, 5), signflip_floor=round(r.p_floor, 5),
            mean_fraction=round(float(units.fraction.mean()), 4),
            pooled_fraction=round(est, 4), ci_low=round(lo, 4),
            ci_high=round(hi, 4), tau2=round(tau2, 6), i2_percent=round(i2, 1)))
        print(f"{rule:<22s} units "
              + ", ".join(f"{v:+.3f}" for v in units.fraction)
              + f" | sign-flip p = {r.p_value:.4g} (floor {r.p_floor:.4g}) | "
              f"random effects {est:+.4f} [{lo:+.4f}, {hi:+.4f}], I2 {i2:.0f}%")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "pooled.csv"), index=False)
