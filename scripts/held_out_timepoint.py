"""The clock tested on real samples whose time is known.

The time at which a control sample was taken is the one truth that the public
data hold about its position, so this script asks how close the estimated
position comes to it. Every control sample is placed on a path built from the
control samples of the other donors or replicates, in two ways:

    timepoint sampled     the path has every timepoint, the sample's included;
    timepoint held out    the sample's own timepoint is taken out of the path,
                          so its position has to be read between the two
                          neighbouring timepoints. Only interior timepoints
                          can be held out.

The second is the harder and the more telling test, because a perturbed sample
that is displaced in time also lies between sampled timepoints. A path is
straight between its timepoints, so where the real trajectory bends a sample
held out is placed with an error that the design, and not the estimator, sets.

Writes results/held_out_timepoint.csv, one row per control sample and
timepoint, and results/held_out_timepoint_summary.csv, one row per series: the
share of held-out samples placed between their two neighbouring timepoints
and not on one of them, the mean and the mean absolute error in the units of the series and as a share
of the gap between the neighbours, the error of naming the nearer neighbour
instead, and the rank correlation between position and sampling time.

Author: Ariana Rahman
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from tclock import make_path, place
from datasets import comparisons
from run_estimates import OUT, N_GENES


# A held-out sample counts as placed between its neighbouring timepoints when
# it is further than this share of the gap from both of them.
EDGE = 0.02


def path_without(c, unit, times):
    """Control-only path for one unit over the given timepoints."""
    m = c.meta
    keep = m.index[(m.unit != unit) & (m.arm == c.control)]
    ref = np.stack([c.L[keep[m.loc[keep, "time"] == t]].mean(axis=1).values
                    for t in times], axis=1)
    return make_path(ref, times, n_genes=N_GENES)


def control_series(source=comparisons):
    """Each distinct control arm once, with a name for its series."""
    seen = set()
    for c in source():
        key = frozenset(c.meta.index[c.meta.arm == c.control])
        if key in seen:                 # knockouts that share one control arm
            continue
        seen.add(key)
        name = c.accession
        if c.accession == "GSE266618":
            name += " " + c.label.split(" ")[1]
        if c.accession in ("GSE209876", "GSE327348"):
            name += " " + c.control
        yield name, c


def known_time(source=comparisons):
    """One row per control sample and timepoint, with its two positions."""
    rows = []
    for name, c in control_series(source):
        m = c.meta
        controls = m[m.arm == c.control]
        print(f"\n=== {name}: control arm {c.control}, times {c.times}", flush=True)
        for u in sorted(controls.unit.unique()):
            full = path_without(c, u, c.times)
            for k, t in enumerate(c.times):
                s = controls.index[(controls.unit == u) & (controls.time == t)]
                if not len(s):
                    continue
                x = c.L[[s[0]]].values
                row = dict(series=name, control=c.control, unit=u, time=t,
                           time_unit=c.time_unit, span=c.span,
                           position_timepoint_sampled=float(place(full, x)[0][0]))
                if 0 < k < len(c.times) - 1:
                    rest = [v for v in c.times if v != t]
                    row.update(
                        position_timepoint_held_out=float(
                            place(path_without(c, u, rest), x)[0][0]),
                        previous=c.times[k - 1], following=c.times[k + 1],
                        gap=c.times[k + 1] - c.times[k - 1])
                rows.append(row)
    d = pd.DataFrame(rows)
    d["error_sampled"] = d.position_timepoint_sampled - d.time
    d["error_held_out"] = d.position_timepoint_held_out - d.time
    edge = EDGE * d.gap
    d["between_neighbours"] = np.where(
        d.gap.isna(), np.nan,
        (d.position_timepoint_held_out > d.previous + edge)
        & (d.position_timepoint_held_out < d.following - edge))
    d["error_nearest_timepoint"] = np.minimum(d.time - d.previous,
                                              d.following - d.time)
    return d


def by_series(d):
    """One row per series from the table of `known_time`."""
    out = []
    for name, g in d.groupby("series", sort=False):
        h = g.dropna(subset=["position_timepoint_held_out"])
        out.append(dict(
            series=name, time_unit=g.time_unit.iloc[0], n_units=g.unit.nunique(),
            n_timepoints=g.time.nunique(), n_samples=len(g),
            mean_abs_error_sampled=round(float(g.error_sampled.abs().mean()), 3),
            rank_correlation_sampled=round(float(spearmanr(
                g.time, g.position_timepoint_sampled)[0]), 3),
            n_held_out=len(h),
            share_between_neighbours=round(float(h.between_neighbours.mean()), 3),
            mean_error_held_out=round(float(h.error_held_out.mean()), 3),
            mean_abs_error_held_out=round(float(h.error_held_out.abs().mean()), 3),
            mean_abs_error_nearest_timepoint=round(float(
                h.error_nearest_timepoint.mean()), 3),
            mean_abs_error_share_of_gap=round(float(
                (h.error_held_out.abs() / h.gap).mean()), 3),
            rank_correlation_held_out=round(float(spearmanr(
                h.time, h.position_timepoint_held_out)[0]), 3)))
    return pd.DataFrame(out)


if __name__ == "__main__":
    d = known_time()
    d.round(4).to_csv(os.path.join(OUT, "held_out_timepoint.csv"), index=False)
    s = by_series(d)
    s.to_csv(os.path.join(OUT, "held_out_timepoint_summary.csv"), index=False)
    print()
    print(s.T.to_string())
