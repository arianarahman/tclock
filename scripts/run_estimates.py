"""The shift in position for every comparison, with the donor as the unit.

Every sample is placed on a reference path built without its own donor or
replicate. The paired differences are then summarised under each choice a
reader might make, so that none of them is hidden:

    reference    both arms pooled, or the control arm alone
    timepoints   every timepoint at which both arms were sampled; those after a
                 baseline taken before the stimulus began; and, for the two
                 CAR T studies, the later timepoints of the secondary analysis
    units        the donor or replicate, or the pair
    genes        2000 by default; 200, 500 and 5000 for the pooled reference

Writes results/estimates.csv, results/per_timepoint.csv (the mean difference
at each timepoint) and results/unit_shifts.csv (one shift per donor).

Author: Ariana Rahman
"""
import os
import sys

import numpy as np
import pandas as pd

from tclock import make_path, place, estimate
from datasets import comparisons, gse231458

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "results")
N_GENES = 2000
OTHER_GENE_NUMBERS = [200, 500, 5000]


def held_out_path(c, unit, reference_arms="pooled", n_genes=N_GENES):
    """The reference path for one unit, built from every other unit."""
    arms = [c.treated, c.control] if reference_arms == "pooled" else [c.control]
    m = c.meta
    keep = m.index[(m.unit != unit) & m.arm.isin(arms)]
    ref = np.stack([c.L[keep[m.loc[keep, "time"] == t]].mean(axis=1).values
                    for t in c.times], axis=1)
    return make_path(ref, c.times, n_genes=n_genes)


def place_all(c, reference_arms="pooled", n_genes=N_GENES):
    """Position and residual of each sample on a path built without its unit."""
    m, rows = c.meta, []
    for u in sorted(m.unit.unique()):
        path = held_out_path(c, u, reference_arms, n_genes)
        cols = list(m.index[m.unit == u])
        position, residual = place(path, c.L[cols].values)
        rows.append(pd.DataFrame(dict(position=position, residual=residual),
                                 index=cols))
    return m.join(pd.concat(rows))


def pair_up(c, placed):
    """One row per unit and timepoint at which both arms were sampled."""
    rows = []
    for u in sorted(placed.unit.unique()):
        for t in c.times:
            sel = (placed.unit == u) & (placed.time == t)
            a, b = placed[sel & (placed.arm == c.treated)], placed[sel & (placed.arm == c.control)]
            if len(a) and len(b):
                rows.append(dict(unit=u, time=t,
                                 treated=a.position.iloc[0],
                                 control=b.position.iloc[0],
                                 treated_residual=a.residual.iloc[0],
                                 control_residual=b.residual.iloc[0]))
    return pd.DataFrame(rows)


def rules(c, pairs):
    """Named sets of timepoints over which to average the paired differences."""
    out = {"all paired timepoints": sorted(pairs.time.unique())}
    if c.baseline is not None:
        out["after baseline"] = [t for t in out["all paired timepoints"]
                                 if t != c.baseline]
    if c.late:
        out["late timepoints"] = list(c.late)
    return out


def summarise(c, pairs, reference, n_genes, rows):
    for rule, times in rules(c, pairs).items():
        p = pairs[pairs.time.isin(times)]
        for stat, a, b in (("position", p.treated, p.control),
                           ("residual", p.treated_residual, p.control_residual)):
            for units, cluster in (("donor", p.unit.values), ("pair", None)):
                r = estimate(a.values, b.values, cluster=cluster)
                rows.append(dict(
                    dataset=c.label, accession=c.accession,
                    reference=reference, timepoints=rule,
                    pair_times=", ".join(f"{t:g}" for t in times),
                    statistic=stat, units=units, n_genes=n_genes,
                    time_unit=c.time_unit, span=c.span,
                    shift=round(r.shift, 4), ci_low=round(r.ci_low, 4),
                    ci_high=round(r.ci_high, 4), n_pairs=r.n_pairs,
                    n_units=r.n_units, same_direction=r.same_direction,
                    p_value=round(r.p_value, 6), p_floor=round(r.p_floor, 6)))
                if stat == "position" and units == "donor" and n_genes == N_GENES:
                    print(f"  {reference:<8s} {rule:<22s} {r}", flush=True)


def run(todo):
    """Every summary for the comparisons in `todo`, as three tables."""
    rows, by_time, by_unit = [], [], []
    for c in todo:
        print(f"\n=== {c.label}: {c.L.shape[0]} genes, {c.L.shape[1]} samples, "
              f"{c.meta.unit.nunique()} units, times {c.times} {c.time_unit}",
              flush=True)
        for reference in ("pooled", "control"):
            placed = place_all(c, reference)
            pairs = pair_up(c, placed)
            summarise(c, pairs, reference, N_GENES, rows)
            if reference != "pooled":
                continue
            d = pairs.assign(diff=pairs.treated - pairs.control)
            ends = (c.times[0], c.times[-1])
            for t, g in d.groupby("time"):
                by_time.append(dict(
                    dataset=c.label, time=t, time_unit=c.time_unit,
                    n_units=len(g), mean_difference=round(g["diff"].mean(), 4),
                    sd=round(g["diff"].std(ddof=1), 4),
                    same_direction_as_mean=int((np.sign(g["diff"])
                                                == np.sign(g["diff"].mean())).sum()),
                    control_position=round(g.control.mean(), 3),
                    treated_position=round(g.treated.mean(), 3),
                    at_an_end=round(float(np.isin(
                        np.r_[g.treated.values, g.control.values], ends).mean()), 3)))
            for rule, times in rules(c, pairs).items():
                for u, g in d[d.time.isin(times)].groupby("unit"):
                    by_unit.append(dict(dataset=c.label, accession=c.accession,
                                        timepoints=rule, unit=u,
                                        shift=round(g["diff"].mean(), 4),
                                        fraction_of_span=round(g["diff"].mean() / c.span, 5)))
        for n in OTHER_GENE_NUMBERS:
            summarise(c, pair_up(c, place_all(c, "pooled", n)), "pooled", n, rows)
    return pd.DataFrame(rows), pd.DataFrame(by_time), pd.DataFrame(by_unit)


if __name__ == "__main__":
    only = sys.argv[1:] or None
    todo = list(comparisons(only)) + ([] if only else list(gse231458(False)))
    estimates, by_time, by_unit = run(todo)
    os.makedirs(OUT, exist_ok=True)
    if only is None:
        estimates.to_csv(os.path.join(OUT, "estimates.csv"), index=False)
        by_time.to_csv(os.path.join(OUT, "per_timepoint.csv"), index=False)
        by_unit.to_csv(os.path.join(OUT, "unit_shifts.csv"), index=False)
        print("\nwrote estimates.csv, per_timepoint.csv and unit_shifts.csv")
