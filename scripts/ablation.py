"""Ablation: two parts of the procedure, each switched off in turn.

The other parts of the procedure are varied elsewhere: the unit of replication
and the reference arms in run_estimates.py, the number of genes there as well,
and the interpolation, the correlation, the input and the choice of genes in
compare_raptor.py. Two parts are not, and this script removes each of them
while everything else stays as in the primary analysis:

    path not held out          the path on which a donor's samples are placed
                               is built from every donor, its own included
    no centring within donor   expression is centred per gene and not within
                               each donor or replicate

Both are run on the twelve comparisons of the primary analysis and on the five
shifts known by design of known_shift.py, where the answer is known.

Writes results/ablation.csv.

Author: Ariana Rahman
"""
import os
from dataclasses import replace

import numpy as np
import pandas as pd

from tclock import make_path, place, estimate
from datasets import comparisons
from run_estimates import OUT, N_GENES, place_all, pair_up
from known_shift import constructions

VARIANTS = ("as in the primary analysis", "path not held out",
            "no centring within donor")


def place_on_one_path(c):
    """Every sample on one path built from all units, both arms pooled."""
    m = c.meta
    keep = m.index[m.arm.isin([c.treated, c.control])]
    ref = np.stack([c.L[keep[m.loc[keep, "time"] == t]].mean(axis=1).values
                    for t in c.times], axis=1)
    path = make_path(ref, c.times, n_genes=N_GENES)
    position, residual = place(path, c.L.values)
    return m.join(pd.DataFrame(dict(position=position, residual=residual),
                               index=c.L.columns))


def without_donor_centring(c):
    """The comparison with expression centred per gene only."""
    L = np.log2(c.cpm + 1)
    return replace(c, L=L.sub(L.mean(axis=1), axis=0))


def placed(c, variant):
    if variant == "path not held out":
        return place_on_one_path(c)
    if variant == "no centring within donor":
        return place_all(without_donor_centring(c), "pooled")
    return place_all(c, "pooled")


def run():
    todo = [("primary", c, np.nan) for c in comparisons()]
    todo += [("shift known by design", c, true) for c, true in constructions()]
    rows = []
    for group, c, true in todo:
        print(f"\n=== {c.label}", flush=True)
        for variant in VARIANTS:
            a = pair_up(c, placed(c, variant))
            r = estimate(a.treated.values, a.control.values, cluster=a.unit.values)
            rows.append(dict(
                set=group, dataset=c.label, time_unit=c.time_unit,
                true_shift=true, variant=variant, n_units=r.n_units,
                n_pairs=r.n_pairs, shift=round(r.shift, 4),
                ci_low=round(r.ci_low, 4), ci_high=round(r.ci_high, 4),
                same_direction=r.same_direction, p_value=round(r.p_value, 6),
                p_floor=round(r.p_floor, 6),
                recovered=round(r.shift / true, 3) if true == true else np.nan))
            print(f"  {variant:<28s} {r}", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    d = run()
    target = os.path.join(OUT, "ablation.csv")
    d.to_csv(target, index=False)
    print(f"\nwrote {target}")
