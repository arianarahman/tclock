"""Whether sequencing depth limits the estimate: binomial thinning of GSE266618.

Every count in the CD8 arm of GSE266618 is thinned binomially to a fraction of
its depth and the whole analysis is rerun from the thinned counts, with the
donor as the unit. The gene filter is fixed at the full-depth set, so a thinned
run differs from the full one in depth alone. Each fraction is thinned several
times; the table gives the mean estimate and interval over those draws and how
many of them gave an interval excluding zero, for every paired timepoint and
for the later ones. Writes results/read_depth.csv.

Author: Ariana Rahman
"""
import os

import numpy as np
import pandas as pd

from tclock import estimate
from datasets import Comparison, gse266618_counts
from run_estimates import OUT, place_all, pair_up, rules

SEED = 20261226
FRACTIONS = [1.0, 0.1, 0.03, 0.01, 0.003, 0.001]
N_DRAWS = 5


def load():
    counts, d = gse266618_counts()
    meta = d[d.cell == "CD8"]
    counts = counts[meta.index]
    cpm = counts / counts.sum() * 1e6
    return counts.loc[(cpm > 1).sum(axis=1) >= 3], meta


def comparison(counts, meta):
    L = np.log2(counts / counts.sum() * 1e6 + 1)
    L = L.sub(L.mean(axis=1), axis=0)
    L = L.T.groupby(meta.unit).transform(lambda z: z - z.mean()).T
    return Comparison("GSE266618 CD8 RHOG knockout", "GSE266618", L, meta,
                      sorted(meta.time.unique()), "RHOG", "Ctrl", "hours",
                      baseline=0.0, late=[72.0, 168.0])


if __name__ == "__main__":
    counts, meta = load()
    rng = np.random.default_rng(SEED)
    rows = []
    for f in FRACTIONS:
        draws = {}
        depths = []
        for _ in range(1 if f == 1.0 else N_DRAWS):
            thin = counts if f == 1.0 else pd.DataFrame(
                rng.binomial(counts.values.astype(np.int64), f),
                index=counts.index, columns=counts.columns)
            depths.append(float(thin.sum().median()))
            c = comparison(thin, meta)
            pairs = pair_up(c, place_all(c))
            for rule, times in rules(c, pairs).items():
                p = pairs[pairs.time.isin(times)]
                draws.setdefault(rule, []).append(
                    estimate(p.treated.values, p.control.values,
                             cluster=p.unit.values))
        for rule, rs in draws.items():
            rows.append(dict(
                fraction=f, median_reads=int(round(np.mean(depths))),
                timepoints=rule, draws=len(rs),
                shift=round(float(np.mean([r.shift for r in rs])), 2),
                ci_low=round(float(np.mean([r.ci_low for r in rs])), 2),
                ci_high=round(float(np.mean([r.ci_high for r in rs])), 2),
                intervals_excluding_zero=int(sum(r.ci_high < 0 or r.ci_low > 0
                                                 for r in rs)),
                pairs_same_direction=round(float(np.mean(
                    [r.same_direction for r in rs])), 1),
                n_pairs=rs[0].n_pairs, n_units=rs[0].n_units))
            r = rows[-1]
            print(f"{f:>6.3f} {r['median_reads']:>11,d} reads  {rule:<22s} "
                  f"{r['shift']:+7.2f} h [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]  "
                  f"{r['intervals_excluding_zero']}/{r['draws']} intervals exclude "
                  f"zero", flush=True)
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "read_depth.csv"), index=False)
