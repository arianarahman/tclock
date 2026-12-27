"""What the replicate numbers of three series carry, and what rests on them.

GSE272885, GSE305767 and GSE209876 identify a replicate by a number that recurs
in both arms and at every timepoint. The analysis takes samples with the same
number as one unit. This script asks two things of each series:

    do the numbers track something?
        Each sample's deviation from the mean of its arm and timepoint is
        compared between samples of different cells of the design. If a number
        names one preparation, samples that share it are more alike than
        samples that do not. The null permutes the numbers within every arm
        and timepoint.

    does the result depend on them?
        The whole analysis, from centring to interval, is repeated with the
        numbers permuted at random within every arm and timepoint.

GSE266618 and GSE165998, whose sample sheets name donors, are run through the
first question for comparison.

Writes results/replicate_labels.csv (the first question) and
results/replicate_relabelled.csv (the second).

Author: Ariana Rahman
"""
import os
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd

from tclock import estimate
from datasets import comparisons
from run_estimates import OUT, place_all, pair_up

SEED = 20261227
N_PERM = 9999
N_RELABEL = 1000
NUMBERED = ("GSE272885", "GSE305767", "GSE209876")
NAMED = ("GSE266618", "GSE165998")


def log_expression(cpm):
    """log2(CPM + 1), centred per gene only."""
    L = np.log2(cpm + 1)
    return L.sub(L.mean(axis=1), axis=0)


def whole_series(parts):
    """CPM and sample sheet of a series, every arm once, on the shared genes."""
    genes = sorted(set.intersection(*(set(c.cpm.index) for c in parts)))
    cpm = pd.concat([c.cpm.loc[genes] for c in parts], axis=1)
    meta = pd.concat([c.meta for c in parts])
    return (cpm.loc[:, ~cpm.columns.duplicated()],
            meta[~meta.index.duplicated()])


def label_agreement(cpm, m, rng):
    """Mean cosine between deviations: same label minus different label."""
    cell = m.groupby(["arm", "time"]).ngroup().values
    unit = pd.factorize(m.unit)[0]
    L = log_expression(cpm)
    E = (L.T - L.T.groupby(cell).transform("mean")).values
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    C = E @ E.T
    across = cell[:, None] != cell[None, :]

    def statistic(u):
        same = u[:, None] == u[None, :]
        return C[across & same].mean() - C[across & ~same].mean()

    observed = statistic(unit)
    members = [np.flatnonzero(cell == k) for k in np.unique(cell)]
    null = np.empty(N_PERM)
    for b in range(N_PERM):
        u = unit.copy()
        for idx in members:
            u[idx] = u[rng.permutation(idx)]
        null[b] = statistic(u)
    p = (1 + (null >= observed - 1e-12).sum()) / (N_PERM + 1)
    return observed, null.std(), p


def analyse(c):
    a = pair_up(c, place_all(c, "pooled"))
    r = estimate(a.treated.values, a.control.values, cluster=a.unit.values)
    means = (a.treated - a.control).groupby(a.unit).mean()
    return r.shift, r.ci_low, r.ci_high, bool(abs(np.sign(means).sum()) == len(means))


def relabel(c, rng):
    """The comparison with its labels permuted within arm and timepoint."""
    m = c.meta.copy()
    for _, idx in m.groupby(["arm", "time"]).groups.items():
        m.loc[idx, "unit"] = rng.permutation(m.loc[idx, "unit"].values)
    L = log_expression(c.cpm)
    L = L - L.T.groupby(m.unit).transform("mean").T
    return replace(c, L=L, meta=m)


def _one(args):
    c, seed = args
    return analyse(relabel(c, np.random.default_rng(seed)))


if __name__ == "__main__":
    every = list(comparisons())
    series = {}
    for c in every:
        if c.accession in NUMBERED + NAMED:
            cell_type = " " + c.label.split()[1] if c.accession == "GSE266618" else ""
            series.setdefault(c.accession + cell_type, []).append(c)
    rows = []
    for name, parts in series.items():
        cpm, meta = whole_series(parts)
        obs, sd, p = label_agreement(cpm, meta, np.random.default_rng(SEED))
        rows.append(dict(series=name, units=meta.unit.nunique(),
                         samples=len(meta), agreement=round(float(obs), 4),
                         null_sd=round(float(sd), 4), p_value=round(p, 4)))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "replicate_labels.csv"), index=False)

    rows = []
    with Pool() as pool:
        for c in every:
            if c.accession not in NUMBERED:
                continue
            shift, lo, hi, same = analyse(c)
            seeds = np.random.SeedSequence(SEED).spawn(N_RELABEL)
            d = pd.DataFrame(pool.map(_one, [(c, s) for s in seeds], chunksize=20),
                             columns=["shift", "lo", "hi", "same"])
            excl = ((d.lo > 0) | (d.hi < 0))
            q = d["shift"].quantile([0.025, 0.5, 0.975]).values
            rows.append(dict(
                dataset=c.label, time_unit=c.time_unit, shift=round(shift, 4),
                ci_low=round(lo, 4), ci_high=round(hi, 4), relabellings=N_RELABEL,
                median_shift=round(q[1], 4), low_shift=round(q[0], 4),
                high_shift=round(q[2], 4), smallest=round(d["shift"].min(), 4),
                largest=round(d["shift"].max(), 4),
                same_sign=round((np.sign(d["shift"]) == np.sign(shift)).mean(), 3),
                all_units_agree=round(d.same.mean(), 3),
                excludes_zero=round(excl.mean(), 3)))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "replicate_relabelled.csv"), index=False)
