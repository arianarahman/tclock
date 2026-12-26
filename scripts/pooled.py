"""Pooled analysis across studies, using the donor as the unit.

A single study with three donors has three independent units, and no sign-flip
permutation test on three units can return a p value below 0.25. Several studies
can be combined, which is the only way to raise the number of units without new
data.

Two things have to be handled before shifts from different studies can be put
side by side. They are measured in different units, hours or days, and over
trajectories of different length, so each donor's shift is expressed as a
fraction of its own study's trajectory span. And the three knockouts of
GSE272885 share one control set, so they are averaged within each replicate into
one knockout effect rather than counted three times.

Reports, for each grouping: the donor-level values, a random-effects pooled
estimate with a t interval, the between-study heterogeneity, and the exact
sign-flip permutation p value over units.

Writes results/pooled.csv.

Author: Ariana Rahman
"""
import gzip
import os
import re
import sys

import numpy as np
import pandas as pd

from tclock import make_path, place, estimate

RAW = os.environ.get("TCLOCK_RAW", "/tmp")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "results")
N_GENES = 2000


def prepare(counts, replicate, min_samples):
    cpm = counts / counts.sum() * 1e6
    counts = counts.loc[(cpm > 1).sum(axis=1) >= min_samples]
    L = np.log2(counts / counts.sum() * 1e6 + 1)
    L = L.sub(L.mean(axis=1), axis=0)
    return L.T.groupby(replicate).transform(lambda z: z - z.mean()).T


def unit_shifts(L, meta, times, time_col, arm_col, treated, control,
                replicate_col, pair_times):
    """One mean shift per replicate, in the study's own time units."""
    pos = {}
    for r in sorted(meta[replicate_col].unique()):
        keep = meta.index[(meta[replicate_col] != r)
                          & meta[arm_col].isin([treated, control])]
        ref = np.stack([L[keep[meta.loc[keep, time_col] == t]].mean(axis=1).values
                        for t in times], axis=1)
        path = make_path(ref, times, n_genes=N_GENES)
        cols = list(meta.index[(meta[replicate_col] == r)
                              & meta[arm_col].isin([treated, control])])
        p, _ = place(path, L[cols].values)
        pos.update(dict(zip(cols, p)))
    out = {}
    for r in sorted(meta[replicate_col].unique()):
        diffs = []
        for t in pair_times:
            sel = (meta[replicate_col] == r) & (meta[time_col] == t)
            k = meta.index[sel & (meta[arm_col] == treated)]
            w = meta.index[sel & (meta[arm_col] == control)]
            if len(k) and len(w):
                diffs.append(pos[k[0]] - pos[w[0]])
        out[r] = float(np.mean(diffs))
    return out, float(times[-1] - times[0])


def gse266618():
    sm = os.path.join(RAW, "rb/GSE266618_series_matrix.txt.gz")
    ex = [l.rstrip("\n").replace('"', "").split("\t")[1:]
          for l in gzip.open(sm, "rt")
          if l.startswith(("!Sample_title", "!Sample_description"))]
    T, Q = (ex[0], ex[1]) if ex[0][0].startswith("CD") else (ex[1], ex[0])
    d = pd.DataFrame([t.split(", ") for t in T],
                     columns=["cell", "t", "g", "donor"], index=Q)
    d["donor"] = d.donor.str[-2:]
    d["hours"] = d.t.str.replace("h", "").astype(float)
    d["g"] = d.g.map({"SafeHarbor": "Ctrl", "RHOG": "RHOG"})
    counts = pd.read_csv(os.path.join(RAW, "rb/GSE266618_counts.csv.gz"), index_col=0)
    meta = d[d.cell == "CD8"]
    L = prepare(counts[meta.index], meta.donor, 3)
    return unit_shifts(L, meta, [0., 24., 72., 168., 240.], "hours", "g",
                       "RHOG", "Ctrl", "donor", [72., 168.])


def gse272885():
    f = os.path.join(RAW, "rb/GSE272885_02a_dkotrna_txcounts.txt.gz")
    c = pd.read_csv(f, sep="\t", index_col=0)
    meta = pd.DataFrame([dict(g=s[0], hours=float(s.split("_")[1]),
                              rep=s.split("_")[2]) for s in c.columns],
                        index=c.columns)
    per_ko = {}
    for ko in ("N", "S", "D"):
        sub = meta[meta.g.isin(["G", ko])]
        L = prepare(c[sub.index], sub.rep, 6)
        vals, span = unit_shifts(L, sub, [0., 6., 24., 72.], "hours", "g", ko,
                                 "G", "rep", [24., 72.])
        per_ko[ko] = vals
    reps = sorted(per_ko["N"])
    # the three knockouts share one control set, so average within replicate
    return {r: float(np.mean([per_ko[k][r] for k in per_ko])) for r in reps}, 72.0


def gse305767():
    f = os.path.join(RAW, "rb2/mn/counts.txt.gz")
    c = pd.read_csv(f, sep="\t", index_col=0).drop(columns=["Exonic.gene.sizes"])
    sh = {"D4": 96.0, "D4H8": 104.0, "D5": 120.0, "D6": 144.0}
    meta = pd.DataFrame([dict(hours=sh[k.split("_biol")[0].replace("_GSKJ4", "")],
                              arm="GSKJ4" if "GSKJ4" in k else "Ctrl",
                              rep="rep" + k[-1]) for k in c.columns], index=c.columns)
    L = prepare(c, meta.rep, 6)
    return unit_shifts(L, meta, [96., 104., 120., 144.], "hours", "arm",
                       "GSKJ4", "Ctrl", "rep", [104., 120., 144.])


def gse209876():
    d = os.path.join(RAW, "rb2/hep/raw")
    rows_ = {}
    for f in sorted(os.listdir(d)):
        nm = f.split("_", 1)[1].replace("_STAR_ReadsPerGene.tab.gz", "")
        s = pd.read_csv(os.path.join(d, f), sep="\t", header=None, index_col=0)
        rows_[nm] = s[3][~s.index.str.startswith("N_")]
    c = pd.DataFrame(rows_)
    pat = re.compile(r"([A-Za-z0-9]+)_D(\d)_TC(\d)")
    meta = pd.DataFrame([dict(arm=pat.match(k).group(1),
                              day=float(pat.match(k).group(2)),
                              rep="TC" + k[-1]) for k in c.columns], index=c.columns)
    sub = meta[meta.arm.isin(["Rab35", "Scr"])]
    L = prepare(c[sub.index], sub.rep, 9)
    return unit_shifts(L, sub, [1., 2., 3., 4., 5.], "day", "arm", "Rab35",
                       "Scr", "rep", [1., 2., 3., 4., 5.])


def pooled(name, studies, rows):
    """Random-effects pooling of standardised per-unit shifts."""
    from scipy import stats
    per_study = {}
    values, labels = [], []
    for study, (vals, span) in studies.items():
        frac = {k: v / span for k, v in vals.items()}
        per_study[study] = frac
        for k, v in frac.items():
            values.append(v)
            labels.append(study)
    values = np.asarray(values)
    labels = np.asarray(labels)

    means = np.array([np.mean(list(v.values())) for v in per_study.values()])
    ns = np.array([len(v) for v in per_study.values()])
    sds = np.array([np.std(list(v.values()), ddof=1) if len(v) > 1 else np.nan
                    for v in per_study.values()])
    ses = sds / np.sqrt(ns)
    w = 1.0 / ses ** 2
    fixed = float(np.sum(w * means) / np.sum(w))
    q = float(np.sum(w * (means - fixed) ** 2))
    dfree = len(means) - 1
    c = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
    tau2 = max(0.0, (q - dfree) / c) if c > 0 else 0.0
    wr = 1.0 / (ses ** 2 + tau2)
    rand = float(np.sum(wr * means) / np.sum(wr))
    se_rand = float(np.sqrt(1.0 / np.sum(wr)))
    tcrit = stats.t.ppf(0.975, max(dfree, 1))
    lo, hi = rand - tcrit * se_rand, rand + tcrit * se_rand
    i2 = max(0.0, 100.0 * (q - dfree) / q) if q > 0 else 0.0

    res = estimate(values, np.zeros_like(values))      # units as independent
    print(f"\n=== {name} ===")
    for study in per_study:
        vs = ", ".join(f"{v:+.3f}" for v in per_study[study].values())
        print(f"  {study:<26s} {vs}   (fraction of its own trajectory)")
    print(f"  units {len(values)}, all same direction: "
          f"{bool(np.all(np.sign(values) == np.sign(values.mean())))}")
    print(f"  random-effects pooled {rand:+.4f} "
          f"[{lo:+.4f}, {hi:+.4f}], tau2 {tau2:.5f}, I2 {i2:.0f}%")
    print(f"  sign-flip over units: p = {res.p_value:.4g} "
          f"(floor {res.p_floor:.4g})")
    rows.append(dict(grouping=name, n_units=len(values),
                     n_studies=len(per_study),
                     pooled_fraction=round(rand, 4),
                     ci_low=round(lo, 4), ci_high=round(hi, 4),
                     tau2=round(tau2, 5), i2_percent=round(i2, 1),
                     all_same_direction=bool(np.all(np.sign(values)
                                                    == np.sign(values.mean()))),
                     signflip_p=round(res.p_value, 5),
                     signflip_floor=round(res.p_floor, 5)))


if __name__ == "__main__":
    s1 = gse266618()
    s2 = gse272885()
    rows = []
    pooled("CAR T knockouts, two studies", {"GSE266618 RHOG (3 donors)": s1,
                                            "GSE272885 three KOs (3 reps)": s2}, rows)
    s3 = gse305767()
    s4 = gse209876()
    pooled("All four studies", {"GSE266618 RHOG (3 donors)": s1,
                                "GSE272885 three KOs (3 reps)": s2,
                                "GSE305767 GSK-J4 (3 reps)": s3,
                                "GSE209876 Rab35 (3 reps)": s4}, rows)
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "pooled.csv"), index=False)
    print(f"\nwrote {os.path.join(OUT, 'pooled.csv')}")
