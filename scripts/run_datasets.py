"""Every paired comparison the paper reports, with bootstrap intervals.

Each dataset is loaded from its published counts, filtered to expressed genes,
put on a log CPM scale, gene-centred and replicate-centred, and then placed on a
reference trajectory built from the *other* replicates with the perturbation
labels pooled, so no sample contributes to the path it is measured against.

Run with the raw files in RAW (see README). Writes results/paired_estimates.csv.

Author: Ariana Rahman
"""
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd

from tclock import make_path, place, estimate

warnings.filterwarnings("ignore")

RAW = os.environ.get("TCLOCK_RAW", "/tmp")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "results")
N_GENES = 2000
rows = []


def prepare(counts, replicate, min_samples):
    """Counts to the matrix the estimator is built on."""
    cpm = counts / counts.sum() * 1e6
    counts = counts.loc[(cpm > 1).sum(axis=1) >= min_samples]
    L = np.log2(counts / counts.sum() * 1e6 + 1)
    L = L.sub(L.mean(axis=1), axis=0)
    return L.T.groupby(replicate).transform(lambda z: z - z.mean()).T


def run(label, L, meta, times, time_col, arm_col, treated, control,
        replicate_col, pair_times, unit, reference_arms="pooled"):
    """Leave-one-replicate-out placement, then the paired estimate.

    reference_arms: "pooled" builds the path from both arms of the held-out
    replicates, which is conservative because the perturbed samples pull the
    path towards themselves; "control" builds it from the held-out controls
    alone, which is the trajectory of the unperturbed system. Both are
    legitimate and they give different numbers, so the paper reports both.
    """
    arms = [treated, control] if reference_arms == "pooled" else [control]
    pos, off = {}, {}
    for r in sorted(meta[replicate_col].unique()):
        keep = meta.index[(meta[replicate_col] != r)
                          & meta[arm_col].isin(arms)]
        ref = np.stack([L[keep[meta.loc[keep, time_col] == t]].mean(axis=1).values
                        for t in times], axis=1)
        path = make_path(ref, times, n_genes=N_GENES)
        cols = list(meta.index[(meta[replicate_col] == r)
                               & meta[arm_col].isin([treated, control])])
        p, o = place(path, L[cols].values)
        for s, pp, oo in zip(cols, p, o):
            pos[s], off[s] = pp, oo

    t_pos, c_pos, t_off, c_off, units = [], [], [], [], []
    for r in sorted(meta[replicate_col].unique()):
        for t in pair_times:
            sel = ((meta[replicate_col] == r) & (meta[time_col] == t))
            k = meta.index[sel & (meta[arm_col] == treated)]
            w = meta.index[sel & (meta[arm_col] == control)]
            if len(k) == 0 or len(w) == 0:
                continue
            t_pos.append(pos[k[0]]); c_pos.append(pos[w[0]])
            t_off.append(off[k[0]]); c_off.append(off[w[0]])
            units.append(r)

    for stat, a, b in (("position", t_pos, c_pos), ("residual", t_off, c_off)):
        for how, cl in (("pairs as units", None),
                        ("replicate as unit", np.asarray(units))):
            res = estimate(np.array(a), np.array(b), cluster=cl)
            rows.append(dict(dataset=label, reference=reference_arms,
                             statistic=stat, units=how,
                             unit=unit if stat == "position" else "",
                             shift=round(res.shift, 4),
                             ci_low=round(res.ci_low, 4),
                             ci_high=round(res.ci_high, 4),
                             n_pairs=res.n_pairs, n_units=res.n_units,
                             same_direction=res.same_direction,
                             ci_method=res.ci_method,
                             p_value=round(res.p_value, 5),
                             p_floor=round(res.p_floor, 5)))
            print(f"{label:<42s} {reference_arms:<8s} {stat:<9s} "
                  f"{how:<18s} {res}")


# ---------------------------------------------------------------- GSE266618
def both(*a, **kw):
    for mode in ("pooled", "control"):
        run(*a, reference_arms=mode, **kw)


def gse266618():
    import gzip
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
    for cell in ("CD8", "CD4"):
        meta = d[d.cell == cell]
        L = prepare(counts[meta.index], meta.donor, 3)
        both(f"GSE266618 {cell} RHOG knockout", L, meta,
            [0.0, 24.0, 72.0, 168.0, 240.0], "hours", "g", "RHOG", "Ctrl",
            "donor", [72.0, 168.0], "hours")


# ---------------------------------------------------------------- GSE272885
def gse272885():
    f = os.path.join(RAW, "rb/GSE272885_02a_dkotrna_txcounts.txt.gz")
    c = pd.read_csv(f, sep="\t", index_col=0)
    meta = pd.DataFrame([dict(g=s[0], hours=float(s.split("_")[1]),
                              rep=s.split("_")[2]) for s in c.columns],
                        index=c.columns)
    for ko, label in (("N", "NR4A1"), ("S", "SOCS3"), ("D", "NR4A1+SOCS3")):
        sub = meta[meta.g.isin(["G", ko])]
        L = prepare(c[sub.index], sub.rep, 6)
        both(f"GSE272885 {label} knockout", L, sub, [0.0, 6.0, 24.0, 72.0],
            "hours", "g", ko, "G", "rep", [24.0, 72.0], "hours")


# ---------------------------------------------------------------- GSE305767
def gse305767():
    f = os.path.join(RAW, "rb2/mn/counts.txt.gz")
    c = pd.read_csv(f, sep="\t", index_col=0).drop(columns=["Exonic.gene.sizes"])
    stage_hours = {"D4": 96.0, "D4H8": 104.0, "D5": 120.0, "D6": 144.0}
    meta = pd.DataFrame([dict(hours=stage_hours[k.split("_biol")[0].replace("_GSKJ4", "")],
                              arm="GSKJ4" if "GSKJ4" in k else "Ctrl",
                              rep="rep" + k[-1]) for k in c.columns], index=c.columns)
    L = prepare(c, meta.rep, 6)
    both("GSE305767 motor neurons, GSK-J4", L, meta,
        [96.0, 104.0, 120.0, 144.0], "hours", "arm", "GSKJ4", "Ctrl", "rep",
        [104.0, 120.0, 144.0], "hours")
    both("GSE305767 motor neurons, GSK-J4 at D4+8h only", L, meta,
        [96.0, 104.0, 120.0, 144.0], "hours", "arm", "GSKJ4", "Ctrl", "rep",
        [104.0], "hours")


# ---------------------------------------------------------------- GSE209876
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
    for a, b, label in (("Rab35", "Scr", "Rab35 vs scrambled"),
                        ("Scr", "Mock", "scrambled vs mock"),
                        ("Rab35", "Mock", "Rab35 vs mock")):
        sub = meta[meta.arm.isin([a, b])]
        L = prepare(c[sub.index], sub.rep, 9)
        both(f"GSE209876 hepatocytes, {label}", L, sub, [1., 2., 3., 4., 5.],
            "day", "arm", a, b, "rep", [1., 2., 3., 4., 5.], "days")


if __name__ == "__main__":
    which = sys.argv[1:] or ["266618", "272885", "305767", "209876"]
    fns = {"266618": gse266618, "272885": gse272885,
           "305767": gse305767, "209876": gse209876}
    for k in which:
        print(f"\n=== GSE{k} ===")
        fns[k]()
    os.makedirs(OUT, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "paired_estimates.csv"), index=False)
    print(f"\nwrote {os.path.join(OUT, 'paired_estimates.csv')}  ({len(df)} rows)")
