"""The alignment test on every dataset, against a fair pooled reference.

The residual claim in the paper plan rested on the GSK-J4 motor neuron result,
and that result turned out to be an artifact of building the reference from
controls alone. This script re-asks the question with the statistic that does
not have that weakness: not how far off the trajectory the perturbed arm sits,
but whether every pair goes off it in the same direction.

Everything here uses a pooled reference built from held-out donors or
replicates, and the donor or replicate as the unit, so the floor is the exact
sign-flip floor for that number of units: 0.25 at three, 0.0156 at seven.

Writes results/departure.csv.

Author: Ariana Rahman
"""
import gzip
import os
import re

import numpy as np
import pandas as pd

from tclock import make_path, place, estimate, test_departure

RAW = os.environ.get("TCLOCK_RAW", "/tmp")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "results")
N_GENES = 2000


def normalise(counts, unit, min_samples):
    cpm = counts / counts.sum() * 1e6
    counts = counts.loc[(cpm > 1).sum(axis=1) >= min_samples]
    L = np.log2(counts / counts.sum() * 1e6 + 1)
    L = L.sub(L.mean(axis=1), axis=0)
    return L.T.groupby(unit).transform(lambda z: z - z.mean()).T


def run(label, L, meta, times, treated, control, time_unit,
        reference_arms="pooled"):
    """Place everything, then run both the old residual test and the new one."""
    arms = [treated, control] if reference_arms == "pooled" else [control]
    rt, rc, units, Vs, Ds = [], [], [], [], []
    from tclock.departure import (deviation_vectors, _unit, alignment,
                                  alignment_p, path_basis, _prepare)
    for u in sorted(meta.unit.unique()):
        keep = meta.index[(meta.unit != u) & meta.arm.isin(arms)]
        ref = np.stack([L[keep[meta.loc[keep, "time"] == t]].mean(axis=1).values
                        for t in times], axis=1)
        path = make_path(ref, np.asarray(times, dtype=float), n_genes=N_GENES)
        tc, cc = [], []
        for t in times:
            sel = (meta.unit == u) & (meta.time == t)
            a = meta.index[sel & (meta.arm == treated)]
            b = meta.index[sel & (meta.arm == control)]
            if len(a) and len(b):
                tc.append(a[0]); cc.append(b[0])
        if not tc:
            continue
        _, ot = place(path, L[tc].values)
        _, oc = place(path, L[cc].values)
        rt.extend(ot); rc.extend(oc); units.extend([u] * len(tc))
        V = deviation_vectors(path, L[tc].values, L[cc].values)
        Vs.append(_unit(V.mean(axis=1, keepdims=True), axis=0))
        d = _prepare(path, L[tc].values) - _prepare(path, L[cc].values)
        Ds.append((d.mean(axis=1), path_basis(path)))

    V = np.concatenate(Vs, axis=1)
    a = alignment(V)
    p_align, floor, exact = alignment_p(V)
    r = estimate(np.array(rt), np.array(rc), cluster=np.array(units))
    # split the consistent difference by the path's span, unit by unit, then
    # average the splits: each unit has its own held-out path, so there is no
    # single basis to project the grand mean onto.
    # Each unit has its own held-out path, so the consistent difference is
    # projected with each unit's own basis and the shares averaged. The share is
    # read against the dimensional null k / d, the value an isotropic direction
    # would give, because without that the number only reports the dimension.
    from scipy.stats import beta as _beta
    alongs = []
    D_all = np.mean([d for d, _ in Ds], axis=0)
    tot = float(D_all @ D_all)
    for d, B in Ds:
        proj = B @ (B.T @ D_all)
        alongs.append(float(proj @ proj) / tot)
    along_frac = float(np.mean(alongs))
    off_frac = 1.0 - along_frac
    k = int(Ds[0][1].shape[1])
    dim = int(len(path.genes)) - 1
    expected = k / dim
    along_p = float(_beta.sf(along_frac, k / 2.0, (dim - k) / 2.0))
    enrich = along_frac / expected
    cons = tot / float(np.mean([dd @ dd for dd, _ in Ds]))
    print(f"{label:<34s} {reference_arms:<8s} "
          f"residual {r.shift:+.4f} [{r.ci_low:+.4f}, {r.ci_high:+.4f}] "
          f"p={r.p_value:.4g} | alignment {a:+.3f} p={p_align:.4g} "
          f"(floor {floor:.4g}, {V.shape[1]} units) | off-path fraction "
          f"{off_frac:.3f} | along-path share {along_frac:.4f} vs null "
          f"{expected:.4f}, enrichment {enrich:.1f}x, p={along_p:.3g}, "
          f"consistency {cons:.3f}", flush=True)
    return dict(dataset=label, reference=reference_arms, time_unit=time_unit,
                n_units=V.shape[1], n_pairs=len(rt),
                residual_difference=round(r.shift, 4),
                residual_ci_low=round(r.ci_low, 4),
                residual_ci_high=round(r.ci_high, 4),
                residual_p=round(r.p_value, 6),
                alignment=round(a, 4), alignment_p=round(p_align, 6),
                off_path_fraction=round(off_frac, 4),
                along_path_fraction=round(along_frac, 5),
                expected_along_fraction=round(expected, 5),
                along_enrichment=round(enrich, 2),
                along_p=along_p,
                consistency=round(cons, 4),
                floor=round(float(floor), 6), exact=exact)


def gse266618():
    sm = os.path.join(RAW, "rb/GSE266618_series_matrix.txt.gz")
    ex = [l.rstrip("\n").replace('"', "").split("\t")[1:]
          for l in gzip.open(sm, "rt")
          if l.startswith(("!Sample_title", "!Sample_description"))]
    T, Q = (ex[0], ex[1]) if ex[0][0].startswith("CD") else (ex[1], ex[0])
    d = pd.DataFrame([t.split(", ") for t in T],
                     columns=["cell", "t", "g", "donor"], index=Q)
    d["unit"] = d.donor.str[-2:]
    d["time"] = d.t.str.replace("h", "").astype(float)
    d["arm"] = d.g.map({"SafeHarbor": "Ctrl", "RHOG": "RHOG"})
    counts = pd.read_csv(os.path.join(RAW, "rb/GSE266618_counts.csv.gz"),
                         index_col=0)
    out = []
    for cell in ("CD8", "CD4"):
        meta = d[d.cell == cell]
        L = normalise(counts[meta.index], meta.unit, 3)
        times = sorted(meta.time.unique())
        for mode in ("pooled", "control"):
            out.append(run(f"GSE266618 {cell} RHOG", L, meta, times, "RHOG",
                           "Ctrl", "hours", mode))
    return out


def gse272885():
    f = os.path.join(RAW, "rb/GSE272885_02a_dkotrna_txcounts.txt.gz")
    c = pd.read_csv(f, sep="\t", index_col=0)
    meta_all = pd.DataFrame([dict(g=s[0], time=float(s.split("_")[1]),
                                  unit=s.split("_")[2]) for s in c.columns],
                            index=c.columns)
    out = []
    for ko, name in (("N", "NR4A1"), ("S", "SOCS3"), ("D", "NR4A1+SOCS3")):
        sub = meta_all[meta_all.g.isin(["G", ko])].copy()
        sub["arm"] = sub.g
        L = normalise(c[sub.index], sub.unit, 6)
        times = sorted(sub.time.unique())
        for mode in ("pooled", "control"):
            out.append(run(f"GSE272885 {name}", L, sub, times, ko, "G",
                           "hours", mode))
    return out


def gse165998():
    raw = pd.read_csv(os.path.join(RAW, "mono/counts.txt.gz"), sep="\t",
                      index_col="Sample.name")
    meta = raw[["Treatment", "Donor", "Time"]].copy()
    meta.columns = ["arm", "unit", "time"]
    meta["time"] = meta.time.astype(float)
    counts = raw.drop(columns=["Index", "Total.Read.Pairs", "Treatment",
                               "Donor", "Time"]).T
    counts.columns = meta.index
    L = normalise(counts, meta.unit, 7)
    out = []
    for mode in ("pooled", "control"):
        out.append(run("GSE165998 DMOG monocytes", L, meta,
                       [2.0, 10.0, 24.0], "T", "U", "hours", mode))
    return out


def gse305767():
    c = pd.read_csv(os.path.join(RAW, "rb2/mn/counts.txt.gz"), sep="\t",
                    index_col=0).drop(columns=["Exonic.gene.sizes"])
    hours = {"D4": 96.0, "D4H8": 104.0, "D5": 120.0, "D6": 144.0}
    meta = pd.DataFrame([dict(time=hours[k.split("_biol")[0].replace("_GSKJ4", "")],
                              arm="GSKJ4" if "GSKJ4" in k else "Ctrl",
                              unit="rep" + k[-1]) for k in c.columns],
                        index=c.columns)
    L = normalise(c, meta.unit, 6)
    out = []
    for mode in ("pooled", "control"):
        out.append(run("GSE305767 GSK-J4 motor neurons", L, meta,
                       sorted(hours.values()), "GSKJ4", "Ctrl", "hours", mode))
    return out


def gse209876():
    D = os.path.join(RAW, "rb2/hep/raw")
    rows = {}
    for f in sorted(os.listdir(D)):
        nm = f.split("_", 1)[1].replace("_STAR_ReadsPerGene.tab.gz", "")
        s = pd.read_csv(os.path.join(D, f), sep="\t", header=None, index_col=0)
        rows[nm] = s[3][~s.index.str.startswith("N_")]
    c = pd.DataFrame(rows)
    pat = re.compile(r"([A-Za-z0-9]+)_D(\d)_TC(\d)")
    meta = pd.DataFrame([dict(arm=pat.match(k).group(1),
                              time=float(pat.match(k).group(2)),
                              unit="TC" + pat.match(k).group(3))
                         for k in c.columns], index=c.columns)
    out = []
    for treated, control, name in (("Rab35", "Scr", "Rab35 vs scrambled"),
                                   ("Scr", "Mock", "transfection alone")):
        sub = meta[meta.arm.isin([treated, control])]
        L = normalise(c[sub.index], sub.unit, 9)
        times = sorted(sub.time.unique())
        for mode in ("pooled", "control"):
            out.append(run(f"GSE209876 {name}", L, sub, times, treated,
                           control, "days", mode))
    return out


if __name__ == "__main__":
    rows = []
    for fn in (gse266618, gse272885, gse165998, gse305767, gse209876):
        try:
            rows.extend(fn())
        except Exception as exc:
            print(f"{fn.__name__} failed: {exc}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "departure.csv"), index=False)
    print(f"\nwrote {os.path.join(OUT, 'departure.csv')}")
