"""The same comparisons with cellAlign (Alpert et al., Nature Methods 2018).

cellAlign interpolates each trajectory onto a common grid, scales it, and finds
a dynamic-time-warping path between the two. Here the control arm is the
reference trajectory, the perturbed arm is the query, pseudotime is the known
timepoint scaled to [0, 1], and the genes are the 500 with the largest variance
across the samples of both arms. The warp path gives an offset: at each matched
pair the reference time minus the query time, so a negative mean means that
query samples were matched to earlier reference states, which is what a delay
looks like.

With the argument `null`, each control donor is the query and the other control
donors are the reference, which shows the offsets cellAlign returns when there
is no perturbation.

Writes results/cellalign_comparison.csv, or results/cellalign_nulls.csv when
called with `null`. Needs R with cellAlign installed (see README).

Author: Ariana Rahman
"""
import os
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "results")
DATA = os.environ.get("TCLOCK_DATA", os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
RSCRIPT = os.environ.get("TCLOCK_RSCRIPT", "Rscript")
WORK = os.environ.get("TCLOCK_CA_WORK", os.path.join(
    os.path.dirname(HERE), "work", "cellalign"))
N_GENES = int(os.environ.get("CA_GENES", 500))
NUM_PTS = int(os.environ.get("CA_NUMPTS", 200))
WIN_SZ = float(os.environ.get("CA_WINSZ", 0.1))


def prepare(counts, replicate, min_samples):
    cpm = counts / counts.sum() * 1e6
    counts = counts.loc[(cpm > 1).sum(axis=1) >= min_samples]
    L = np.log2(counts / counts.sum() * 1e6 + 1)
    L = L.sub(L.mean(axis=1), axis=0)
    return L.T.groupby(replicate).transform(lambda z: z - z.mean()).T


def align(label, L, meta, arm_col, treated, control, time_col, unit):
    hours = meta[time_col].astype(float)
    t_min, t_max = hours.min(), hours.max()
    span = t_max - t_min
    ctrl = list(meta.index[meta[arm_col] == control])
    pert = list(meta.index[meta[arm_col] == treated])

    var = L[ctrl + pert].var(axis=1)
    genes = list(var.sort_values().index[-N_GENES:])

    d = os.path.join(WORK, label.replace(" ", "_").replace("/", "-"))
    os.makedirs(d, exist_ok=True)
    L.loc[genes, ctrl].to_csv(os.path.join(d, "ref.csv"))
    L.loc[genes, pert].to_csv(os.path.join(d, "qry.csv"))
    pd.DataFrame(dict(sample=ctrl + pert,
                      arm=[control] * len(ctrl) + [treated] * len(pert),
                      pt=(hours[ctrl + pert].values - t_min) / span)
                 ).to_csv(os.path.join(d, "pt.csv"), index=False)

    r = subprocess.run([RSCRIPT, os.path.join(HERE, "cellalign.R"),
                        d, str(NUM_PTS), str(WIN_SZ)],
                       capture_output=True, text=True)
    line = [x for x in r.stdout.splitlines() if x.startswith("PATHLEN")]
    if not line:
        print(r.stdout[-2000:]); print(r.stderr[-2000:])
        raise RuntimeError(f"cellAlign failed on {label}")
    f = dict(zip(line[0].split()[0::2], (float(v) for v in line[0].split()[1::2])))

    offset = f["MEAN_D"] * span
    print(f"\n{label}")
    print(f"  warp path           : {int(f['PATHLEN'])} matched pairs, "
          f"{100 * f['FRAC_NEG']:.0f}% of them put the query behind")
    print(f"  normalised distance : {f['DIST']:.3f}")
    print(f"  implied offset      : {offset:+.2f} {unit} "
          f"(median {f['MEDIAN_D'] * span:+.2f})")
    return dict(dataset=label, method="cellAlign", path_length=int(f["PATHLEN"]),
                frac_path_query_behind=round(f["FRAC_NEG"], 4),
                normalized_distance=round(f["DIST"], 4),
                implied_offset=round(offset, 3),
                implied_offset_median=round(f["MEDIAN_D"] * span, 3), unit=unit,
                n_genes=N_GENES, num_pts=NUM_PTS, win_sz=WIN_SZ)


def gse266618():
    import gzip
    sm = os.path.join(DATA, "GSE266618_series_matrix.txt.gz")
    ex = [l.rstrip("\n").replace('"', "").split("\t")[1:]
          for l in gzip.open(sm, "rt")
          if l.startswith(("!Sample_title", "!Sample_description"))]
    T, Q = (ex[0], ex[1]) if ex[0][0].startswith("CD") else (ex[1], ex[0])
    d = pd.DataFrame([t.split(", ") for t in T],
                     columns=["cell", "t", "g", "donor"], index=Q)
    d["donor"] = d.donor.str[-2:]
    d["hours"] = d.t.str.replace("h", "").astype(float)
    d["g"] = d.g.map({"SafeHarbor": "Ctrl", "RHOG": "RHOG"})
    counts = pd.read_csv(os.path.join(DATA, "GSE266618_counts.csv.gz"), index_col=0)
    out = []
    for cell in ("CD8", "CD4"):
        meta = d[d.cell == cell]
        L = prepare(counts[meta.index], meta.donor, 3)
        out.append(align(f"GSE266618 {cell} RHOG knockout", L, meta, "g",
                         "RHOG", "Ctrl", "hours", "hours"))
    return out


def gse272885():
    f = os.path.join(DATA, "GSE272885_02a_dkotrna_txcounts.txt.gz")
    c = pd.read_csv(f, sep="\t", index_col=0)
    meta = pd.DataFrame([dict(g=s[0], hours=float(s.split("_")[1]),
                              rep=s.split("_")[2]) for s in c.columns],
                        index=c.columns)
    out = []
    for ko, label in (("N", "NR4A1"), ("S", "SOCS3"), ("D", "NR4A1+SOCS3")):
        sub = meta[meta.g.isin(["G", ko])]
        L = prepare(c[sub.index], sub.rep, 6)
        out.append(align(f"GSE272885 {label} knockout", L, sub, "g", ko, "G",
                         "hours", "hours"))
    return out


def gse165998():
    f = os.path.join(DATA, "GSE165998_Raw_counts_matrix.txt.gz")
    raw = pd.read_csv(f, sep="\t", index_col=0)
    meta = raw[["Treatment", "Donor", "Time"]].copy()
    meta.columns = ["arm", "donor", "hours"]
    meta["hours"] = meta.hours.astype(float)
    counts = raw.drop(columns=["Treatment", "Donor", "Time"]).T
    counts = counts.apply(pd.to_numeric, errors="coerce").dropna()
    meta = meta[meta.hours > 0]
    L = prepare(counts[meta.index], meta.donor, 7)
    return [align("GSE165998 DMOG monocytes", L, meta, "arm", "T", "U",
                  "hours", "hours")]


def nulls():
    """Control versus control: cellAlign has no test of its own, so the only way
    to read its offset is against what it returns when nothing was perturbed."""
    import gzip
    out = []

    sm = os.path.join(DATA, "GSE266618_series_matrix.txt.gz")
    ex = [l.rstrip("\n").replace('"', "").split("\t")[1:]
          for l in gzip.open(sm, "rt")
          if l.startswith(("!Sample_title", "!Sample_description"))]
    T, Q = (ex[0], ex[1]) if ex[0][0].startswith("CD") else (ex[1], ex[0])
    d = pd.DataFrame([t.split(", ") for t in T],
                     columns=["cell", "t", "g", "donor"], index=Q)
    d["donor"] = d.donor.str[-2:]
    d["hours"] = d.t.str.replace("h", "").astype(float)
    d["g"] = d.g.map({"SafeHarbor": "Ctrl", "RHOG": "RHOG"})
    counts = pd.read_csv(os.path.join(DATA, "GSE266618_counts.csv.gz"), index_col=0)
    meta = d[(d.cell == "CD8") & (d.g == "Ctrl")].copy()
    L = prepare(counts[meta.index], meta.donor, 3)
    for held in sorted(meta.donor.unique()):
        m = meta.copy()
        m["arm"] = np.where(m.donor == held, "held", "rest")
        out.append(align(f"GSE266618 CD8 control donor {held} vs the others (null)",
                         L, m, "arm", "held", "rest", "hours", "hours"))

    f = os.path.join(DATA, "GSE272885_02a_dkotrna_txcounts.txt.gz")
    c = pd.read_csv(f, sep="\t", index_col=0)
    m2 = pd.DataFrame([dict(g=s[0], hours=float(s.split("_")[1]),
                            rep=s.split("_")[2]) for s in c.columns],
                      index=c.columns)
    m2 = m2[m2.g == "G"].copy()
    L2 = prepare(c[m2.index], m2.rep, 4)
    for held in sorted(m2.rep.unique()):
        m = m2.copy()
        m["arm"] = np.where(m.rep == held, "held", "rest")
        out.append(align(f"GSE272885 control replicate {held} vs the others (null)",
                         L2, m, "arm", "held", "rest", "hours", "hours"))

    f = os.path.join(DATA, "GSE165998_Raw_counts_matrix.txt.gz")
    raw = pd.read_csv(f, sep="\t", index_col=0)
    m3 = raw[["Treatment", "Donor", "Time"]].copy()
    m3.columns = ["arm", "donor", "hours"]
    m3["hours"] = m3.hours.astype(float)
    counts = raw.drop(columns=["Treatment", "Donor", "Time"]).T
    counts = counts.apply(pd.to_numeric, errors="coerce").dropna()
    m3 = m3[(m3.arm == "U") & (m3.hours > 0)].copy()
    L3 = prepare(counts[m3.index], m3.donor, 7)
    for held in sorted(m3.donor.unique()):
        m = m3.copy()
        m["group"] = np.where(m.donor == held, "held", "rest")
        out.append(align(f"GSE165998 untreated donor {held} vs the others (null)",
                         L3, m, "group", "held", "rest", "hours", "hours"))
    return out


if __name__ == "__main__":
    os.makedirs(WORK, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1:] == ["null"]:
        rows, name = nulls(), "cellalign_nulls.csv"
    else:
        rows, name = gse266618() + gse272885() + gse165998(), "cellalign_comparison.csv"
    pd.DataFrame(rows).to_csv(os.path.join(OUT, name), index=False)
    print(f"\nwrote {os.path.join(OUT, name)}")
