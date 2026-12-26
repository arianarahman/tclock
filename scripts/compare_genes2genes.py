"""Head-to-head against Genes2Genes (Sumanaweera et al., Nature Methods 2024).

Genes2Genes aligns two pseudotime trajectories gene by gene with dynamic
programming and reports, per gene, a string of matches, insertions and
deletions. It is the closest published method to what tclock does, so the
question for the paper is whether it recovers the same perturbation effect.

The comparison is set up the way a user would: the control arm is the reference
trajectory, the perturbed arm is the query, pseudotime is the known timepoint
scaled to [0, 1], and the gene set is the same most-time-varying set tclock
uses. From the aggregate alignment we read a direction and a size: insertions
mean the query needs extra reference states inserted to match, which is what a
delayed query looks like.

Runs under Python 3.10 (genes2genes depends on packages that do not build on
3.13). See README.

Author: Ariana Rahman
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
import anndata
import matplotlib
matplotlib.use("Agg")

warnings.filterwarnings("ignore")
RAW = os.environ.get("TCLOCK_RAW", "/tmp")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "results")
N_GENES = int(os.environ.get("G2G_GENES", 500))
N_BINS = int(os.environ.get("G2G_BINS", 15))


def prepare(counts, replicate, min_samples):
    cpm = counts / counts.sum() * 1e6
    counts = counts.loc[(cpm > 1).sum(axis=1) >= min_samples]
    L = np.log2(counts / counts.sum() * 1e6 + 1)
    L = L.sub(L.mean(axis=1), axis=0)
    return L.T.groupby(replicate).transform(lambda z: z - z.mean()).T


def to_adata(L, cols, hours, t_min, t_max):
    # genes2genes calls .todense() on X, so it must be sparse
    from scipy.sparse import csr_matrix
    X = csr_matrix(L[cols].T.values.astype(np.float32))
    a = anndata.AnnData(X=X, obs=pd.DataFrame(index=list(cols)),
                        var=pd.DataFrame(index=list(L.index)))
    a.obs["time"] = (np.asarray(hours, dtype=float) - t_min) / (t_max - t_min)
    return a


def align(label, L, meta, arm_col, treated, control, time_col, unit):
    from genes2genes import Main

    hours = meta[time_col].astype(float)
    t_min, t_max = hours.min(), hours.max()
    ctrl = meta.index[meta[arm_col] == control]
    pert = meta.index[meta[arm_col] == treated]

    var = L[list(ctrl) + list(pert)].var(axis=1)
    genes = list(var.sort_values().index[-N_GENES:])

    ref = to_adata(L.loc[genes], ctrl, hours[ctrl], t_min, t_max)
    qry = to_adata(L.loc[genes], pert, hours[pert], t_min, t_max)

    aligner = Main.RefQueryAligner(ref, qry, genes, N_BINS)
    aligner.align_all_pairs()
    aligner.get_aggregate_alignment()
    agg = getattr(aligner, "average_alignment", "")
    try:
        stat = aligner.get_stat_df()
    except Exception as exc:          # its own plotting call, not the alignment
        print(f"  (get_stat_df failed on a plotting call: {exc})")
        stat = pd.DataFrame()
    sims = []
    for a in getattr(aligner, "results", []):
        try:
            sims.append(float(a.get_series_match_percentage()[0]))
        except Exception:
            pass

    s = "".join(ch for ch in str(agg) if ch in "MWVID")
    if not s:
        raise RuntimeError("no aggregate alignment string returned")
    n_ins = s.count("I")     # query needs reference states inserted: query behind
    n_del = s.count("D")     # reference needs query states inserted: query ahead
    n_match = s.count("M")
    span = (t_max - t_min)
    per_bin = span / max(N_BINS - 1, 1)
    offset = (n_del - n_ins) * per_bin   # positive = query ahead of reference

    print(f"\n{label}")
    print(f"  aggregate alignment : {s}")
    print(f"  matches {n_match}, insertions {n_ins}, deletions {n_del}")
    print(f"  implied offset      : {offset:+.2f} {unit} "
          f"(one bin = {per_bin:.2f} {unit})")
    med_sim = float(np.median(sims)) if sims else float("nan")
    frac_full = float(np.mean(np.asarray(sims) >= 99.999)) if sims else float("nan")
    print(f"  per-gene similarity : median {med_sim:.1f}%, "
          f"{100 * frac_full:.0f}% of genes called a perfect match")
    return dict(dataset=label, method="Genes2Genes", matches=n_match,
                insertions=n_ins, deletions=n_del,
                implied_offset=round(float(offset), 3), unit=unit,
                median_gene_similarity_pct=round(med_sim, 2),
                pct_genes_perfect_match=round(100 * frac_full, 1),
                alignment=s)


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
    meta = d[d.cell == "CD8"]
    L = prepare(counts[meta.index], meta.donor, 3)
    return align("GSE266618 CD8 RHOG knockout", L, meta, "g", "RHOG", "Ctrl",
                 "hours", "hours")


def gse272885():
    f = os.path.join(RAW, "rb/GSE272885_02a_dkotrna_txcounts.txt.gz")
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


if __name__ == "__main__":
    rows = []
    which = sys.argv[1:] or ["266618", "272885"]
    if "266618" in which:
        rows.append(gse266618())
    if "272885" in which:
        rows.extend(gse272885())
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "genes2genes_comparison.csv"),
                              index=False)
    print(f"\nwrote {os.path.join(OUT, 'genes2genes_comparison.csv')}")
