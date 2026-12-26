"""Can a dense reference path rescue the pooled screen?

The macrophage screen (GSE263761, RAW264.7-Cas9, Listeria 0/6/24 h) has only
three timepoints, which the spacing test says is the limit of what the estimator
can read. The same study also published a dense bulk time series of the same
stimulus (GSE263759, primary BMDMs, Listeria at 0/2/4/6/8/24 h, two
replicates), so the obvious question is whether a path built from the dense
series can give the screen a finer ruler.

The catch is that the dense series is primary bone-marrow-derived macrophages
while the screen is a cell line, so the path carries a cell-type difference as
well as a time axis. The test below asks whether that is fatal: place the
screen's own non-targeting control pools, whose times are known, on the dense
path and see whether they land at their nominal hours. If they do not, a
cross-system path cannot be used, and the three-timepoint limit stands.

Run after mac_pb.py has written the screen pseudobulks.

Author: Ariana Rahman
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "src"))
from tclock.path import make_path, place                       # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "results")
BMDM = os.environ.get("TCLOCK_BMDM", "/tmp/bmdm/counts.csv.gz")
PB = os.environ.get("TCLOCK_MAC_PB", "/tmp/rb2/mac/pb.pkl")
H5 = os.environ.get("TCLOCK_MAC_H5",
                    "/tmp/rb2/mac/GSE263761_CROPseq_KO150_A1_filtered_feature_bc_matrix.h5")
LANE_HOUR = {"A": 0.0, "B": 6.0, "C": 24.0}


def log_cpm(counts):
    return np.log2(counts / counts.sum() * 1e6 + 1)


def bmdm_series():
    c = pd.read_csv(BMDM, index_col=0)
    cols = {0.0: ["RNA_untreated_0h_R1_1", "RNA_untreated_0h_R2_1"],
            2.0: ["RNA_Listeria_2h_R1_1", "RNA_Listeria_2h_R2_1"],
            4.0: ["RNA_Listeria_4h_R1_1", "RNA_Listeria_4h_R2_1"],
            6.0: ["RNA_Listeria_6h_R1_1", "RNA_Listeria_6h_R2_1"],
            8.0: ["RNA_Listeria_8h_R1_2", "RNA_Listeria_8h_R2_2"],
            24.0: ["RNA_Listeria_24h_R1_2", "RNA_Listeria_24h_R2_2"]}
    keep = [x for v in cols.values() for x in v]
    L = log_cpm(c[keep])
    return pd.DataFrame({h: L[v].mean(axis=1) for h, v in cols.items()})


def symbol_to_ensembl():
    import scanpy as sc
    a = sc.read_10x_h5(H5, gex_only=False)
    a.var_names_make_unique()
    v = a.var[a.var.feature_types.values == "Gene Expression"]
    return pd.Series(v.gene_ids.values, index=v.index)


def main():
    series = bmdm_series()
    pb = pickle.load(open(PB, "rb"))["pb"]
    sym2ens = symbol_to_ensembl()

    screen = {}
    for lane, df in pb.items():
        m = df.loc[df.index.intersection(sym2ens.index)]
        m.index = sym2ens[m.index].values
        screen[lane] = m.loc[~m.index.duplicated()]

    genes = series.index
    for m in screen.values():
        genes = genes.intersection(m.index)
    genes = sorted(genes)
    print(f"{len(genes)} genes shared between the dense series and the screen")

    ref = series.loc[genes]
    rows = []
    for n_t, times in (("dense 0/2/4/6/8/24 h", [0, 2, 4, 6, 8, 24]),
                       ("sparse 0/6/24 h", [0, 6, 24])):
        R = ref[times].values
        p = make_path(R, np.asarray(times, dtype=float), n_genes=2000,
                      center_genes=True)
        for lane, m in sorted(screen.items()):
            nt = [c for c in m.columns if c == "NT" or c.startswith("NTgrp")]
            X = log_cpm(m.loc[genes, nt]).values
            pos, res = place(p, X)
            for c, q, r in zip(nt, pos, res):
                rows.append(dict(reference=n_t, lane=lane,
                                 nominal_hours=LANE_HOUR[lane[0]], pool=c,
                                 estimated_hours=round(float(q), 3),
                                 residual=round(float(r), 4)))
    d = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    d.to_csv(os.path.join(OUT, "dense_reference.csv"), index=False)

    for name, g in d.groupby("reference", sort=False):
        print(f"\n{name}")
        for h, gg in g.groupby("nominal_hours"):
            e = gg.estimated_hours
            print(f"  nominal {h:>4.0f} h : estimated {e.mean():6.2f} h "
                  f"(range {e.min():.2f} to {e.max():.2f}, n = {len(e)})")
        err = (g.estimated_hours - g.nominal_hours).abs()
        print(f"  mean absolute error {err.mean():.2f} h; "
              f"Spearman {g.estimated_hours.corr(g.nominal_hours, method='spearman'):+.3f}")
    print(f"\nwrote {os.path.join(OUT, 'dense_reference.csv')}")


if __name__ == "__main__":
    main()
