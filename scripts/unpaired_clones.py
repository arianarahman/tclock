"""A series that was examined and set aside: arms that cannot be paired.

GSE210498: MCF10A cells induced to undergo an epithelial-mesenchymal
transition, two JUNB-knockout clones and two wild-type clones, two replicates,
0, 6, 24 and 72 hours. A knockout clone has no matched control; it can only be
compared with a different clone. The script places every sample on a path built
from the other replicate and reports, at 6, 24 and 72 hours, the difference in
position between the genotypes beside the difference between the two clones of
the same genotype. Writes results/unpaired_clones.csv.

Author: Ariana Rahman
"""
import os

import numpy as np
import pandas as pd

from tclock import make_path, place
from datasets import normalise, DATA

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "results")
TIMES = [0.0, 6.0, 24.0, 72.0]
HOURS = {"CTRL": 0.0, "H6": 6.0, "H24": 24.0, "H72": 72.0}

if __name__ == "__main__":
    c = pd.read_csv(os.path.join(
        DATA, "GSE210498_counts_JUNB_WT_Mut_RNA_seq.txt.gz"), sep="\t",
        index_col=0)
    meta = pd.DataFrame([dict(unit=k.split("_")[0], clone=k.split("_")[1],
                              time=HOURS[k.split("_")[2]]) for k in c.columns],
                        index=c.columns)
    L = normalise(c, meta.unit, 8)
    position = {}
    for u in sorted(meta.unit.unique()):
        keep = meta.index[meta.unit != u]
        ref = np.stack([L[keep[meta.loc[keep, "time"] == t]].mean(axis=1).values
                        for t in TIMES], axis=1)
        path = make_path(ref, TIMES)
        cols = list(meta.index[meta.unit == u])
        position.update(dict(zip(cols, place(path, L[cols].values)[0])))
    meta["position"] = pd.Series(position)
    w = meta[meta.time > 0].pivot_table(index=["unit", "time"], columns="clone",
                                        values="position")
    rows = []
    for label, d in (
            ("knockout clones minus wild-type clones",
             w[["KO1", "KO65"]].mean(axis=1) - w[["WT2", "WT27"]].mean(axis=1)),
            ("wild-type clone WT2 minus wild-type clone WT27", w.WT2 - w.WT27),
            ("knockout clone KO1 minus knockout clone KO65", w.KO1 - w.KO65)):
        rows.append(dict(comparison=label, mean_difference_h=round(d.mean(), 2),
                         smallest=round(d.min(), 2), largest=round(d.max(), 2),
                         mean_absolute_difference_h=round(d.abs().mean(), 2),
                         n=len(d)))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "unpaired_clones.csv"), index=False)
    print(out.to_string(index=False))
