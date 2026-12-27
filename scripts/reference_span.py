"""How much of the difference between the arms lies inside each kind of path.

Samples are centred within donor, so the profiles of a donor sum to zero over
both arms. The mean difference between the arms is then a combination of the
control profiles, and a path built from the control arm alone contains it in
its span. This script measures that in every comparison: for each held-out
donor it takes the mean arm difference of the other donors and reports the
share of its squared length that lies in the span of the path built from those
donors, for a control-only and for a pooled reference.

A share of one means that projecting out the span of the path, as the direction
test does, removes the whole of the difference that the donors share.

Writes results/reference_span.csv.

Author: Ariana Rahman
"""
import os

import numpy as np
import pandas as pd

from tclock.departure import path_basis
from datasets import comparisons
from run_estimates import OUT, held_out_path

N_GENES = 2000


def shares(c, reference_arms):
    """Share of the other donors' mean arm difference inside each held-out path."""
    L, meta = c.L, c.meta
    out, k = [], None
    for unit in sorted(meta.unit.unique()):
        path = held_out_path(c, unit, reference_arms, N_GENES)
        B = path_basis(path)
        k = B.shape[1]
        differences = []
        for other in meta.unit.unique():
            if other == unit:
                continue
            for t in c.times:
                sel = (meta.unit == other) & (meta.time == t)
                a = meta.index[sel & (meta.arm == c.treated)]
                b = meta.index[sel & (meta.arm == c.control)]
                if len(a) and len(b):
                    differences.append(L[a[0]].values[path.genes]
                                       - L[b[0]].values[path.genes])
        d = np.mean(differences, axis=0)
        d = d - d.mean()
        inside = B.T @ d
        out.append(float(inside @ inside / (d @ d)))
    return out, k


if __name__ == "__main__":
    rows = []
    for c in comparisons():
        for reference_arms in ("control", "pooled"):
            s, k = shares(c, reference_arms)
            rows.append(dict(dataset=c.label, reference=reference_arms,
                             path_dimensions=k,
                             smallest_share=round(min(s), 4),
                             largest_share=round(max(s), 4)))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "reference_span.csv"),
                              index=False)
