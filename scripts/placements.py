"""Where every sample sits: the per-sample table behind the estimates.

results/placements.csv has one row per sample of every comparison, with the
position and residual it receives on a path built from the other donors or
replicates with both arms pooled. results/path_projection.csv has the first two
principal axes of one such path, for donor D1 of the CD8 series, with that
donor's own samples projected onto them, so that a placement can be drawn.

Author: Ariana Rahman
"""
import os

import numpy as np
import pandas as pd

from tclock import place
from datasets import comparisons
from run_estimates import OUT, held_out_path, place_all

PROJECTED = "GSE266618 CD8 RHOG knockout"


def projection(c, unit):
    """One unit's reference path and samples on the path's first two axes."""
    path = held_out_path(c, unit)
    curve = np.asarray(path.curve)              # (n_grid, n_genes), unit rows
    mean = curve.mean(axis=0)
    _, _, Vt = np.linalg.svd(curve - mean, full_matrices=False)
    axes = Vt[:2]
    rows = [dict(kind="path", donor="", arm="", time=round(float(g), 3),
                 x=round(float(x), 5), y=round(float(y), 5), position=np.nan)
            for g, (x, y) in zip(path.grid, (curve - mean) @ axes.T)]
    cols = list(c.meta.index[c.meta.unit == unit])
    X = c.L[cols].values[path.genes]
    X = X - X.mean(axis=0)
    X = X / np.linalg.norm(X, axis=0)
    pos, _ = place(path, c.L[cols].values)
    for s, (x, y), p in zip(cols, (X.T - mean) @ axes.T, pos):
        arm = "perturbed" if c.meta.loc[s, "arm"] == c.treated else "control"
        rows.append(dict(kind="sample", donor=unit, arm=arm,
                         time=float(c.meta.loc[s, "time"]),
                         x=round(float(x), 5), y=round(float(y), 5),
                         position=round(float(p), 3)))
    return rows


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for c in comparisons():
        placed = place_all(c)
        for s, r in placed.iterrows():
            rows.append(dict(
                dataset=c.label, sample=s, donor=r.unit,
                arm="perturbed" if r.arm == c.treated else "control",
                time=float(r.time), time_unit=c.time_unit,
                position=round(float(r.position), 4),
                residual=round(float(r.residual), 5)))
        if c.label == PROJECTED:
            unit = sorted(c.meta.unit.unique())[0]
            pd.DataFrame(projection(c, unit)).to_csv(
                os.path.join(OUT, "path_projection.csv"), index=False)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "placements.csv"), index=False)
    print(f"wrote placements.csv ({len(rows)} samples) and path_projection.csv")
