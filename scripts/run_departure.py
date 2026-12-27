"""The distance and direction tests of a departure, on every dataset.

For each comparison the script reports, with the donor or replicate as the
unit and against both a pooled and a control-only reference:

    the paired difference in distance from the path (the residual), with its
    interval and exact p value;
    the agreement in direction between units of the part of the arm difference
    that the path cannot express, with its exact sign-flip p value;
    the share of the consistent arm difference that lies in the span of the
    path, against the share k / d that a direction unrelated to the path
    would have.

Reference paths are built from held-out donors or replicates. The floor of the
exact tests is 2 / 2**n for n units: 0.25 at three, 0.0156 at seven.

Writes results/departure.csv.

Author: Ariana Rahman
"""
import os

import numpy as np
import pandas as pd

from tclock import place, estimate
from datasets import comparisons
from run_estimates import held_out_path

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "results")
N_GENES = 2000


def run(c, reference_arms="pooled"):
    """Place everything, then run the distance test and the direction test."""
    label, L, meta, times = c.label, c.L, c.meta, c.times
    treated, control, time_unit = c.treated, c.control, c.time_unit
    rt, rc, units, Vs, Ds = [], [], [], [], []
    from tclock.departure import (deviation_vectors, in_all_genes, _unit,
                                  alignment, alignment_p, path_basis, _prepare)
    for u in sorted(meta.unit.unique()):
        path = held_out_path(c, u, reference_arms, N_GENES)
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
        # Each unit has its own held-out path with its own genes, so every
        # vector is written into the space of all genes before the units are
        # brought together; they are then compared gene by gene.
        V = deviation_vectors(path, L[tc].values, L[cc].values, all_genes=True)
        Vs.append(_unit(V.mean(axis=1, keepdims=True), axis=0))
        d = _prepare(path, L[tc].values) - _prepare(path, L[cc].values)
        Ds.append((in_all_genes(path, d.mean(axis=1), len(L))[:, 0],
                   path_basis(path), np.asarray(path.genes)))

    V = np.concatenate(Vs, axis=1)
    a = alignment(V)
    p_align, floor, exact = alignment_p(V)
    r = estimate(np.array(rt), np.array(rc), cluster=np.array(units))
    # Each unit has its own held-out path, so the consistent difference is
    # projected with each unit's own basis and the shares averaged. The share is
    # read against the dimensional null k / d, the value an isotropic direction
    # would give, because without that the number only reports the dimension.
    from scipy.stats import beta as _beta
    alongs = []
    D_all = np.mean([d for d, _, _ in Ds], axis=0)
    tot = float(D_all @ D_all)
    for d, B, genes in Ds:
        own = D_all[genes]              # the shared difference on this path's genes
        proj = B @ (B.T @ own)
        alongs.append(float(proj @ proj) / float(own @ own))
    along_frac = float(np.mean(alongs))
    off_frac = 1.0 - along_frac
    k = int(Ds[0][1].shape[1])
    dim = int(len(path.genes)) - 1
    expected = k / dim
    along_p = float(_beta.sf(along_frac, k / 2.0, (dim - k) / 2.0))
    enrich = along_frac / expected
    cons = tot / float(np.mean([dd @ dd for dd, _, _ in Ds]))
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


if __name__ == "__main__":
    rows = []
    for c in comparisons():
        for mode in ("pooled", "control"):
            rows.append(run(c, mode))
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "departure.csv"), index=False)
    print(f"\nwrote {os.path.join(OUT, 'departure.csv')}")
