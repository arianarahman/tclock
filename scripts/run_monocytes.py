"""GSE165998: seven donors, the dataset the replication problem needed.

Primary human monocytes from seven healthy donors, cultured with and without
DMOG, a hypoxia-mimetic HIF prolyl hydroxylase inhibitor, sampled at 0, 2, 10
and 24 hours, with the treated and untreated arms paired within each donor.

Seven donors means seven independent units, so the exact sign-flip floor is
2 / 2**7 = 0.0156 and a permutation test can return a significant result with
the donor as the unit of replication, which three donors never can. The
timepoint spacing, 2 to 14 hours, also satisfies the spacing rule.

Writes results/monocytes.csv.

Author: Ariana Rahman
"""
import os

import numpy as np
import pandas as pd

from tclock import make_path, place, estimate

RAW = os.environ.get("MONO_RAW", "/tmp/mono/counts.txt.gz")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "results")
TIMES = [0.0, 2.0, 10.0, 24.0]
PAIR_TIMES = [2.0, 10.0, 24.0]          # 0 h has no treated counterpart
N_GENES = 2000


def load():
    df = pd.read_csv(RAW, sep="\t", index_col="Sample.name")
    meta = df[["Treatment", "Donor", "Time"]].copy()
    meta["Time"] = meta["Time"].astype(float)
    counts = df.drop(columns=["Index", "Total.Read.Pairs", "Treatment",
                              "Donor", "Time"]).T
    counts.columns = meta.index
    cpm = counts / counts.sum() * 1e6
    counts = counts.loc[(cpm > 1).sum(axis=1) >= 7]
    L = np.log2(counts / counts.sum() * 1e6 + 1)
    L = L.sub(L.mean(axis=1), axis=0)
    L = L.T.groupby(meta["Donor"]).transform(lambda z: z - z.mean()).T
    return L, meta


def run(L, meta, reference_arms="pooled", n_genes=N_GENES):
    arms = ["T", "U"] if reference_arms == "pooled" else ["U"]
    pos, off = {}, {}
    for donor in sorted(meta.Donor.unique()):
        keep = meta.index[(meta.Donor != donor) & meta.Treatment.isin(arms)]
        ref = np.stack([L[keep[meta.loc[keep, "Time"] == t]].mean(axis=1).values
                        for t in TIMES], axis=1)
        path = make_path(ref, TIMES, n_genes=n_genes)
        cols = list(meta.index[meta.Donor == donor])
        p, o = place(path, L[cols].values)
        pos.update(dict(zip(cols, p)))
        off.update(dict(zip(cols, o)))

    a, b, ao, bo, units = [], [], [], [], []
    for donor in sorted(meta.Donor.unique()):
        for t in PAIR_TIMES:
            sel = (meta.Donor == donor) & (meta.Time == t)
            k = meta.index[sel & (meta.Treatment == "T")]
            w = meta.index[sel & (meta.Treatment == "U")]
            if len(k) and len(w):
                a.append(pos[k[0]]); b.append(pos[w[0]])
                ao.append(off[k[0]]); bo.append(off[w[0]])
                units.append(donor)
    return (np.array(a), np.array(b), np.array(ao), np.array(bo),
            np.array(units))


if __name__ == "__main__":
    L, meta = load()
    print(f"{L.shape[0]} genes, {L.shape[1]} samples, "
          f"{meta.Donor.nunique()} donors: {sorted(meta.Donor.unique())}")
    rows = []
    for ref_mode in ("pooled", "control"):
        a, b, ao, bo, units = run(L, meta, ref_mode)
        for stat, x, y in (("position", a, b), ("residual", ao, bo)):
            for how, cl in (("pairs as units", None),
                            ("donor as unit", units)):
                r = estimate(x, y, cluster=cl)
                print(f"{ref_mode:<8s} {stat:<9s} {how:<15s} {r}")
                rows.append(dict(dataset="GSE165998 monocytes, DMOG",
                                 reference=ref_mode, statistic=stat,
                                 units=how, shift=round(r.shift, 4),
                                 ci_low=round(r.ci_low, 4),
                                 ci_high=round(r.ci_high, 4),
                                 n_pairs=r.n_pairs, n_units=r.n_units,
                                 same_direction=r.same_direction,
                                 p_value=round(r.p_value, 6),
                                 p_floor=round(r.p_floor, 6)))
    print("\nGene-number stability, position, donor as unit:")
    for ng in (200, 500, 2000, 5000):
        a, b, _, _, units = run(L, meta, "pooled", n_genes=ng)
        r = estimate(a, b, cluster=units)
        print(f"  {ng:>5d} genes: {r}")
        rows.append(dict(dataset=f"GSE165998 monocytes, {ng} genes",
                         reference="pooled", statistic="position",
                         units="donor as unit", shift=round(r.shift, 4),
                         ci_low=round(r.ci_low, 4), ci_high=round(r.ci_high, 4),
                         n_pairs=r.n_pairs, n_units=r.n_units,
                         same_direction=r.same_direction,
                         p_value=round(r.p_value, 6),
                         p_floor=round(r.p_floor, 6)))
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "monocytes.csv"), index=False)
    print(f"\nwrote {os.path.join(OUT, 'monocytes.csv')}")
