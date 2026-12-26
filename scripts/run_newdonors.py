"""Two more multi-donor, two-arm, four-timepoint experiments, found by screening GEO.

An automated screen of 568 GEO series matrices for the design the method wants
(five or more donors, two arms, four or more timepoints) returned 28 matches.
These are the two cleanest, and between them they cover both a drug and a
genetic perturbation:

GSE231458  resting primary human CD4+ T cells from nine donors, oleic acid
           against an ethanol vehicle, at 0.5, 3, 24, 48 and 72 hours. A
           vehicle-matched control and the right cell type.
GSE168126  primary human bronchial epithelial cells from six donors, lentivirus
           expressing NICD3 against an empty GFP lentivirus, at air-liquid
           interface days 0, 3, 5 and 7. Six donors, two arms, four timepoints,
           48 libraries: the design this work recommends, already run by
           someone else.

Nine and six donors put the exact sign-flip floor at 2 / 2**9 = 0.0039 and
2 / 2**6 = 0.031 with the donor as the unit of replication.

Writes results/new_donors.csv.

Author: Ariana Rahman
"""
import os
import re

import numpy as np
import pandas as pd

from tclock import make_path, place, estimate

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "results")
RAW = os.environ.get("NEWDONOR_RAW", "/tmp/new")


def normalise(counts, donor, min_samples):
    cpm = counts / counts.sum() * 1e6
    counts = counts.loc[(cpm > 1).sum(axis=1) >= min_samples]
    L = np.log2(counts / counts.sum() * 1e6 + 1)
    L = L.sub(L.mean(axis=1), axis=0)
    return L.T.groupby(donor).transform(lambda z: z - z.mean()).T


def load_gse231458():
    f = os.path.join(RAW, "GSE231458_all_samples.fragments_per_gene.txt.gz")
    c = pd.read_csv(f, sep="\t", index_col=0)
    c = c.loc[[i for i in c.index if str(i).startswith("ENSG")]]
    hours = {"30m": 0.5, "3h": 3.0, "24h": 24.0, "48h": 48.0, "72h": 72.0}
    meta = pd.DataFrame([dict(donor=s.split("-")[0], arm=s.split("-")[1],
                              hours=hours[s.split("-")[2]]) for s in c.columns],
                        index=c.columns)
    return normalise(c, meta.donor, 9), meta, sorted(hours.values()), "OA", "EtOH"


def load_gse168126():
    f = os.path.join(RAW, "GSE168126_Raw_counts_matrix.txt.gz")
    c = pd.read_csv(f, sep="\t")
    c = c.groupby("gene_name").sum(numeric_only=True)
    pat = re.compile(r"^(?P<donor>[A-Za-z0-9]+)_(?P<arm>GFP|NICD3)_day_(?P<d>\d+)$")
    rows = {s: pat.match(s).groupdict() for s in c.columns if pat.match(s)}
    meta = pd.DataFrame([dict(donor=v["donor"], arm=v["arm"],
                              hours=float(v["d"])) for v in rows.values()],
                        index=list(rows))
    c = c[list(rows)]
    return (normalise(c, meta.donor, 6), meta, sorted(meta.hours.unique()),
            "NICD3", "GFP")


def run(L, meta, times, treated, control, reference_arms="pooled",
        n_genes=2000):
    arms = [treated, control] if reference_arms == "pooled" else [control]
    pos, off = {}, {}
    for donor in sorted(meta.donor.unique()):
        keep = meta.index[(meta.donor != donor) & meta.arm.isin(arms)]
        ref = np.stack([L[keep[meta.loc[keep, "hours"] == t]].mean(axis=1).values
                        for t in times], axis=1)
        path = make_path(ref, times, n_genes=n_genes)
        cols = list(meta.index[meta.donor == donor])
        p, o = place(path, L[cols].values)
        pos.update(dict(zip(cols, p)))
        off.update(dict(zip(cols, o)))

    a, b, ao, bo, units = [], [], [], [], []
    for donor in sorted(meta.donor.unique()):
        for t in times:
            sel = (meta.donor == donor) & (meta.hours == t)
            k = meta.index[sel & (meta.arm == treated)]
            w = meta.index[sel & (meta.arm == control)]
            if len(k) and len(w):
                a.append(pos[k[0]]); b.append(pos[w[0]])
                ao.append(off[k[0]]); bo.append(off[w[0]])
                units.append(donor)
    return (np.array(a), np.array(b), np.array(ao), np.array(bo),
            np.array(units))


DATASETS = {
    "GSE231458 CD4 T cells, oleic acid": (load_gse231458, "hours"),
    "GSE168126 airway epithelium, NICD3": (load_gse168126, "days"),
}


if __name__ == "__main__":
    rows = []
    for label, (loader, unit) in DATASETS.items():
        L, meta, times, treated, control = loader()
        print(f"\n=== {label}")
        print(f"{L.shape[0]} genes, {L.shape[1]} samples, "
              f"{meta.donor.nunique()} donors {sorted(meta.donor.unique())}, "
              f"times {times} {unit}")
        for ref_mode in ("pooled", "control"):
            a, b, ao, bo, units = run(L, meta, times, treated, control, ref_mode)
            for stat, x, y in (("position", a, b), ("residual", ao, bo)):
                for how, cl in (("pairs as units", None),
                                ("donor as unit", units)):
                    r = estimate(x, y, cluster=cl)
                    print(f"  {ref_mode:<8s} {stat:<9s} {how:<15s} {r}")
                    rows.append(dict(dataset=label, reference=ref_mode,
                                     statistic=stat, units=how, unit_of_time=unit,
                                     shift=round(r.shift, 4),
                                     ci_low=round(r.ci_low, 4),
                                     ci_high=round(r.ci_high, 4),
                                     n_pairs=r.n_pairs, n_units=r.n_units,
                                     same_direction=r.same_direction,
                                     p_value=round(r.p_value, 6),
                                     p_floor=round(r.p_floor, 6)))
        print("  gene-number stability, position, donor as unit:")
        for ng in (200, 500, 2000, 5000):
            a, b, _, _, units = run(L, meta, times, treated, control,
                                    "pooled", n_genes=ng)
            r = estimate(a, b, cluster=units)
            print(f"    {ng:>5d} genes: {r}")
            rows.append(dict(dataset=f"{label}, {ng} genes", reference="pooled",
                             statistic="position", units="donor as unit",
                             unit_of_time=unit, shift=round(r.shift, 4),
                             ci_low=round(r.ci_low, 4),
                             ci_high=round(r.ci_high, 4), n_pairs=r.n_pairs,
                             n_units=r.n_units,
                             same_direction=r.same_direction,
                             p_value=round(r.p_value, 6),
                             p_floor=round(r.p_floor, 6)))
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "new_donors.csv"), index=False)
    print(f"\nwrote {os.path.join(OUT, 'new_donors.csv')}")
