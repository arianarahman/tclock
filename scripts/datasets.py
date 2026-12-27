"""The seven public time courses, loaded into one shape.

Each comparison is a perturbed arm and a control arm sampled over the same
timepoints in the same donors or replicates. `comparisons()` yields one
`Comparison` per pair of arms, with:

    L         log2(CPM + 1), genes by samples, centred per gene and then
              within each donor or replicate
    meta      one row per sample: arm, time, unit (the donor or replicate)
    times     the reference timepoints, in the units of `time_unit`
    baseline  a timepoint sampled in both arms before the stimulus began, at
              which a difference in timing cannot exist yet, or None
    late      the timepoints of the secondary analysis reported for the two
              CAR T studies, or None

Raw files are read from the folder named by TCLOCK_DATA (default: data/ at the
top of the repository), under the names they have in GEO. The README lists
them.

Author: Ariana Rahman
"""
import gzip
import os
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

DATA = os.environ.get("TCLOCK_DATA", os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))


@dataclass
class Comparison:
    label: str
    accession: str
    L: pd.DataFrame
    meta: pd.DataFrame
    times: list
    treated: str
    control: str
    time_unit: str
    baseline: float = None
    late: list = None

    @property
    def span(self):
        return float(self.times[-1] - self.times[0])

    @property
    def paired_times(self):
        """Timepoints at which at least one unit has both arms."""
        m = self.meta
        return [t for t in self.times
                if any(((m.unit == u) & (m.time == t) & (m.arm == self.treated)).any()
                       and ((m.unit == u) & (m.time == t) & (m.arm == self.control)).any()
                       for u in m.unit.unique())]


def normalise(counts, unit, min_samples):
    """Counts to the matrix the estimator works on."""
    cpm = counts / counts.sum() * 1e6
    counts = counts.loc[(cpm > 1).sum(axis=1) >= min_samples]
    L = np.log2(counts / counts.sum() * 1e6 + 1)
    L = L.sub(L.mean(axis=1), axis=0)
    return L.T.groupby(unit).transform(lambda z: z - z.mean()).T


def gse266618_counts():
    """Counts and sample sheet of GSE266618, both cell types."""
    sm = os.path.join(DATA, "GSE266618_series_matrix.txt.gz")
    ex = [l.rstrip("\n").replace('"', "").split("\t")[1:]
          for l in gzip.open(sm, "rt")
          if l.startswith(("!Sample_title", "!Sample_description"))]
    T, Q = (ex[0], ex[1]) if ex[0][0].startswith("CD") else (ex[1], ex[0])
    d = pd.DataFrame([t.split(", ") for t in T],
                     columns=["cell", "t", "g", "donor"], index=Q)
    d["unit"] = d.donor.str[-2:]
    d["time"] = d.t.str.replace("h", "").astype(float)
    d["arm"] = d.g.map({"SafeHarbor": "Ctrl", "RHOG": "RHOG"})
    counts = pd.read_csv(os.path.join(DATA, "GSE266618_counts.csv.gz"),
                         index_col=0)
    return counts, d[["cell", "arm", "time", "unit"]]


def gse266618():
    counts, d = gse266618_counts()
    for cell in ("CD8", "CD4"):
        meta = d[d.cell == cell]
        yield Comparison(f"GSE266618 {cell} RHOG knockout", "GSE266618",
                         normalise(counts[meta.index], meta.unit, 3), meta,
                         sorted(meta.time.unique()), "RHOG", "Ctrl", "hours",
                         baseline=0.0, late=[72.0, 168.0])


def gse272885():
    f = os.path.join(DATA, "GSE272885_02a_dkotrna_txcounts.txt.gz")
    c = pd.read_csv(f, sep="\t", index_col=0)
    every = pd.DataFrame([dict(arm=s[0], time=float(s.split("_")[1]),
                               unit=s.split("_")[2]) for s in c.columns],
                         index=c.columns)
    for ko, name in (("N", "NR4A1"), ("S", "SOCS3"), ("D", "NR4A1+SOCS3")):
        meta = every[every.arm.isin(["G", ko])]
        yield Comparison(f"GSE272885 {name} knockout", "GSE272885",
                         normalise(c[meta.index], meta.unit, 6), meta,
                         sorted(meta.time.unique()), ko, "G", "hours",
                         baseline=0.0, late=[24.0, 72.0])


def gse305767():
    c = pd.read_csv(os.path.join(DATA, "GSE305767_allSample_raw_counts.txt.gz"), sep="\t",
                    index_col=0).drop(columns=["Exonic.gene.sizes"])
    hours = {"D4": 96.0, "D4H8": 104.0, "D5": 120.0, "D6": 144.0}
    meta = pd.DataFrame(
        [dict(time=hours[k.split("_biol")[0].replace("_GSKJ4", "")],
              arm="GSKJ4" if "GSKJ4" in k else "Ctrl", unit="rep" + k[-1])
         for k in c.columns], index=c.columns)
    yield Comparison("GSE305767 motor neurons, GSK-J4", "GSE305767",
                     normalise(c, meta.unit, 6), meta, sorted(hours.values()),
                     "GSKJ4", "Ctrl", "hours")


def gse209876():
    folder = os.path.join(DATA, "GSE209876_RAW")
    cols = {}
    for f in sorted(os.listdir(folder)):
        name = f.split("_", 1)[1].replace("_STAR_ReadsPerGene.tab.gz", "")
        s = pd.read_csv(os.path.join(folder, f), sep="\t", header=None,
                        index_col=0)
        cols[name] = s[3][~s.index.str.startswith("N_")]
    c = pd.DataFrame(cols)
    pat = re.compile(r"([A-Za-z0-9]+)_D(\d)_TC(\d)")
    every = pd.DataFrame([dict(arm=pat.match(k).group(1),
                               time=float(pat.match(k).group(2)),
                               unit="TC" + pat.match(k).group(3))
                          for k in c.columns], index=c.columns)
    for treated, control, name in (("Rab35", "Scr", "Rab35 vs scrambled"),
                                   ("Scr", "Mock", "scrambled vs mock"),
                                   ("Rab35", "Mock", "Rab35 vs mock")):
        meta = every[every.arm.isin([treated, control])]
        yield Comparison(f"GSE209876 hepatocytes, {name}", "GSE209876",
                         normalise(c[meta.index], meta.unit, 9), meta,
                         sorted(meta.time.unique()), treated, control, "days")


def gse165998():
    raw = pd.read_csv(os.path.join(DATA, "GSE165998_Raw_counts_matrix.txt.gz"), sep="\t",
                      index_col="Sample.name")
    meta = raw[["Treatment", "Time", "Donor"]].copy()
    meta.columns = ["arm", "time", "unit"]
    meta["time"] = meta.time.astype(float)
    counts = raw.drop(columns=["Index", "Total.Read.Pairs", "Treatment",
                               "Donor", "Time"]).T
    counts.columns = meta.index
    yield Comparison("GSE165998 monocytes, DMOG", "GSE165998",
                     normalise(counts, meta.unit, 7), meta,
                     sorted(meta.time.unique()), "T", "U", "hours")


UNLISTED_DONORS = ["D18"]      # in the GSE231458 count matrix, not in the series


def gse231458(listed_only=True):
    f = os.path.join(DATA, "GSE231458_all_samples.fragments_per_gene.txt.gz")
    c = pd.read_csv(f, sep="\t", index_col=0)
    c = c.loc[[i for i in c.index if str(i).startswith("ENSG")]]
    if listed_only:
        c = c[[s for s in c.columns if s.split("-")[0] not in UNLISTED_DONORS]]
    hours = {"30m": 0.5, "3h": 3.0, "24h": 24.0, "48h": 48.0, "72h": 72.0}
    meta = pd.DataFrame([dict(arm=s.split("-")[1], time=hours[s.split("-")[2]],
                              unit=s.split("-")[0]) for s in c.columns],
                        index=c.columns)
    label = "GSE231458 CD4 T cells, oleic acid"
    if not listed_only:
        label += ", with the unlisted donor"
    yield Comparison(label, "GSE231458", normalise(c, meta.unit, 9), meta,
                     sorted(hours.values()), "OA", "EtOH", "hours")


def gse168126():
    f = os.path.join(DATA, "GSE168126_Raw_counts_matrix.txt.gz")
    c = pd.read_csv(f, sep="\t", low_memory=False)
    c = c.groupby("gene_name").sum(numeric_only=True)
    pat = re.compile(r"^(?P<unit>[A-Za-z0-9]+)_(?P<arm>GFP|NICD3)_day_(?P<d>\d+)$")
    found = {s: pat.match(s).groupdict() for s in c.columns if pat.match(s)}
    meta = pd.DataFrame([dict(arm=v["arm"], time=float(v["d"]), unit=v["unit"])
                         for v in found.values()], index=list(found))
    yield Comparison("GSE168126 airway epithelium, NICD3", "GSE168126",
                     normalise(c[list(found)], meta.unit, 6), meta,
                     sorted(meta.time.unique()), "NICD3", "GFP", "days",
                     baseline=0.0)


LOADERS = [gse266618, gse272885, gse305767, gse209876, gse165998, gse231458,
           gse168126]


def comparisons(only=None):
    """Every comparison, or those whose label contains one of `only`."""
    for loader in LOADERS:
        for c in loader():
            if only is None or any(k in c.label for k in only):
                yield c
