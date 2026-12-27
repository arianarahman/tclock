"""The public time courses, loaded into one shape.

Seven series give the twelve comparisons of the primary analysis. Five more,
which a search of GEO by design found after that analysis was fixed, give the
eight comparisons of `added_comparisons()`; the estimator and its settings are
the same for both sets.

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
    cpm       counts per million of the same genes and samples, not centred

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
    cpm: pd.DataFrame = None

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


def normalise(counts, unit, min_samples, with_cpm=False):
    """Counts to the matrix the estimator works on.

    With `with_cpm` the counts per million of the genes kept are returned as
    well, for a method that needs expression that has not been centred.
    """
    cpm = counts / counts.sum() * 1e6
    counts = counts.loc[(cpm > 1).sum(axis=1) >= min_samples]
    cpm = counts / counts.sum() * 1e6
    L = np.log2(cpm + 1)
    L = L.sub(L.mean(axis=1), axis=0)
    L = L.T.groupby(unit).transform(lambda z: z - z.mean()).T
    return (L, cpm) if with_cpm else L


def build(label, accession, counts, meta, min_samples, *rest, **options):
    """A Comparison from the counts of its samples."""
    L, cpm = normalise(counts, meta.unit, min_samples, with_cpm=True)
    return Comparison(label, accession, L, meta, *rest, cpm=cpm, **options)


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
        yield build(f"GSE266618 {cell} RHOG knockout", "GSE266618",
                    counts[meta.index], meta, 3,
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
        yield build(f"GSE272885 {name} knockout", "GSE272885",
                    c[meta.index], meta, 6,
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
    yield build("GSE305767 motor neurons, GSK-J4", "GSE305767", c, meta, 6,
                sorted(hours.values()),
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
        yield build(f"GSE209876 hepatocytes, {name}", "GSE209876",
                    c[meta.index], meta, 9,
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
    yield build("GSE165998 monocytes, DMOG", "GSE165998", counts, meta, 7,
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
    yield build(label, "GSE231458", c, meta, 9,
                sorted(hours.values()), "OA", "EtOH", "hours")


def gse168126():
    f = os.path.join(DATA, "GSE168126_Raw_counts_matrix.txt.gz")
    c = pd.read_csv(f, sep="\t", low_memory=False)
    c = c.groupby("gene_name").sum(numeric_only=True)
    pat = re.compile(r"^(?P<unit>[A-Za-z0-9]+)_(?P<arm>GFP|NICD3)_day_(?P<d>\d+)$")
    found = {s: pat.match(s).groupdict() for s in c.columns if pat.match(s)}
    meta = pd.DataFrame([dict(arm=v["arm"], time=float(v["d"]), unit=v["unit"])
                         for v in found.values()], index=list(found))
    yield build("GSE168126 airway epithelium, NICD3", "GSE168126",
                c[list(found)], meta, 6,
                sorted(meta.time.unique()), "NICD3", "GFP", "days",
                baseline=0.0)


def sample_sheet(accession):
    """Sample characteristics from the series matrix of a GEO series."""
    rows = {}
    path = os.path.join(DATA, f"{accession}_series_matrix.txt.gz")
    for line in gzip.open(path, "rt", errors="replace"):
        if not line.startswith("!Sample_"):
            continue
        key, *values = line.rstrip("\n").split("\t")
        values = [v.strip('"') for v in values]
        if key == "!Sample_characteristics_ch1" and ": " in values[0]:
            rows[values[0].split(": ")[0]] = [v.split(": ", 1)[1] for v in values]
        elif key in ("!Sample_title", "!Sample_description"):
            rows.setdefault(key[8:], values)
    return pd.DataFrame(rows)


def gse129486_counts():
    """Counts and sample sheet of GSE129486.

    The unstimulated sample of each line at 0 h is the start of the time
    course of every arm and is kept with the control arm, as the untreated
    0 h sample of GSE165998 is.
    """
    c = pd.read_csv(os.path.join(DATA, "GSE129486_rnaseq-data-1_gene-counts.tsv.gz"),
                    sep="\t", index_col=0)
    sheet = pd.read_csv(os.path.join(DATA, "GSE129486_rnaseq-data-1_metadata.tsv.gz"),
                        sep="\t", index_col="sample", keep_default_na=False)
    arm = {"None": "TNF", "TNF (1)": "TNF", "TNF (1) + IL17 (1)": "IL17_1",
           "TNF (1) + IL17 (10)": "IL17_10"}
    every = pd.DataFrame(dict(arm=sheet.stimulation.map(arm),
                              time=sheet.time.astype(float),
                              unit=sheet.cell_line)).loc[c.columns]
    return c, every


def gse129486():
    """Synovial fibroblasts of seven patients, TNF with and without IL-17A."""
    c, every = gse129486_counts()
    for treated, dose in (("IL17_1", "1 ng/mL"), ("IL17_10", "10 ng/mL")):
        meta = every[every.arm.isin([treated, "TNF"])]
        yield build(f"GSE129486 fibroblasts, IL-17A {dose} with TNF",
                    "GSE129486", c[meta.index], meta, 7,
                    sorted(meta.time.unique()), treated, "TNF", "hours")


def gse146532():
    """Bronchial epithelial cells of fifteen subjects, rhinovirus 1A.

    The deposited matrix holds log2 normalised counts, which are returned to
    the count scale so that they pass through the same steps as the others.
    """
    c = pd.read_csv(os.path.join(DATA, "GSE146532_genecounts.csv.gz"), index_col=0)
    c.columns = [k.split("_")[0] for k in c.columns]
    sheet = sample_sheet("GSE146532").set_index("description")
    meta = pd.DataFrame(dict(
        arm=np.where(sheet.treatment == "Uninfected", "Mock", "RV"),
        time=sheet["time point"].str.replace(" hours", "").astype(float),
        unit=sheet.subject_id), index=sheet.index).loc[c.columns]
    yield build("GSE146532 bronchial epithelium, rhinovirus", "GSE146532",
                2.0 ** c, meta, 15,
                sorted(meta.time.unique()), "RV", "Mock", "hours")


def gse327348():
    """Monocyte-derived macrophages of six donors: SM14, LPS and two controls.

    Every arm has a sample at 0 h, taken ten minutes after the stimulus, which
    is the baseline of the series.
    """
    c = pd.read_csv(os.path.join(DATA, "GSE327348_hMDM_SM14_time_course_counts.csv.gz"))
    c = c.drop(columns=["Genome.position", "Gene.name", "RNA.length"]
               ).groupby("ensembl_gene_id").sum()
    every = pd.DataFrame([dict(unit=k.split("_")[0], arm=k.split("_")[1],
                               time=float(k.split("_")[2].replace("h", "")))
                          for k in c.columns], index=c.columns)
    for treated, control, name in (("SM14", "Veh", "SM14 vs vehicle"),
                                   ("LPS", "Unt", "LPS vs untreated"),
                                   ("Veh", "Unt", "vehicle vs untreated")):
        meta = every[every.arm.isin([treated, control])]
        yield build(f"GSE327348 macrophages, {name}", "GSE327348",
                    c[meta.index], meta, 6,
                    sorted(meta.time.unique()), treated, control, "hours",
                    baseline=0.0)


def airway_sars2(accession, file, donors):
    """Bronchial epithelial cultures, SARS-CoV-2 against mock inoculation.

    Columns are named age group, donor, day and arm. The days after
    inoculation are 1, 3, 7 and 14.
    """
    c = pd.read_csv(os.path.join(DATA, file), sep="\t", index_col=0)
    c = c.drop(columns=["DESCRIPTION", "CHR", "START", "END", "STRAND", "GENE",
                        "GENETYPE"])
    parts = [k.split("-") for k in c.columns]
    meta = pd.DataFrame(dict(
        arm=[k[3] for k in parts],
        time=[float(k[2].replace("D", "").replace("d", "")) for k in parts],
        unit=[k[1] for k in parts]), index=c.columns)
    yield build(f"{accession} bronchial epithelium, SARS-CoV-2", accession,
                c, meta, donors, sorted(meta.time.unique()), "Virus", "Mock",
                "days")


def gse210223():
    """Fourteen donors of the first batch."""
    return airway_sars2(
        "GSE210223", "GSE210223_select_14codes_grch38gc37hG_geneCount.txt.gz", 14)


def gse299837():
    """Nine further donors, the second batch of the same laboratory.

    The record also holds the fourteen donors of GSE210223 again; only the
    file of the nine new donors is read.
    """
    return airway_sars2(
        "GSE299837", "GSE299837_b2_9codes_grch38gc37hG_geneCount.txt.gz", 9)


LOADERS = [gse266618, gse272885, gse305767, gse209876, gse165998, gse231458,
           gse168126]

# Series that meet the design rule of scripts/added_series.py and were not
# part of the primary analysis. The comparisons were fixed before they were run.
ADDED_LOADERS = [gse129486, gse146532, gse327348, gse210223, gse299837]


def comparisons(only=None, loaders=None):
    """Every comparison, or those whose label contains one of `only`."""
    for loader in (LOADERS if loaders is None else loaders):
        for c in loader():
            if only is None or any(k in c.label for k in only):
                yield c


def added_comparisons(only=None):
    """The comparisons of the series added by the search of GEO."""
    return comparisons(only, ADDED_LOADERS)
