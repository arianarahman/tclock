"""How well a position is read between timepoints, as the reference is thinned.

A shift of a few hours is a statement about where a sample lies between two
sampled timepoints. Public data hold one truth against which that can be
checked, the time at which a control sample was taken, and one series samples
densely enough to ask how the answer depends on the design: synovial
fibroblasts of seven patients given TNF and collected at 0, 2, 4, 6, 8, 10,
12, 18 and 24 h (GSE129486).

A design is a subset of the nine timepoints that keeps 0 and 24 h and at least
one timepoint between them. For every design, every donor and every interior
timepoint the design leaves out, that donor's sample is placed on a path
through the design's timepoints built from the other six donors. The sample
that is placed takes no part in the preprocessing: genes are filtered and
centred on the reference samples, which are the other donors at the design's
timepoints, and the donor in question is centred on its own samples at the
design's timepoints, the sample being placed left out of that mean. Nothing
else about a timepoint that is left out is used.

Each placement gives an error in time. It also gives two offsets that are
known by design, because the donor's samples at the two neighbouring reference
timepoints are placed on the same path: the sample is behind the one taken at
the following timepoint, and ahead of the one taken at the previous timepoint,
by known numbers of hours.

Writes results/calibration_positions.csv, one row per placement, and
results/calibration_summary.csv, which groups the placements by the gap
between the two reference timepoints on either side of the sample and, for
named designs, by the time window.

With the argument raptor (needs R with RAPToR, see README) the named designs
are staged with RAPToR as well, on the same donors and timepoints and with
its genes chosen on the reference samples of each placement, and its ages are
added to both tables.

With the argument joint the placements are repeated with the sample placed
taking part in the filter and in the centring, as a perturbed sample does in
an analysis, and results/calibration_preprocessing.csv sets the errors of the
two side by side.

Author: Ariana Rahman
"""
import itertools
import os
import subprocess
import sys

import numpy as np
import pandas as pd

from tclock import make_path, place
from datasets import gse129486_counts
from run_estimates import OUT, N_GENES

HERE = os.path.dirname(os.path.abspath(__file__))
MIN_SAMPLES = 7                     # as in the analysis of the series
EDGE = 0.02                         # as in held_out_timepoint.py

# Designs that are reported one by one. The first is every timepoint but the
# one being placed; the others thin the reference, the last two to the
# timepoints of GSE165998 and to three timepoints.
NAMED = {
    "every other timepoint": (0.0, 4.0, 8.0, 12.0, 24.0),
    "0, 6, 12, 24 h": (0.0, 6.0, 12.0, 24.0),
    "0, 2, 10, 24 h": (0.0, 2.0, 10.0, 24.0),
    "0, 12, 24 h": (0.0, 12.0, 24.0),
}
WINDOWS = ((2.0, 6.0, "2 to 6 h"), (8.0, 12.0, "8 to 12 h"), (18.0, 18.0, "18 h"))


def control_arm():
    counts, every = gse129486_counts()
    meta = every[every.arm == "TNF"]
    return counts[meta.index], meta


def designs(times):
    """Every design, as a sorted tuple of timepoints."""
    inner = times[1:-1]
    for n in range(1, len(inner)):
        for kept in itertools.combinations(inner, n):
            yield (times[0],) + kept + (times[-1],)


def retained(counts, meta, design, donor, time, joint=False):
    """The samples of one placement, normalised without the sample placed.

    The steps are those of `datasets.normalise`, written with arrays because
    they are repeated for every placement. Genes are kept and centred on the
    reference samples alone, and the donor is centred on its samples at the
    design's timepoints. With `joint` the sample placed takes part in all
    three, as a perturbed sample does in an analysis; the two are compared in
    results/calibration_preprocessing.csv.
    """
    of_donor = meta.unit == donor
    others = meta.index[~of_donor & meta.time.isin(design)]
    own = meta.index[of_donor & meta.time.isin(design)]
    keep = others.append(own).append(meta.index[of_donor & (meta.time == time)])
    c = counts[keep].values
    fit = np.arange(len(keep)) < (len(keep) if joint else len(others))
    c = c[(c[:, fit] / c[:, fit].sum(axis=0) * 1e6 > 1).sum(axis=1) >= MIN_SAMPLES]
    L = np.log2(c / c.sum(axis=0) * 1e6 + 1)
    L = L - L[:, fit].mean(axis=1, keepdims=True)
    unit = meta.unit[keep].values
    for u in np.unique(unit):
        cols = np.flatnonzero(unit == u)
        centre = cols if joint or u != donor else cols[:len(own)]
        L[:, cols] -= L[:, centre].mean(axis=1, keepdims=True)
    return pd.DataFrame(L, columns=keep)


def placements(counts, meta, joint=False):
    times = tuple(sorted(meta.time.unique()))
    sample = {(u, t): s for s, u, t in zip(meta.index, meta.unit, meta.time)}
    names = {v: k for k, v in NAMED.items()}
    rows = []
    for design in designs(times):
        left_out = [t for t in times[1:-1] if t not in design]
        for donor in sorted(meta.unit.unique()):
            others = meta.index[(meta.unit != donor) & meta.time.isin(design)]
            for t in left_out:
                L = retained(counts, meta, design, donor, t, joint)
                ref = np.stack([L[others[meta.loc[others, "time"] == v]]
                                .mean(axis=1).values for v in design], axis=1)
                path = make_path(ref, design, n_genes=N_GENES)
                before = max(v for v in design if v < t)
                after = min(v for v in design if v > t)
                cols = [sample[donor, t], sample[donor, before], sample[donor, after]]
                pos = place(path, L[cols].values)[0]
                rows.append(dict(
                    design=", ".join(f"{v:g}" for v in design),
                    named=names.get(design,
                                    "one timepoint left out"
                                    if len(design) == len(times) - 1 else ""),
                    n_reference_timepoints=len(design), donor=donor, time=t,
                    previous=before, following=after, gap=after - before,
                    position=float(pos[0]), position_previous=float(pos[1]),
                    position_following=float(pos[2])))
        print(f"design {rows[-1]['design']:<28s} done", flush=True)
    return pd.DataFrame(rows)


def stage_with_raptor(counts, meta, d):
    """RAPToR's age for the placements of the named designs."""
    work = os.path.join(os.path.dirname(HERE), "work", "raptor", "calibration")
    os.makedirs(work, exist_ok=True)
    cpm = counts / counts.sum() * 1e6
    cpm.loc[(cpm > 1).any(axis=1)].to_csv(os.path.join(work, "cpm.csv"))
    pd.DataFrame(dict(sample=meta.index, unit=meta.unit.values,
                      time=meta.time.values, role="control")
                 ).to_csv(os.path.join(work, "meta.csv"), index=False)
    sample = {(u, t): s for s, u, t in zip(meta.index, meta.unit, meta.time)}
    todo = d[d.named != ""]
    jobs = []
    for (design, donor), g in todo.groupby(["design", "donor"]):
        kept = [float(v) for v in design.split(", ")]
        job = f"{design}|{donor}"
        for s in meta.index[(meta.unit != donor) & meta.time.isin(kept)]:
            jobs.append(dict(job=job, sample=s, role="reference"))
        for t in sorted(set(g.time) | set(g.previous) | set(g.following)):
            jobs.append(dict(job=job, sample=sample[donor, t], role="query"))
    pd.DataFrame(jobs).to_csv(os.path.join(work, "jobs.csv"), index=False)
    r = subprocess.run([os.environ.get("TCLOCK_RSCRIPT", "Rscript"),
                        os.path.join(HERE, "raptor.R"), work, "control", "jobs",
                        str(MIN_SAMPLES)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2000:]); print(r.stderr[-2000:])
        raise RuntimeError("RAPToR failed on the calibration designs")
    ages = pd.read_csv(os.path.join(work, "ages_jobs.csv"))
    age = {(j, s): a for j, s, a in zip(ages.job, ages["sample"], ages.age)}
    for col, when in (("raptor_age", "time"), ("raptor_age_previous", "previous"),
                      ("raptor_age_following", "following")):
        d[col] = [age.get((f"{r.design}|{r.donor}", sample[r.donor, r[when]]), np.nan)
                  for _, r in d.iterrows()]
    return d


def errors(g, prefix, label):
    """Summary of one method over a group of placements."""
    pos = g["position" if prefix == "" else "raptor_age"]
    prev = g[("position" if prefix == "" else "raptor_age") + "_previous"]
    foll = g[("position" if prefix == "" else "raptor_age") + "_following"]
    err = pos - g.time
    edge = EDGE * g.gap
    return {
        f"{label}_mean_error": round(float(err.mean()), 3),
        f"{label}_mean_abs_error": round(float(err.abs().mean()), 3),
        f"{label}_share_between_neighbours": round(float(
            ((pos > g.previous + edge) & (pos < g.following - edge)).mean()), 3),
        # a delay known by design: behind the sample of the following timepoint
        f"{label}_delay_recovered": round(float(
            (foll - pos).sum() / (g.following - g.time).sum()), 3),
        # an advance known by design: ahead of the sample of the previous one
        f"{label}_advance_recovered": round(float(
            (pos - prev).sum() / (g.time - g.previous).sum()), 3),
    }


def summarise(d):
    rows = []
    groups = [("gap between neighbouring reference timepoints", f"{k:g} h", g)
              for k, g in d.groupby("gap")]
    for name in ["one timepoint left out"] + list(NAMED):
        g = d[d.named == name]
        groups.append(("design", name, g))
        for lo, hi, window in WINDOWS:
            w = g[(g.time >= lo) & (g.time <= hi)]
            if len(w):
                groups.append(("design and time window", f"{name}; {window}", w))
    for kind, label, g in groups:
        row = dict(grouping=kind, group=label, n_placements=len(g),
                   n_designs=g.design.nunique(),
                   mean_gap=round(float(g.gap.mean()), 2),
                   mean_abs_error_nearest_timepoint=round(float(np.minimum(
                       g.time - g.previous, g.following - g.time).mean()), 3))
        row.update(errors(g, "", "tclock"))
        if "raptor_age" in g and g.raptor_age.notna().all():
            row.update(errors(g, "raptor", "raptor"))
        rows.append(row)
    return pd.DataFrame(rows)


def preprocessing(d, j):
    """Errors with the sample placed kept out of, and taking part in, the
    preprocessing."""
    d = d.assign(error=(d.position - d.time).abs())
    d["error_joint"] = (j.position - j.time).abs().values
    rows = []
    groups = [("gap between neighbouring reference timepoints", f"{k:g} h", g)
              for k, g in d.groupby("gap")]
    groups += [("design", name, d[d.named == name])
               for name in ["one timepoint left out"] + list(NAMED)]
    for kind, label, g in groups:
        rows.append(dict(grouping=kind, group=label, n_placements=len(g),
                         mean_abs_error=round(float(g.error.mean()), 3),
                         mean_abs_error_joint=round(float(g.error_joint.mean()), 3)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    counts, meta = control_arm()
    target = os.path.join(OUT, "calibration_positions.csv")
    pd.set_option("display.width", 250)
    if sys.argv[1:] == ["joint"]:
        s = preprocessing(pd.read_csv(target, keep_default_na=False),
                          placements(counts, meta, joint=True))
        s.to_csv(os.path.join(OUT, "calibration_preprocessing.csv"), index=False)
        print(s.to_string(index=False))
        sys.exit()
    if sys.argv[1:] == ["raptor"]:
        d = stage_with_raptor(counts, meta, pd.read_csv(target, keep_default_na=False))
    else:
        d = placements(counts, meta)
    d.round(4).to_csv(target, index=False)
    s = summarise(d)
    s.to_csv(os.path.join(OUT, "calibration_summary.csv"), index=False)
    print(s.to_string(index=False))
