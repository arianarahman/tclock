"""The same comparisons with RAPToR (Bulteau and Francesconi, Nature Methods 2022).

RAPToR stages a bulk sample on a reference time series: it interpolates the
reference with a spline fitted to its principal components and places the
sample at the time whose interpolated profile it correlates best with. tclock
places a sample on a polyline through the timepoint means. This script asks
whether the two place the same samples in the same way, and what tclock's
inference returns when it is given RAPToR's ages.

RAPToR is run on the input its documentation asks for: counts per million of
the genes tclock keeps, quantile-normalised and log-transformed, with no gene
centred. For each donor or replicate it receives the same reference samples as
tclock, those of every other unit, with both arms pooled or with the control
arm alone. The ages it returns are paired within unit and passed to tclock's
estimate, with the donor or replicate as the unit, exactly as tclock's own
positions are.

Writes results/raptor_comparison.csv, one row per comparison and reference:
the shift, interval and exact P value from RAPToR's ages, the same from
tclock's positions, the rank correlation between the two sets of positions and
between the paired differences they give. Also writes
results/raptor_positions.csv with every sample.

With the argument held_out the script instead repeats the test of
held_out_timepoint.py with RAPToR: every control sample of an interior
timepoint is staged on a reference interpolated from the control samples of the
other units at the other timepoints. It writes results/raptor_held_out.csv,
one row per sample, beside the position tclock gave the same sample, which it
reads from results/held_out_timepoint.csv; run held_out_timepoint.py first.

With the argument grid it asks which of the differences between the two
procedures moves an estimate. They differ in the input (RAPToR's, or tclock's
matrix centred per gene and within donor), the interpolation (a spline or a
polyline), the correlation (Spearman or Pearson) and the genes (all, or the
2000 that vary most over the reference). Every sample is staged under each of
the sixteen combinations on the pooled reference, and
results/raptor_components.csv gives the shift under each; the combination of
tclock's four choices is tclock's own procedure, and the table records how
closely it reproduces tclock's positions.

Needs R with RAPToR and limma installed (see README); TCLOCK_RSCRIPT names the
Rscript to use.

Author: Ariana Rahman
"""
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from tclock import estimate
from datasets import comparisons
from run_estimates import OUT, place_all, pair_up

HERE = os.path.dirname(os.path.abspath(__file__))
RSCRIPT = os.environ.get("TCLOCK_RSCRIPT", "Rscript")
WORK = os.environ.get("TCLOCK_RAPTOR_WORK", os.path.join(
    os.path.dirname(HERE), "work", "raptor"))


def stage(c, reference, mode=None):
    """RAPToR's age for every sample, on a reference built without its unit."""
    d = os.path.join(WORK, c.label.replace(" ", "_").replace("/", "-")
                     .replace(",", ""), mode or reference)
    os.makedirs(d, exist_ok=True)
    m = c.meta
    c.cpm.to_csv(os.path.join(d, "cpm.csv"))
    if mode == "grid":
        c.L.to_csv(os.path.join(d, "expr.csv"))
    pd.DataFrame(dict(sample=m.index, unit=m.unit.values, time=m.time.values,
                      role=np.where(m.arm == c.control, "control", "perturbed"))
                 ).to_csv(os.path.join(d, "meta.csv"), index=False)
    r = subprocess.run([RSCRIPT, os.path.join(HERE, "raptor.R"), d, reference]
                       + ([mode] if mode else []),
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2000:]); print(r.stderr[-2000:])
        raise RuntimeError(f"RAPToR failed on {c.label}")
    return pd.read_csv(os.path.join(
        d, "ages_grid.csv" if mode == "grid" else "ages.csv"), index_col=0)


def held_out(source=comparisons, prefix=""):
    """RAPToR on control samples whose own timepoint is left out."""
    from held_out_timepoint import control_series
    ours = pd.read_csv(os.path.join(OUT, f"{prefix}held_out_timepoint.csv"))
    ours = ours.dropna(subset=["position_timepoint_held_out"])
    rows = []
    for name, c in control_series(source):
        print(f"\n=== {name}", flush=True)
        ages = stage(c, "control", "held_out")
        m = c.meta.loc[ages.index]
        rows.append(pd.DataFrame(dict(
            series=name, unit=m.unit.values, time=m.time.values,
            raptor_age_held_out=ages.age.round(4).values,
            components=ages.components.values, knots=ages.knots.values)))
    d = pd.concat(rows)
    ours["unit"] = ours.unit.astype(str)
    d["unit"] = d.unit.astype(str)
    d = ours[["series", "unit", "time", "time_unit", "previous", "following",
              "gap", "position_timepoint_held_out"]].merge(
        d, on=["series", "unit", "time"], how="left", validate="one_to_one")
    d = d.rename(columns={"position_timepoint_held_out": "tclock_position_held_out"})
    d.to_csv(os.path.join(OUT, f"{prefix}raptor_held_out.csv"), index=False)
    for name, g in d.groupby("series", sort=False):
        print(f"{name:<16s} mean absolute error: tclock "
              f"{(g.tclock_position_held_out - g.time).abs().mean():.2f}, RAPToR "
              f"{(g.raptor_age_held_out - g.time).abs().mean():.2f} {g.time_unit.iloc[0]}")
    print(f"\nwrote {os.path.join(OUT, prefix + 'raptor_held_out.csv')}")


def compare(source):
    """Both methods on every comparison of `source`: summary and samples."""
    rows, samples = [], []
    for c in source:
        print(f"\n=== {c.label}", flush=True)
        for reference in ("pooled", "control"):
            ours = place_all(c, reference)
            ages = stage(c, reference)
            theirs = ours.assign(position=ages.age.reindex(ours.index).values)
            a, b = pair_up(c, ours), pair_up(c, theirs)
            ra = estimate(a.treated.values, a.control.values, cluster=a.unit.values)
            rb = estimate(b.treated.values, b.control.values, cluster=b.unit.values)
            da, db = a.treated - a.control, b.treated - b.control
            rows.append(dict(
                dataset=c.label, reference=reference, time_unit=c.time_unit,
                span=c.span, n_units=rb.n_units, n_pairs=rb.n_pairs,
                raptor_shift=round(rb.shift, 4), raptor_ci_low=round(rb.ci_low, 4),
                raptor_ci_high=round(rb.ci_high, 4),
                raptor_p_value=round(rb.p_value, 6),
                tclock_shift=round(ra.shift, 4), tclock_ci_low=round(ra.ci_low, 4),
                tclock_ci_high=round(ra.ci_high, 4),
                tclock_p_value=round(ra.p_value, 6), p_floor=round(rb.p_floor, 6),
                position_rank_correlation=round(float(spearmanr(
                    ours.position, theirs.position)[0]), 4),
                mean_abs_position_gap=round(float(np.mean(np.abs(
                    ours.position - theirs.position))), 4),
                difference_rank_correlation=round(float(spearmanr(da, db)[0]), 4),
                components=int(ages.components.median()),
                knots=int(ages.knots.iloc[0])))
            print(f"  {reference:<8s} RAPToR {rb}", flush=True)
            print(f"  {reference:<8s} tclock {ra}", flush=True)
            samples.append(pd.DataFrame(dict(
                dataset=c.label, reference=reference, sample=ours.index,
                unit=ours.unit.values, time=ours.time.values,
                arm=np.where(ours.arm == c.control, "control", "perturbed"),
                tclock_position=ours.position.round(4).values,
                raptor_age=theirs.position.round(4).values)))
    return pd.DataFrame(rows), pd.concat(samples)


FACTORS = ["input", "interpolation", "correlation", "genes"]


def components(source):
    """The shift under every combination of the two procedures' choices."""
    rows = []
    for c in source:
        print(f"\n=== {c.label}", flush=True)
        ours = place_all(c, "pooled")
        ages = stage(c, "pooled", "grid")
        for key, g in ages.groupby(FACTORS, sort=False):
            theirs = ours.assign(position=g.age.reindex(ours.index).values)
            b = pair_up(c, theirs)
            r = estimate(b.treated.values, b.control.values, cluster=b.unit.values)
            rows.append(dict(
                dataset=c.label, time_unit=c.time_unit, **dict(zip(FACTORS, key)),
                shift=round(r.shift, 4), ci_low=round(r.ci_low, 4),
                ci_high=round(r.ci_high, 4), p_value=round(r.p_value, 6),
                p_floor=round(r.p_floor, 6), n_units=r.n_units,
                position_rank_correlation_with_tclock=round(float(spearmanr(
                    ours.position, theirs.position)[0]), 4),
                mean_abs_position_gap_from_tclock=round(float(np.mean(np.abs(
                    ours.position - theirs.position))), 4)))
        a = pair_up(c, ours)
        r = estimate(a.treated.values, a.control.values, cluster=a.unit.values)
        rows.append(dict(dataset=c.label, time_unit=c.time_unit, input="tclock",
                         interpolation="tclock", correlation="tclock",
                         genes="tclock", shift=round(r.shift, 4),
                         ci_low=round(r.ci_low, 4), ci_high=round(r.ci_high, 4),
                         p_value=round(r.p_value, 6), p_floor=round(r.p_floor, 6),
                         n_units=r.n_units,
                         position_rank_correlation_with_tclock=1.0,
                         mean_abs_position_gap_from_tclock=0.0))
        print(pd.DataFrame(rows[-17:])[FACTORS + ["shift"]].to_string(index=False),
              flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    if sys.argv[1:] == ["held_out"]:
        held_out()
        sys.exit()
    if sys.argv[1:2] == ["grid"]:
        components(comparisons(sys.argv[2:] or None)).to_csv(
            os.path.join(OUT, "raptor_components.csv"), index=False)
        sys.exit()
    only = sys.argv[1:] or None
    summary, positions = compare(comparisons(only))
    suffix = "" if only is None else "_subset"
    summary.to_csv(os.path.join(OUT, f"raptor_comparison{suffix}.csv"),
                   index=False)
    positions.to_csv(os.path.join(OUT, f"raptor_positions{suffix}.csv"),
                     index=False)
    print(f"\nwrote {os.path.join(OUT, 'raptor_comparison' + suffix + '.csv')}")
