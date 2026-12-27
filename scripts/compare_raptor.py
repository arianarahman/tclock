"""The same comparisons with RAPToR (Bulteau and Francesconi, Nature Methods 2022).

RAPToR stages a bulk sample on a reference time series: it interpolates the
reference with a spline fitted to its principal components and places the
sample at the time whose interpolated profile it correlates best with. That is
the operation tclock performs with a polyline through the timepoint means, so
this script asks whether the two place the same samples in the same way, and
what tclock's inference returns when it is given RAPToR's ages.

For every comparison RAPToR receives the matrix tclock works on and, for each
donor or replicate, the same reference samples: those of every other unit,
with both arms pooled or with the control arm alone. The ages it returns are
paired within unit and passed to tclock's estimate, with the donor or replicate
as the unit, exactly as tclock's own positions are.

With the argument held_out the script instead repeats the test of
held_out_timepoint.py with RAPToR: every control sample of an interior
timepoint is staged on a reference interpolated from the control samples of the
other units at the other timepoints. It writes results/raptor_held_out.csv,
one row per sample, beside the position tclock gave the same sample, which it
reads from results/held_out_timepoint.csv; run held_out_timepoint.py first.

Writes results/raptor_comparison.csv, one row per comparison and reference:
the shift, interval and exact P value from RAPToR's ages, the same from
tclock's positions, the rank correlation between the two sets of positions and
between the paired differences they give. Also writes
results/raptor_positions.csv with every sample. Needs R with RAPToR installed
(see README); TCLOCK_RSCRIPT names the Rscript to use.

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
    return pd.read_csv(os.path.join(d, "ages.csv"), index_col=0)


def held_out():
    """RAPToR on control samples whose own timepoint is left out."""
    from held_out_timepoint import control_series
    ours = pd.read_csv(os.path.join(OUT, "held_out_timepoint.csv"))
    ours = ours.dropna(subset=["position_timepoint_held_out"])
    rows = []
    for name, c in control_series():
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
    d.to_csv(os.path.join(OUT, "raptor_held_out.csv"), index=False)
    for name, g in d.groupby("series", sort=False):
        print(f"{name:<16s} mean absolute error: tclock "
              f"{(g.tclock_position_held_out - g.time).abs().mean():.2f}, RAPToR "
              f"{(g.raptor_age_held_out - g.time).abs().mean():.2f} {g.time_unit.iloc[0]}")
    print(f"\nwrote {os.path.join(OUT, 'raptor_held_out.csv')}")


if __name__ == "__main__":
    if sys.argv[1:] == ["held_out"]:
        held_out()
        sys.exit()
    only = sys.argv[1:] or None
    rows, samples = [], []
    for c in comparisons(only):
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
    suffix = "" if only is None else "_subset"
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"raptor_comparison{suffix}.csv"),
                              index=False)
    pd.concat(samples).to_csv(os.path.join(OUT, f"raptor_positions{suffix}.csv"),
                              index=False)
    print(f"\nwrote {os.path.join(OUT, 'raptor_comparison' + suffix + '.csv')}")
