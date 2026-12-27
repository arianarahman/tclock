"""A shift that is known by design, read back by the estimator.

No public experiment states by how many hours a perturbation delays cells, so
the size of an estimated shift cannot be checked against a perturbation. It
can be checked against time itself. In the series of synovial fibroblasts
(GSE129486) seven donors were given TNF and sampled at 2, 4, 6, 8, 10, 12, 18
and 24 h. The sample a donor gave two hours earlier is, by construction, two
hours behind, and it is a separate library, so its noise is its own.

Each construction below makes a two-arm experiment out of that one arm. The
control arm is the donor's sample at each nominal timepoint. The shifted arm
is the same donor's sample taken a fixed number of hours earlier (behind) or
later (ahead), entered under the nominal timepoint, as a perturbed sample
would be. The 0 h sample is the shared baseline. Timepoints are chosen so that
no library serves in both arms. The five constructions were fixed before any
was run, and all five are reported.

Everything else is the analysis of a real comparison: the reference path from
the other six donors with the arms pooled or from their control arm alone, the
donor as the unit, the exact test, and the direction test, which here meets a
shift in timing and nothing else.

Writes results/known_shift.csv. With the argument raptor (needs R with
RAPToR, see README) the same samples are staged with RAPToR as well.

Author: Ariana Rahman
"""
import os
import sys

import pandas as pd

from tclock import estimate
from datasets import gse129486_counts, build
from run_estimates import OUT, place_all, pair_up
import run_departure

# name, nominal timepoints after the baseline, hours by which the shifted arm
# is behind (negative: ahead)
CONSTRUCTIONS = (
    ("2 h behind, at 4, 8 and 12 h", (4.0, 8.0, 12.0), 2.0),
    ("2 h ahead, at 2, 6 and 10 h", (2.0, 6.0, 10.0), -2.0),
    ("4 h behind, at 6 and 12 h", (6.0, 12.0), 4.0),
    ("6 h behind, at 12 and 24 h", (12.0, 24.0), 6.0),
    ("6 h ahead, at 6 and 18 h", (6.0, 18.0), -6.0),
)
MIN_SAMPLES = 7                     # as in the analysis of the series


def constructions():
    """Each construction as a comparison, with the shift it holds."""
    counts, every = gse129486_counts()
    tnf = every[every.arm == "TNF"]
    baseline = tnf[tnf.time == 0.0]
    for name, nominal, behind in CONSTRUCTIONS:
        rows = []
        for u in sorted(tnf.unit.unique()):
            rows.append((baseline.index[baseline.unit == u][0], u, 0.0, "Control"))
            for t in nominal:
                control = tnf.index[(tnf.unit == u) & (tnf.time == t)]
                shifted = tnf.index[(tnf.unit == u) & (tnf.time == t - behind)]
                if len(control) and len(shifted):
                    rows.append((control[0], u, t, "Control"))
                    rows.append((shifted[0], u, t, "Shifted"))
        meta = pd.DataFrame(rows, columns=["sample", "unit", "time", "arm"]
                            ).set_index("sample")
        if not meta.index.is_unique:
            raise ValueError(f"a library serves in both arms of {name}")
        yield build(f"GSE129486 fibroblasts, TNF arm, {name}", "GSE129486",
                    counts[meta.index], meta, MIN_SAMPLES,
                    [0.0] + list(nominal), "Shifted", "Control", "hours",
                    baseline=0.0), -behind


def run(with_raptor=False):
    rows = []
    for (c, true), (name, _, _) in zip(constructions(), CONSTRUCTIONS):
        print(f"\n=== {name}: true shift {true:+g} h", flush=True)
        for reference in ("pooled", "control"):
            a = pair_up(c, place_all(c, reference))
            r = estimate(a.treated.values, a.control.values, cluster=a.unit.values)
            d = run_departure.run(c, reference)
            rows.append(dict(
                construction=name, true_shift=true, reference=reference,
                reference_timepoints=", ".join(f"{t:g}" for t in c.times),
                n_units=r.n_units, n_pairs=r.n_pairs,
                shift=round(r.shift, 4), ci_low=round(r.ci_low, 4),
                ci_high=round(r.ci_high, 4), p_value=round(r.p_value, 6),
                p_floor=round(r.p_floor, 6),
                recovered=round(r.shift / true, 3),
                alignment=d["alignment"], alignment_p=d["alignment_p"],
                residual_difference=d["residual_difference"],
                residual_p=d["residual_p"]))
            print(f"  {reference:<8s} {r}", flush=True)
    d = pd.DataFrame(rows)
    if with_raptor:
        from compare_raptor import compare
        theirs, _ = compare(c for c, _ in constructions())
        d["raptor_shift"] = theirs.raptor_shift.values
        d["raptor_ci_low"] = theirs.raptor_ci_low.values
        d["raptor_ci_high"] = theirs.raptor_ci_high.values
        d["raptor_p_value"] = theirs.raptor_p_value.values
        d["raptor_recovered"] = (d.raptor_shift / d.true_shift).round(3)
        if not (theirs.reference.values == d.reference.values).all():
            raise RuntimeError("the two tables are not in the same order")
    return d


if __name__ == "__main__":
    d = run(with_raptor=sys.argv[1:] == ["raptor"])
    target = os.path.join(OUT, "known_shift.csv")
    d.to_csv(target, index=False)
    pd.set_option("display.width", 250)
    print(d.to_string(index=False))
    print(f"\nwrote {target}")
