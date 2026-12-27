"""How much of a known shift the estimator returns, and where the rest goes.

Two tables from the simulation in simulate.py, in which every perturbed sample
is the control trajectory read off a number of hours early.

results/recovery.csv        one row per reference, true shift and set of
                            timepoints: the mean paired difference there, the
                            share of the truth it is, where the two arms were
                            placed on average, and the share of samples placed
                            exactly on a reference timepoint. The same
                            simulated experiments are placed on a path built
                            from both arms pooled and on one built from the
                            control arm alone.
results/timepoint_spacing.csv   one row per reference design and number of
                            donors, with a 12 hour shift and the pooled
                            reference: recovery, and how often the interval
                            on donor means excludes zero.

A delay cannot precede the stimulus, so the simulated arms do not differ at
0 h. Pairs at 0 h are therefore left out of the spacing table, and the recovery
table gives every timepoint on its own row.

Two things move an estimate away from the simulated shift. A pooled reference
is built from both arms, so its timepoints sit between the states of the two
arms and its clock is not the control arm's clock. And a path is a polyline, so
the best-matching point of a sample lying off it is often a vertex, and a
sample beyond the last timepoint can only be placed at the end. Both tables
report how often a sample is placed exactly on a timepoint.

Author: Ariana Rahman
"""
import os

import numpy as np
import pandas as pd

from tclock import make_path, place, estimate
import simulate as B

OUT = B.OUT
N_SIM = int(os.environ.get("N_SIM_RECOVERY", 300))
SHIFTS = [-3.0, -6.0, -12.0, -24.0, -48.0]
DESIGNS = {
    "0, 72, 240": [0.0, 72.0, 240.0],
    "0, 72, 168": [0.0, 72.0, 168.0],
    "24, 72, 168": [24.0, 72.0, 168.0],
    "0, 24, 72": [0.0, 24.0, 72.0],
    "0, 24, 72, 168": [0.0, 24.0, 72.0, 168.0],
    "0, 24, 72, 168, 240": [0.0, 24.0, 72.0, 168.0, 240.0],
}


def placements(L, meta, times, reference_arms="pooled"):
    """Place every sample on the path built from the other donors."""
    arms = ["Pert", "Ctrl"] if reference_arms == "pooled" else ["Ctrl"]
    pos = {}
    for donor in sorted(meta.donor.unique()):
        keep = meta.index[(meta.donor != donor) & meta.arm.isin(arms)]
        ref = np.stack([L[keep[meta.loc[keep, "hours"] == t]].mean(axis=1).values
                        for t in times], axis=1)
        path = make_path(ref, times, n_grid=B.N_GRID, n_genes=B.N_GENES)
        cols = list(meta.index[meta.donor == donor])
        p, _ = place(path, L[cols].values)
        pos.update(dict(zip(cols, p)))
    m = meta.assign(position=pd.Series(pos))
    w = m.pivot_table(index=["donor", "hours"], columns="arm", values="position")
    w["diff"] = w.Pert - w.Ctrl
    on_node = float(np.isin(m.position.values, np.asarray(times)).mean())
    return w.reset_index(), on_node


def run_shift(args):
    reference, shift, mean_t, noise_sd = args
    times = B.BASE_TIMES
    rng = np.random.default_rng(B.SEED)
    per_time = {t: [] for t in times}
    placed = {t: [] for t in times}
    interior, after, everything, nodes = [], [], [], []
    for _ in range(N_SIM):
        L, meta = B.simulate(mean_t, noise_sd, rng, 3, times, shift)
        w, on_node = placements(L, meta, times, reference)
        nodes.append(on_node)
        for t in times:
            at = w[w.hours == t]
            per_time[t].append(at["diff"].mean())
            placed[t].append((at.Ctrl.mean(), at.Pert.mean()))
        interior.append(w.loc[w.hours.isin([72.0, 168.0]), "diff"].mean())
        after.append(w.loc[w.hours > 0, "diff"].mean())
        everything.append(w["diff"].mean())
    rows = []
    for label, v, where in ([(f"{int(t)} h", per_time[t], placed[t])
                             for t in times]
                            + [("72 and 168 h", interior, None),
                               ("after 0 h", after, None),
                               ("all five", everything, None)]):
        v = np.asarray(v)
        ctrl, pert = (np.mean(where, axis=0) if where else (np.nan, np.nan))
        rows.append(dict(reference=reference, true_shift=shift, pairs_at=label,
                         estimated=round(float(v.mean()), 2),
                         sd=round(float(v.std()), 2),
                         recovered=round(float(v.mean() / shift), 3),
                         control_position=round(float(ctrl), 2),
                         perturbed_position=round(float(pert), 2),
                         on_a_timepoint=round(float(np.mean(nodes)), 3),
                         n_sim=N_SIM))
    r = {x["pairs_at"]: x for x in rows}
    print(f"{reference:<8s} true {shift:+5.0f} h: after 0 h "
          f"{r['after 0 h']['estimated']:+6.2f} "
          f"({100 * r['after 0 h']['recovered']:.0f}%), at 72 and 168 h "
          f"{r['72 and 168 h']['estimated']:+6.2f} "
          f"({100 * r['72 and 168 h']['recovered']:.0f}%), "
          f"{100 * rows[0]['on_a_timepoint']:.0f}% of samples on a timepoint",
          flush=True)
    return rows


def run_parallel(function, todo):
    n_proc = min(int(os.environ.get("N_PROC", 1)), len(todo))
    if n_proc > 1:
        from multiprocessing import Pool
        with Pool(n_proc) as pool:
            return pool.map(function, todo, chunksize=1)
    return [function(t) for t in todo]


def recovery(mean_t, noise_sd):
    todo = [(reference, shift, mean_t, noise_sd)
            for reference in ("pooled", "control") for shift in SHIFTS]
    return pd.DataFrame([r for rows in run_parallel(run_shift, todo)
                         for r in rows])


def run_design(args):
    name, times, n_donors, mean_t, noise_sd = args
    times = np.asarray(times)
    rng = np.random.default_rng(B.SEED)
    est, excl, nodes = [], 0, []
    for _ in range(N_SIM):
        L, meta = B.simulate(mean_t, noise_sd, rng, n_donors, times, -12.0)
        w, on_node = placements(L, meta, times)
        w = w[w.hours > 0]
        r = estimate(w.Pert.values, w.Ctrl.values, cluster=w.donor.values)
        est.append(r.shift)
        nodes.append(on_node)
        excl += int(r.ci_high < 0 or r.ci_low > 0)
    est = np.asarray(est)
    row = dict(reference_times=name, n_timepoints=len(times),
               n_donors=n_donors, true_shift=-12.0,
               pairs_at=", ".join(str(int(t)) for t in times if t > 0),
               estimated=round(float(est.mean()), 2),
               sd=round(float(est.std()), 2),
               recovered=round(float(est.mean() / -12.0), 3),
               on_a_timepoint=round(float(np.mean(nodes)), 3),
               interval_excludes_zero=round(excl / N_SIM, 3), n_sim=N_SIM)
    print(f"{name:<22s} {n_donors} donors: {row['estimated']:+6.2f} "
          f"({100 * row['recovered']:.0f}%), interval excludes zero in "
          f"{100 * row['interval_excludes_zero']:.0f}% of runs, "
          f"{100 * row['on_a_timepoint']:.0f}% of samples on a timepoint",
          flush=True)
    return row


def spacing(mean_t, noise_sd):
    todo = [(name, times, n, mean_t, noise_sd)
            for name, times in DESIGNS.items() for n in (3, 6)]
    return pd.DataFrame(run_parallel(run_design, todo))


if __name__ == "__main__":
    mean_t, noise_sd = B.load_reference()
    os.makedirs(OUT, exist_ok=True)
    recovery(mean_t, noise_sd).to_csv(os.path.join(OUT, "recovery.csv"),
                                      index=False)
    spacing(mean_t, noise_sd).to_csv(os.path.join(OUT, "timepoint_spacing.csv"),
                                     index=False)
