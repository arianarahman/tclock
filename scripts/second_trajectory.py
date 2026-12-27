"""The unit-of-replication simulation repeated from a second real trajectory.

Every simulated experiment elsewhere in this repository is built from the
control CD8 T cells of GSE266618, three donors over ten days. This script
builds the same kind of experiment from a different cell type, time scale and
laboratory: the untreated monocytes of GSE165998, seven donors at 0, 2, 10 and
24 hours. The trajectory, the per-gene noise and the simulated experiment are
made exactly as simulate.py makes them; only the source samples, the
timepoints and the sizes of the shifts differ. The mean shift is two hours,
close to the one measured for DMOG in these cells, or none, and the donors'
own shifts are spread around it by 0 to 2 hours.

For three and six donors and each spread it measures what coverage_sweep.py
measures: the intraclass correlation of the paired differences, how often a
nominal 95% t interval covers the estimator's expected value and how often it
excludes zero, with the pair and with the donor as the unit, and how often the
exact sign-flip test returns p <= 0.05. Pairs at 0 h are left out. It then
measures, as recovery.py does, how much of a shift of one, two and four hours
is returned against a path built from both arms and against one built from the
control arm alone, with seven donors as in the real series. Cells run in
parallel when N_PROC is set. Writes results/second_trajectory.csv and
results/second_trajectory_recovery.csv; the argument sweep or recovery runs
one of the two parts.

Author: Ariana Rahman
"""
import os

import numpy as np
import pandas as pd

from tclock import estimate
import simulate as B
import recovery as R
from coverage_sweep import intraclass

OUT = B.OUT
N_SIM = int(os.environ.get("N_SIM_SWEEP", 400))
TIMES = np.array([0.0, 2.0, 10.0, 24.0])
SPREADS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
DONORS = [3, 6]
SHIFTS = [-2.0, 0.0]
N_SIM_RECOVERY = int(os.environ.get("N_SIM_RECOVERY", 300))
RECOVERY_SHIFTS = [-1.0, -2.0, -4.0]
RECOVERY_DONORS = 7
RECOVERY_SPREAD = 0.5       # hours; gives about the correlation of the real series


def load_monocytes():
    """The untreated monocyte trajectory and the per-gene scale of its noise."""
    raw = pd.read_csv(os.path.join(B.DATA, "GSE165998_Raw_counts_matrix.txt.gz"),
                      sep="\t", index_col="Sample.name")
    raw = raw[raw.Treatment == "U"]
    hours = raw.Time.astype(float)
    c = raw.drop(columns=["Index", "Total.Read.Pairs", "Treatment", "Donor",
                          "Time"]).T
    cpm = c / c.sum() * 1e6
    c = c.loc[(cpm > 1).sum(axis=1) >= raw.Donor.nunique()]
    L = np.log2(c / c.sum() * 1e6 + 1)
    L = L.sub(L.mean(axis=1), axis=0)
    mean_t = np.stack([L[hours.index[hours == t]].mean(axis=1).values
                       for t in TIMES], axis=1)
    resid = np.concatenate(
        [L[hours.index[hours == t]].values - mean_t[:, [i]]
         for i, t in enumerate(TIMES)], axis=1)
    noise_sd = resid.std(axis=1)
    keep = np.argsort(mean_t.var(axis=1))[-6000:]
    return mean_t[keep], noise_sd[keep]


def run_cell(args):
    n_donors, spread, shift, mean_t, noise_sd = args
    B.BASE_TIMES = TIMES            # simulate.py interpolates between these
    rng = np.random.default_rng(B.SEED)
    pairs, donors, iccs = [], [], []
    for _ in range(N_SIM):
        L, meta = B.simulate(mean_t, noise_sd, rng, n_donors, TIMES, shift,
                             donor_spread=spread)
        w, _ = R.placements(L, meta, TIMES)
        w = w[w.hours > 0]
        pairs.append(estimate(w.Pert.values, w.Ctrl.values))
        donors.append(estimate(w.Pert.values, w.Ctrl.values,
                               cluster=w.donor.values))
        iccs.append(intraclass(w))
    target = float(np.mean([r.shift for r in pairs]))

    def cover(rs):
        return float(np.mean([r.ci_low <= target <= r.ci_high for r in rs]))

    def width(rs):
        return float(np.mean([r.ci_high - r.ci_low for r in rs]))

    def excludes_zero(rs):
        return float(np.mean([r.ci_low > 0 or r.ci_high < 0 for r in rs]))

    def rejects(rs):
        return float(np.mean([r.p_value <= 0.05 for r in rs]))

    row = dict(source="GSE165998 monocytes", n_donors=n_donors,
               pairs_per_donor=len(TIMES) - 1, donor_spread_h=spread,
               true_shift=shift, target=round(target, 3),
               intraclass_correlation=round(float(np.mean(iccs)), 3),
               coverage_donor_as_unit=round(cover(donors), 3),
               coverage_pairs_as_units=round(cover(pairs), 3),
               width_donor_as_unit=round(width(donors), 2),
               width_pairs_as_units=round(width(pairs), 2),
               excludes_zero_donor_as_unit=round(excludes_zero(donors), 3),
               excludes_zero_pairs_as_units=round(excludes_zero(pairs), 3),
               signflip_rejects_donor_as_unit=round(rejects(donors), 3),
               signflip_rejects_pairs_as_units=round(rejects(pairs), 3),
               n_sim=N_SIM)
    print(row, flush=True)
    return row


def run_recovery(args):
    reference, shift, mean_t, noise_sd = args
    B.BASE_TIMES = TIMES
    rng = np.random.default_rng(B.SEED)
    per_time = {t: [] for t in TIMES[1:]}
    after, nodes = [], []
    for _ in range(N_SIM_RECOVERY):
        L, meta = B.simulate(mean_t, noise_sd, rng, RECOVERY_DONORS, TIMES,
                             shift, donor_spread=RECOVERY_SPREAD)
        w, on_node = R.placements(L, meta, TIMES, reference)
        nodes.append(on_node)
        for t in TIMES[1:]:
            per_time[t].append(w.loc[w.hours == t, "diff"].mean())
        after.append(w.loc[w.hours > 0, "diff"].mean())
    row = dict(source="GSE165998 monocytes", reference=reference,
               true_shift=shift, n_donors=RECOVERY_DONORS,
               donor_spread_h=RECOVERY_SPREAD,
               estimated=round(float(np.mean(after)), 3),
               recovered=round(float(np.mean(after) / shift), 3))
    for t in TIMES[1:]:
        row[f"estimated_at_{t:g}h"] = round(float(np.mean(per_time[t])), 3)
    row.update(on_a_timepoint=round(float(np.mean(nodes)), 3),
               n_sim=N_SIM_RECOVERY)
    print(row, flush=True)
    return row


if __name__ == "__main__":
    import sys
    parts = sys.argv[1:] or ["recovery", "sweep"]
    mean_t, noise_sd = load_monocytes()
    if "recovery" in parts:
        todo = [(reference, shift, mean_t, noise_sd)
                for reference in ("pooled", "control")
                for shift in RECOVERY_SHIFTS]
        pd.DataFrame(R.run_parallel(run_recovery, todo)).to_csv(
            os.path.join(OUT, "second_trajectory_recovery.csv"), index=False)
        print(f"wrote {os.path.join(OUT, 'second_trajectory_recovery.csv')}")
    if "sweep" in parts:
        todo = [(n, s, shift, mean_t, noise_sd)
                for shift in SHIFTS for n in DONORS for s in SPREADS]
        out = pd.DataFrame(R.run_parallel(run_cell, todo)).sort_values(
            ["true_shift", "n_donors", "donor_spread_h"])
        out.to_csv(os.path.join(OUT, "second_trajectory.csv"), index=False)
        print(f"wrote {os.path.join(OUT, 'second_trajectory.csv')}")
