"""Linear mixed models beside the interval on donor means.

A mixed model with a random effect for the donor is the usual analysis of
repeated measures, so this script asks how it behaves on the simulated
experiments of coverage_sweep.py. The experiments are regenerated from the same
seed, so they are the same experiments, and the interval on donor means is
computed again as a check. The positions of every sample are handed to
mixed_models.R, which fits two models with lme4:

    intercept   a random intercept for the donor, the default specification,
                in which the perturbation has the same effect in every donor;
    slope       a random intercept and a random effect of the perturbation,
                which lets the effect differ between donors.

For each spread of the donors' own shifts, with three and with six donors, and
with a true mean shift of twelve hours and of none, the table gives how often
the nominal 95% interval of each model contains the estimator's expected value,
its mean width, how often the test rejects at 0.05, and how often the fit of
the second model was singular, that is, put the variance of the donors'
effects at zero.

Needs R with lme4, lmerTest and pbkrtest; TCLOCK_RSCRIPT names the Rscript to
use. Cells run in parallel when N_PROC is set. Writes results/mixed_models.csv.

Author: Ariana Rahman
"""
import os
import subprocess
import tempfile

import numpy as np
import pandas as pd

from tclock import estimate
import simulate as B
import recovery as R
from coverage_sweep import SPREADS, DONORS, SHIFTS, intraclass

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = B.OUT
N_SIM = int(os.environ.get("N_SIM_SWEEP", 400))
RSCRIPT = os.environ.get("TCLOCK_RSCRIPT", "Rscript")
MODELS = {"intercept": "random_intercept", "slope": "random_slope",
          "slope_kr": "random_slope_kenward_roger"}


def run_cell(args):
    n_donors, spread, shift, mean_t, noise_sd = args
    rng = np.random.default_rng(B.SEED)
    times = B.BASE_TIMES
    long, pairs, donors, iccs = [], [], [], []
    for i in range(N_SIM):
        L, meta = B.simulate(mean_t, noise_sd, rng, n_donors, times, shift,
                             donor_spread=spread)
        w, _ = R.placements(L, meta, times)
        w = w[w.hours > 0]
        pairs.append(estimate(w.Pert.values, w.Ctrl.values))
        donors.append(estimate(w.Pert.values, w.Ctrl.values,
                               cluster=w.donor.values))
        iccs.append(intraclass(w))
        m = w.melt(id_vars=["donor", "hours"], value_vars=["Ctrl", "Pert"],
                   var_name="arm", value_name="position")
        long.append(m.assign(experiment=i))
    target = float(np.mean([r.shift for r in pairs]))

    with tempfile.TemporaryDirectory() as tmp:
        src, dst = os.path.join(tmp, "positions.csv"), os.path.join(tmp, "fits.csv")
        pd.concat(long).to_csv(src, index=False)
        subprocess.run([RSCRIPT, os.path.join(HERE, "mixed_models.R"), src, dst],
                       check=True)
        fits = pd.read_csv(dst)

    row = dict(n_donors=n_donors, pairs_per_donor=len(times) - 1,
               donor_spread_h=spread, true_shift=shift, target=round(target, 2),
               intraclass_correlation=round(float(np.mean(iccs)), 3),
               coverage_donor_means=round(float(np.mean(
                   [r.ci_low <= target <= r.ci_high for r in donors])), 3),
               width_donor_means=round(float(np.mean(
                   [r.ci_high - r.ci_low for r in donors])), 2),
               excludes_zero_donor_means=round(float(np.mean(
                   [r.ci_low > 0 or r.ci_high < 0 for r in donors])), 3))
    for key, name in MODELS.items():
        lo, hi, p = fits[f"{key}_low"], fits[f"{key}_high"], fits[f"{key}_p"]
        row[f"coverage_{name}"] = round(float(((lo <= target) & (target <= hi)).mean()), 3)
        row[f"width_{name}"] = round(float((hi - lo).mean()), 2)
        row[f"rejects_{name}"] = round(float((p <= 0.05).mean()), 3)
    row["mean_df_random_slope"] = round(float(fits["slope_df"].mean()), 1)
    row["singular_random_slope"] = round(float(fits["slope_singular"].mean()), 3)
    row["largest_gap_from_mean_difference"] = float(np.max(np.abs(
        fits["intercept_estimate"].values - np.array([r.shift for r in pairs]))))
    row["n_sim"] = N_SIM
    print(row, flush=True)
    return row


if __name__ == "__main__":
    mean_t, noise_sd = B.load_reference()
    todo = [(n, s, shift, mean_t, noise_sd)
            for shift in SHIFTS for n in DONORS for s in SPREADS]
    n_proc = min(int(os.environ.get("N_PROC", 1)), len(todo))
    if n_proc > 1:
        from multiprocessing import Pool
        with Pool(n_proc) as pool:
            rows = pool.map(run_cell, todo, chunksize=1)
    else:
        rows = [run_cell(t) for t in todo]
    out = pd.DataFrame(rows).sort_values(["true_shift", "n_donors",
                                          "donor_spread_h"])
    out.to_csv(os.path.join(OUT, "mixed_models.csv"), index=False)
    print(f"wrote {os.path.join(OUT, 'mixed_models.csv')}")
