"""Simulation benchmark: bias, interval coverage and power, over a parameter sweep.

Samples are simulated from the real GSE266618 CD8 trajectory, so the gene-gene
structure and the noise are the study's own rather than invented. A simulated
donor is the real trajectory interpolated to a donor-specific set of times, plus
per-gene noise drawn at the scale of the real residuals around the trajectory. A
perturbation is a shift of the sampling times; an off-path effect is a change in
a direction the trajectory does not travel in.

Each cell of the sweep is repeated N_SIM times. Reported per cell:
    bias       mean estimate minus the true shift
    coverage   fraction of 95% bootstrap intervals containing the true shift
    power      fraction with a sign-flip p value at or below 0.05
Writes results/benchmark.csv.

Author: Ariana Rahman
"""
import gzip
import os

import numpy as np
import pandas as pd

from tclock import make_path, place, estimate

RAW = os.environ.get("TCLOCK_RAW", "/tmp")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "results")
N_SIM = int(os.environ.get("N_SIM", 200))
N_BOOT = int(os.environ.get("N_BOOT", 2000))
N_GENES = 2000
SEED = 20261226

BASE_TIMES = np.array([0.0, 24.0, 72.0, 168.0, 240.0])


def load_reference():
    """The real CD8 control trajectory and its residual noise, per gene."""
    sm = os.path.join(RAW, "rb/GSE266618_series_matrix.txt.gz")
    ex = [l.rstrip("\n").replace('"', "").split("\t")[1:]
          for l in gzip.open(sm, "rt")
          if l.startswith(("!Sample_title", "!Sample_description"))]
    T, Q = (ex[0], ex[1]) if ex[0][0].startswith("CD") else (ex[1], ex[0])
    d = pd.DataFrame([t.split(", ") for t in T],
                     columns=["cell", "t", "g", "donor"], index=Q)
    d["donor"] = d.donor.str[-2:]
    d["hours"] = d.t.str.replace("h", "").astype(float)
    d["g"] = d.g.map({"SafeHarbor": "Ctrl", "RHOG": "RHOG"})
    counts = pd.read_csv(os.path.join(RAW, "rb/GSE266618_counts.csv.gz"), index_col=0)
    meta = d[(d.cell == "CD8") & (d.g == "Ctrl")]
    c = counts[meta.index]
    cpm = c / c.sum() * 1e6
    c = c.loc[(cpm > 1).sum(axis=1) >= 3]
    L = np.log2(c / c.sum() * 1e6 + 1)
    L = L.sub(L.mean(axis=1), axis=0)

    mean_t = np.stack([L[meta.index[meta.hours == t]].mean(axis=1).values
                       for t in BASE_TIMES], axis=1)
    resid = np.concatenate(
        [L[meta.index[meta.hours == t]].values - mean_t[:, [i]]
         for i, t in enumerate(BASE_TIMES)], axis=1)
    noise_sd = resid.std(axis=1)
    keep = np.argsort(mean_t.var(axis=1))[-6000:]      # a working gene universe
    return mean_t[keep], noise_sd[keep]


def interp_profile(mean_t, hours):
    """The trajectory at an arbitrary time, by linear interpolation."""
    return np.stack([np.interp(np.clip(hours, BASE_TIMES[0], BASE_TIMES[-1]),
                               BASE_TIMES, mean_t[i]) for i in range(mean_t.shape[0])],
                    axis=0)


def simulate(mean_t, noise_sd, rng, n_donors, times, shift, noise_scale,
             off_path, shift_sd=5.0, donor_effect=1.0):
    """One simulated experiment. Returns (expression, meta).

    Three sources of variation, because per-gene noise alone makes the problem
    far easier than the real data: each donor has its own expression offset,
    shared across that donor's timepoints; each donor responds to the
    perturbation with its own shift, drawn around the true mean with spread
    ``shift_sd``, which is what makes the paired differences vary; and each
    sample carries independent per-gene noise at the scale of the real
    residuals. ``shift_sd`` is set so the simulated intervals are about as wide
    as the real ones.
    """
    cols, rows = [], []
    X = []
    off_dir = None
    if off_path > 0:
        off_dir = rng.normal(size=mean_t.shape[0])
        off_dir -= off_dir.mean()
        off_dir /= np.linalg.norm(off_dir)
    for donor in range(n_donors):
        d_eff = rng.normal(0, noise_sd * donor_effect)
        d_shift = rng.normal(shift, shift_sd) if shift != 0 else rng.normal(0, shift_sd)
        for t in times:
            for arm, dt in (("Ctrl", 0.0), ("Pert", d_shift)):
                prof = interp_profile(mean_t, t + dt)
                if off_path > 0 and arm == "Pert":
                    span = np.linalg.norm(interp_profile(mean_t, t)
                                          - interp_profile(mean_t, t + max(shift, 12.0)))
                    prof = prof + off_path * span * off_dir
                prof = prof + d_eff + rng.normal(0, noise_sd * noise_scale)
                X.append(prof)
                rows.append(dict(donor=donor, hours=float(t), arm=arm))
                cols.append(f"d{donor}_t{int(t)}_{arm}")
    L = pd.DataFrame(np.stack(X, axis=1), columns=cols)
    meta = pd.DataFrame(rows, index=cols)
    return L, meta


def one_run(L, meta, times):
    pos = {}
    for donor in sorted(meta.donor.unique()):
        keep = meta.index[meta.donor != donor]
        ref = np.stack([L[keep[meta.loc[keep, "hours"] == t]].mean(axis=1).values
                        for t in times], axis=1)
        path = make_path(ref, times, n_grid=401, n_genes=N_GENES)
        cols = list(meta.index[meta.donor == donor])
        p, _ = place(path, L[cols].values)
        pos.update(dict(zip(cols, p)))
    a, b = [], []
    for donor in sorted(meta.donor.unique()):
        for t in times:
            sel = (meta.donor == donor) & (meta.hours == t)
            a.append(pos[meta.index[sel & (meta.arm == "Pert")][0]])
            b.append(pos[meta.index[sel & (meta.arm == "Ctrl")][0]])
    return estimate(np.array(a), np.array(b), n_boot=N_BOOT)


def report(row):
    print(f"shift {row['shift']:+6.1f}  donors {row['n_donors']}  "
          f"times {row['n_times']}  noise x{row['noise_scale']:.1f}  "
          f"off {row['off_path']:.2f}  tau {row['shift_sd']:.1f}  ->  "
          f"est {row['estimated']:+7.2f} (sd {row['sd']:.2f}, "
          f"bias {row['bias']:+.2f}, CI width {row['mean_ci_width']:.1f}), "
          f"coverage {row['coverage_true']:.2f} of the true shift and "
          f"{row['coverage_estimand']:.2f} of its own target, "
          f"power {row['power']:.2f}", flush=True)


def run_cell(args):
    cell, mean_t, noise_sd = args
    times = {3: np.array([0.0, 72.0, 240.0]),
             4: np.array([0.0, 72.0, 168.0, 240.0]),
             5: BASE_TIMES}[cell["n_times"]]
    rng = np.random.default_rng(SEED)
    ests, covered, sig, widths, los, his = [], 0, 0, [], [], []
    for _ in range(N_SIM):
        L, meta = simulate(mean_t, noise_sd, rng, cell["n_donors"], times,
                           cell["shift"], cell["noise_scale"], cell["off_path"],
                           shift_sd=cell["shift_sd"])
        r = one_run(L, meta, times)
        ests.append(r.shift)
        widths.append(r.ci_high - r.ci_low)
        los.append(r.ci_low); his.append(r.ci_high)
        covered += int(r.ci_low <= cell["shift"] <= r.ci_high)
        sig += int(r.p_value <= 0.05)
    ests = np.asarray(ests); widths = np.asarray(widths)
    los = np.asarray(los); his = np.asarray(his)
    target = float(ests.mean())        # what the estimator is actually aiming at
    return dict(**cell, n_pairs=cell["n_donors"] * len(times),
                estimated=round(float(ests.mean()), 2),
                sd=round(float(ests.std()), 2),
                bias=round(float(ests.mean() - cell["shift"]), 2),
                shrinkage=(round(float(ests.mean() / cell["shift"]), 3)
                           if cell["shift"] != 0 else None),
                mean_ci_width=round(float(widths.mean()), 2),
                coverage_true=round(covered / N_SIM, 3),
                coverage_estimand=round(float(np.mean((los <= target) & (target <= his))), 3),
                power=round(sig / N_SIM, 3), n_sim=N_SIM)


def sweep():
    mean_t, noise_sd = load_reference()
    rows = []
    base = dict(n_donors=3, n_times=5, shift=-12.0, noise_scale=1.0,
                off_path=0.0, shift_sd=5.0)
    cells = []
    for s in (0.0, -3.0, -6.0, -12.0, -24.0, -48.0):
        cells.append({**base, "shift": s})
    for n in (2, 3, 4, 6):
        cells.append({**base, "n_donors": n})
    for k in (3, 4, 5):
        cells.append({**base, "n_times": k})
    for z in (0.5, 1.0, 2.0, 4.0):
        cells.append({**base, "noise_scale": z})
    for o in (0.0, 0.25, 0.5, 1.0):
        cells.append({**base, "off_path": o})
    for ss in (0.0, 2.5, 5.0, 10.0):
        cells.append({**base, "shift_sd": ss})
    seen, todo = set(), []
    for cell in cells:
        key = tuple(sorted(cell.items()))
        if key in seen:
            continue
        seen.add(key)
        todo.append((cell, mean_t, noise_sd))

    n_proc = min(int(os.environ.get("N_PROC", 4)), len(todo))
    if n_proc > 1:
        from multiprocessing import Pool
        with Pool(n_proc) as pool:
            for row in pool.imap(run_cell, todo):
                rows.append(row)
                report(row)
    else:
        for job in todo:
            row = run_cell(job)
            rows.append(row)
            report(row)

    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "benchmark.csv"), index=False)
    print(f"\nwrote {os.path.join(OUT, 'benchmark.csv')}")


if __name__ == "__main__":
    sweep()
