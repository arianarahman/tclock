"""Simulated paired time courses built from a real one.

The trajectory is that of the control CD8 T cells of GSE266618: the mean
profile of the three donors at each of the five timepoints, over the 6000 genes
that vary most along it. The state at any other time is read off by linear
interpolation between the neighbouring timepoints.

A simulated experiment has four sources of variation. Each donor has its own
per-gene offset, shared by all of its samples. Each donor responds to the
perturbation with its own shift in time, drawn around the mean shift with a
given spread, and that shift is the same at every timepoint. Each sample runs
at its own pace, so that a sample taken at t hours is in the state of
t(1 + e) hours, with e drawn afresh for every sample; this is what makes two
pairs from one donor differ, and without it the paired differences of a
simulated donor agree far more closely than those of a real one. Each sample
also carries independent per-gene noise. Offsets and noise are drawn at the
scale of the real samples about their timepoint means. A departure from the path is a
fixed vector, in a direction unrelated to the trajectory, added to every
perturbed sample; its length is given as a fraction of the distance the
trajectory covers in twelve hours on average.

The samples are returned centred per gene and then within donor, which is how
the real data are prepared, so that a simulated experiment goes through exactly
the analysis a real one does.

Author: Ariana Rahman
"""
import gzip
import os

import numpy as np
import pandas as pd

DATA = os.environ.get("TCLOCK_DATA", os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "results")
N_GENES = 2000
N_GRID = 401
SEED = 20261226
BASE_TIMES = np.array([0.0, 24.0, 72.0, 168.0, 240.0])
# Spread of the donors' own shifts, in hours, at which simulated intervals are
# about as wide as those of the real comparison the trajectory comes from.
DONOR_SPREAD = float(os.environ.get("DONOR_SPREAD", 1.0))
# Spread of a sample's own pace, as a fraction of the time elapsed.
SAMPLE_PACE = float(os.environ.get("SAMPLE_PACE", 0.03))


def load_reference():
    """The real control trajectory and the per-gene scale of its noise."""
    sm = os.path.join(DATA, "GSE266618_series_matrix.txt.gz")
    ex = [l.rstrip("\n").replace('"', "").split("\t")[1:]
          for l in gzip.open(sm, "rt")
          if l.startswith(("!Sample_title", "!Sample_description"))]
    T, Q = (ex[0], ex[1]) if ex[0][0].startswith("CD") else (ex[1], ex[0])
    d = pd.DataFrame([t.split(", ") for t in T],
                     columns=["cell", "t", "g", "donor"], index=Q)
    d["hours"] = d.t.str.replace("h", "").astype(float)
    counts = pd.read_csv(os.path.join(DATA, "GSE266618_counts.csv.gz"),
                         index_col=0)
    meta = d[(d.cell == "CD8") & (d.g == "SafeHarbor")]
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
    keep = np.argsort(mean_t.var(axis=1))[-6000:]
    return mean_t[keep], noise_sd[keep]


def interp_profile(mean_t, hours):
    """The trajectory at an arbitrary time, by linear interpolation."""
    hours = np.clip(hours, BASE_TIMES[0], BASE_TIMES[-1])
    j = int(np.clip(np.searchsorted(BASE_TIMES, hours, side="right") - 1,
                    0, len(BASE_TIMES) - 2))
    w = (hours - BASE_TIMES[j]) / (BASE_TIMES[j + 1] - BASE_TIMES[j])
    return (1.0 - w) * mean_t[:, j] + w * mean_t[:, j + 1]


def centre(X, donors):
    """Centre each gene across samples and then within donor."""
    X = X - X.mean(axis=1, keepdims=True)
    donors = np.asarray(donors)
    for u in np.unique(donors):
        sel = donors == u
        X[:, sel] -= X[:, sel].mean(axis=1, keepdims=True)
    return X


def simulate(mean_t, noise_sd, rng, n_donors, times, shift, departure=0.0,
             donor_spread=None, sample_pace=None):
    """One simulated experiment.

    Parameters
    ----------
    shift : float
        Mean shift of the perturbed arm in hours; negative is behind.
    departure : float
        Length of the off-path vector added to every perturbed sample, as a
        fraction of the distance the trajectory covers in twelve hours on
        average over the time course.
    donor_spread : float
        Standard deviation of the donors' own shifts about the mean, in hours.
    sample_pace : float
        Standard deviation of a sample's own pace, as a fraction of the time
        elapsed since the start.

    Returns
    -------
    L : DataFrame, genes by samples
        Centred per gene and within donor.
    meta : DataFrame
        One row per sample: donor, hours, arm ("Ctrl" or "Pert").
    """
    if donor_spread is None:
        donor_spread = DONOR_SPREAD
    if sample_pace is None:
        sample_pace = SAMPLE_PACE
    off_path = 0.0
    if departure > 0:
        direction = rng.normal(size=mean_t.shape[0])
        direction -= direction.mean()
        direction /= np.linalg.norm(direction)
        length = np.linalg.norm(np.diff(mean_t, axis=1), axis=0).sum()
        twelve_hours = length * 12.0 / (BASE_TIMES[-1] - BASE_TIMES[0])
        off_path = departure * twelve_hours * direction
    X, rows, cols = [], [], []
    for donor in range(n_donors):
        offset = rng.normal(0, noise_sd)
        own_shift = rng.normal(shift, donor_spread) if donor_spread > 0 else shift
        for t in times:
            for arm, dt in (("Ctrl", 0.0), ("Pert", own_shift)):
                pace = 1.0 + rng.normal(0, sample_pace) if sample_pace > 0 else 1.0
                profile = interp_profile(mean_t, t * pace + dt)
                if arm == "Pert":
                    profile = profile + off_path
                X.append(profile + offset + rng.normal(0, noise_sd))
                rows.append(dict(donor=donor, hours=float(t), arm=arm))
                cols.append(f"d{donor}_t{int(t)}_{arm}")
    meta = pd.DataFrame(rows, index=cols)
    L = pd.DataFrame(centre(np.stack(X, axis=1), meta.donor.values), columns=cols)
    return L, meta
