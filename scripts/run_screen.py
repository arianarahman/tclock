"""A pooled CRISPR screen with a transcriptome read-out, scored per perturbation.

GSE263761: RAW 264.7 macrophages carrying a pooled library against 135
transcription and chromatin regulators, infected with Listeria and harvested at
0, 6 and 24 hours, three 10x lanes per timepoint.

For each lane the reference path is built from the non-targeting cells of the
other lanes, so no cell contributes to the path it is placed on. Every profile
in the lane, a knockout's cells or a group of non-targeting cells, is the sum of
its cells' counts on a log CPM scale, centred per gene within the lane to remove
the lane effect, and placed.

The non-targeting cells of a lane are split at random into two halves that
share no cell. Both are resampled into groups of ten cells and more. The
groups of the first half fit the calibration, the mean and spread of position
and of residual against the number of cells, and each knockout is scored
against it at its own number of cells, lane by lane. The groups of the second
half are never used to fit anything. They give the null distribution of a
knockout's combined score, drawn for that knockout's own lanes and cell
numbers, and they are scored as if they were knockouts to check that the
P values and the false discovery rate mean what they say.

Three things are written:

    results/screen_positions.csv   every profile: lane, cells, position, residual
    results/screen_scores.csv      every knockout: raw shift and calibrated score
    results/screen_summary.csv     the dependence on cell number, before and after

Needs the nine filtered_feature_bc_matrix.h5 files of GSE263761 in the data
folder (TCLOCK_DATA).

Author: Ariana Rahman
"""
import os

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

from tclock import make_path, place, PooledCalibration

DATA = os.environ.get("TCLOCK_DATA", os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "results")
SEED = int(os.environ.get("SCREEN_SEED", 20261226))
LANES = ["A1", "A2", "A3", "B1", "B2", "B3", "C1", "C2", "C3"]
HOUR = {"A": 0.0, "B": 6.0, "C": 24.0}
TIMES = [0.0, 6.0, 24.0]
SIZES = [10, 15, 20, 30, 50, 75, 100, 150, 250]
N_PER_SIZE = 40
N_GENES = 2000
MIN_CELLS = 10        # cells a knockout needs in a lane to be placed there
MIN_LANES = 4         # lanes a knockout needs to be scored
N_NULL = 4000         # draws for the null of each knockout's combined score
N_CHECK = 500         # mock screens of held-out control groups


def load(lane):
    """Expression (cells by genes, sparse) and the perturbation each cell carries."""
    f = os.path.join(DATA, f"GSE263761_CROPseq_KO150_{lane}_"
                          "filtered_feature_bc_matrix.h5")
    with h5py.File(f, "r") as h:
        m = h["matrix"]
        shape = tuple(m["shape"][:])
        X = sp.csc_matrix((m["data"][:], m["indices"][:], m["indptr"][:]),
                          shape=shape).T.tocsr()                 # cells by features
        kind = m["features/feature_type"][:].astype(str)
        name = m["features/name"][:].astype(str)
    guide = np.flatnonzero(kind == "CRISPR Guide Capture")
    gene = np.flatnonzero(kind == "Gene Expression")
    G = X[:, guide].toarray()
    target = np.array(["NT" if n.startswith("NonTargeting")
                       else n.rsplit("_", 1)[0] for n in name[guide]])
    order = np.argsort(-G, axis=1)
    rows = np.arange(len(G))
    top, second = G[rows, order[:, 0]], G[rows, order[:, 1]]
    # one guide, clearly: at least 3 UMIs and at least 3 times the runner-up
    ok = (top >= 3) & (top >= 3 * np.maximum(second, 1e-9))
    label = np.where(ok, target[order[:, 0]], "none")
    return X[:, gene].astype(np.float32).tocsr(), label


def log_cpm(counts):
    return np.log2(counts / counts.sum() * 1e6 + 1)


def place_all():
    rng = np.random.default_rng(SEED)
    data = {lane: load(lane) for lane in LANES}
    pool = {lane: np.asarray(E[lab == "NT"].sum(axis=0)).ravel()
            for lane, (E, lab) in data.items()}

    rows = []
    for lane in LANES:
        ref = np.stack(
            [np.mean([log_cpm(pool[l]) for l in LANES
                      if l != lane and HOUR[l[0]] == h], axis=0)
             for h in TIMES], axis=1)
        path = make_path(ref, TIMES, n_genes=N_GENES, center_genes=True)

        E, lab = data[lane]
        depth = np.asarray(E.sum(axis=1)).ravel()
        Esel = E[:, path.genes]

        def pooled(idx):
            s = np.asarray(Esel[idx].sum(axis=0)).ravel()
            return np.log2(s / depth[idx].sum() * 1e6 + 1)

        cols, meta = [], []
        for t in pd.unique(lab):
            if t == "none":
                continue
            idx = np.flatnonzero(lab == t)
            if len(idx) < MIN_CELLS:
                continue
            cols.append(pooled(idx))
            meta.append((t, len(idx),
                         "knockout" if t != "NT" else "control pool", ""))
        nt = rng.permutation(np.flatnonzero(lab == "NT"))
        halves = {"fit": nt[:len(nt) // 2], "held out": nt[len(nt) // 2:]}
        for part, cells in halves.items():
            for size in SIZES:
                if size > len(cells) // 2:
                    break
                for _ in range(N_PER_SIZE):
                    cols.append(pooled(rng.choice(cells, size, replace=False)))
                    meta.append(("NT group", size, "control group", part))

        X = np.stack(cols, axis=1)
        # centre each gene within the lane; the path's own gene mean is added
        # back because place() removes it for a path built with center_genes
        X = X - X.mean(axis=1, keepdims=True) + path.gene_mean[:, None]
        pos, res = place(path, X, preselected=True)
        for (t, n, kind, part), p, r in zip(meta, pos, res):
            rows.append(dict(lane=lane, hour=HOUR[lane[0]], target=t, cells=n,
                             kind=kind, part=part, position=p, residual=r))
        print(f"lane {lane}: {len(cols)} profiles, {len(nt)} non-targeting cells",
              flush=True)
    return pd.DataFrame(rows)


STATS = ("position", "residual")


def score(P):
    rng = np.random.default_rng(SEED + 1)
    ctrl = P[P.kind == "control group"].copy()
    ko = P[P.kind == "knockout"].copy()
    whole = P[P.kind == "control pool"].set_index("lane")

    fit = ctrl[ctrl.part == "fit"]
    cal = {lane: {s: PooledCalibration.from_placements(g.cells, g[s], statistic=s)
                  for s in STATS}
           for lane, g in fit.groupby("lane")}
    largest = fit.groupby("lane").cells.max()

    def z(df, s):
        # a profile with more cells than the largest control group of its lane
        # is scored at that size, where the calibration was fitted
        return np.array([float(cal[l][s].z(v, min(n, largest[l])))
                         for l, v, n in zip(df.lane, df[s], df.cells)])

    for s in STATS:
        ko["z_" + s] = z(ko, s)
        ko["raw_" + s] = ko[s].values - whole.loc[ko.lane, s].values
        ctrl["z_" + s] = z(ctrl, s)

    agg = ko.groupby("target").agg(
        lanes=("lane", "size"), cells=("cells", "mean"),
        raw_shift=("raw_position", "mean"), raw_residual=("raw_residual", "mean"),
        z_position=("z_position", "mean"), z_residual=("z_residual", "mean"))
    agg = agg[agg.lanes >= MIN_LANES]
    for s in STATS:
        agg["Z_" + s] = agg["z_" + s] * np.sqrt(agg.lanes)

    # Held-out control groups, by lane and size, in two sets that share no
    # group: one gives the null of a knockout's score, the other is scored as
    # if it were a knockout.
    held = ctrl[ctrl.part == "held out"]
    sets = {"null": {}, "check": {}}
    for (lane, size), g in held.groupby(["lane", "cells"]):
        v = g[["z_position", "z_residual"]].values[rng.permutation(len(g))]
        sets["null"][lane, size] = v[:len(v) // 2]
        sets["check"][lane, size] = v[len(v) // 2:]
    sizes = {lane: np.array(sorted(k[1] for k in sets["null"] if k[0] == lane))
             for lane in held.lane.unique()}

    def pattern(target):
        """The lanes of a knockout, each with the nearest control group size."""
        g = ko[ko.target == target]
        return [(l, int(sizes[l][np.argmin(np.abs(np.log(sizes[l] / n)))]))
                for l, n in zip(g.lane, g.cells)]

    def draw(which, cells, n):
        """Combined scores of n mock knockouts with one knockout's pattern."""
        z_ = np.stack([sets[which][k][rng.integers(len(sets[which][k]), size=n)]
                       for k in cells], axis=0)
        return z_.mean(axis=0) * np.sqrt(len(cells))

    patterns = {t: pattern(t) for t in agg.index}
    null = {t: draw("null", patterns[t], N_NULL) for t in agg.index}

    def p_value(t, Z):
        """Two-sided, against the null of knockout t; Z is (n, 2) or (2,)."""
        Z = np.atleast_2d(Z)
        p = (np.abs(null[t])[None, :, :] >= np.abs(Z)[:, None, :]).mean(axis=1)
        return np.clip(p, 1.0 / N_NULL, 1.0)

    P_ = np.concatenate([p_value(t, agg.loc[t, ["Z_position", "Z_residual"]]
                                 .values.astype(float)) for t in agg.index])
    for j, s in enumerate(STATS):
        agg["p_" + s] = P_[:, j]
        agg["q_" + s] = stats.false_discovery_control(agg["p_" + s])

    # Mock screens: every knockout replaced by held-out control groups in its
    # own lanes and sizes, and put through the same P values and the same FDR.
    mock = np.stack([p_value(t, draw("check", patterns[t], N_CHECK))
                     for t in agg.index], axis=1)            # (N_CHECK, targets, 2)
    check = {}
    for j, s in enumerate(STATS):
        q = np.stack([stats.false_discovery_control(row) for row in mock[:, :, j]])
        check[s] = dict(
            share_p_below_0_05=float((mock[:, :, j] <= 0.05).mean()),
            share_p_below_0_01=float((mock[:, :, j] <= 0.01).mean()),
            mean_discoveries=float((q < 0.1).sum(axis=1).mean()),
            share_of_screens_with_any=float(((q < 0.1).sum(axis=1) > 0).mean()))
    return agg.sort_values("Z_position"), check, ctrl, ko


def summarise(P, agg, check, ctrl, ko):
    rows = []

    def add(what, value, p=np.nan, n=np.nan):
        rows.append(dict(quantity=what, value=value, p_value=p, n=n))

    by_size = ctrl.groupby("cells").agg(position=("position", "mean"),
                                        residual=("residual", "mean"))
    for size, r in by_size.iterrows():
        add(f"control groups of {size} cells, mean position (h)", r.position)
        add(f"control groups of {size} cells, mean residual", r.residual)
    for s in ("position", "residual"):
        r = stats.spearmanr(ctrl.cells, ctrl[s])
        add(f"control groups, {s} against cells, Spearman", r.statistic,
            r.pvalue, len(ctrl))
    pool = P[P.kind == "control pool"]
    add("control pools, median cells", float(pool.cells.median()))
    add("knockout profiles, median cells", float(ko.cells.median()))
    add("knockouts scored", float(len(agg)))
    add("raw shift against the control pool, mean (h)", agg.raw_shift.mean())
    add("raw shift against the control pool, fraction negative",
        float((agg.raw_shift < 0).mean()))
    w = stats.wilcoxon(agg.raw_shift)
    add("raw shift against the control pool, Wilcoxon signed-rank", w.statistic,
        w.pvalue, len(agg))
    add("calibrated position score, mean", agg.Z_position.mean())
    add("calibrated position score, median", agg.Z_position.median())
    add("calibrated position score, fraction negative",
        float((agg.Z_position < 0).mean()))
    for name, col in (("raw shift", "raw_shift"),
                      ("calibrated position score", "Z_position"),
                      ("raw residual difference", "raw_residual"),
                      ("calibrated residual score", "Z_residual")):
        r = stats.spearmanr(agg[col], agg.cells)
        add(f"{name} against cells per knockout, Spearman", r.statistic,
            r.pvalue, len(agg))
    held = ctrl[ctrl.part == "held out"]
    add("held-out control groups against the calibration, mean of position z",
        held.z_position.mean())
    add("held-out control groups against the calibration, sd of position z",
        held.z_position.std())
    add("held-out control groups against the calibration, mean of residual z",
        held.z_residual.mean())
    add("held-out control groups against the calibration, sd of residual z",
        held.z_residual.std())
    add("control groups placed at either end of the path",
        float(((ctrl.position <= TIMES[0]) | (ctrl.position >= TIMES[-1])).mean()))
    largest = ctrl[ctrl.part == "fit"].groupby("lane").cells.max()
    add("knockout profiles with more cells than the largest control group of "
        "their lane", float((ko.cells.values > largest[ko.lane].values).mean()))
    for s in STATS:
        add(f"knockouts at FDR < 0.1 on {s}", float((agg["q_" + s] < 0.1).sum()))
        add(f"mock screens of held-out control groups, share of P <= 0.05 on {s}",
            check[s]["share_p_below_0_05"], n=N_CHECK * len(agg))
        add(f"mock screens of held-out control groups, share of P <= 0.01 on {s}",
            check[s]["share_p_below_0_01"], n=N_CHECK * len(agg))
        add(f"mock screens of held-out control groups, mean number at FDR < 0.1 "
            f"on {s}", check[s]["mean_discoveries"], n=N_CHECK)
        add(f"mock screens of held-out control groups, share with any at "
            f"FDR < 0.1 on {s}", check[s]["share_of_screens_with_any"], n=N_CHECK)
    add("knockout profiles placed at either end of the path",
        float(((ko.position <= TIMES[0]) | (ko.position >= TIMES[-1])).mean()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    P = place_all()
    P.round(6).to_csv(os.path.join(OUT, "screen_positions.csv"), index=False)
    agg, check, ctrl, ko = score(P)
    agg.round(5).to_csv(os.path.join(OUT, "screen_scores.csv"))
    S = summarise(P, agg, check, ctrl, ko)
    S.to_csv(os.path.join(OUT, "screen_summary.csv"), index=False)
    pd.set_option("display.width", 200)
    print(S.to_string(index=False))
    print("\nfurthest behind after calibration:")
    print(agg.head(8)[["lanes", "cells", "raw_shift", "Z_position", "q_position",
                       "Z_residual"]].round(2).to_string())
    print("\nfurthest ahead after calibration:")
    print(agg.tail(5)[["lanes", "cells", "raw_shift", "Z_position",
                       "q_position"]].round(2).to_string())
