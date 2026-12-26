"""Calibration for pooled screens.

In a pooled screen each perturbation's profile is the sum of however many cells
carried its guide, and that number varies by an order of magnitude between
perturbations. Position and residual are both biased by it: a profile built from
few cells is noisier, sits further off the path, and drifts towards whichever end
of the path the noise favours. Without correcting for it the estimates track cell
number rather than biology; in the macrophage screen the uncalibrated position
correlated with cell count at rho = -0.40, and the five most delayed knockouts
came out as the five most advanced.

The correction is to resample the screen's own control cells into groups of the
same sizes, place each group, and model the mean and spread of both numbers
against log10 of the group size. A perturbation is then reported as a Z score
against the control groups of its own size.

Author: Ariana Rahman
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

__all__ = ["PooledCalibration"]

DEFAULT_SEED = 20261226


def _scalar(v):
    """place() returns arrays; accept either a scalar or a length-1 array."""
    a = np.asarray(v, dtype=float).reshape(-1)
    if a.size != 1:
        raise ValueError(f"place_fn must return one number, got {a.size}")
    return float(a[0])


def _fit(x, y, degree):
    return np.polyfit(x, y, degree)


@dataclass
class PooledCalibration:
    """Mean and spread of a statistic against pooled cell number.

    Build it with :meth:`from_controls`, then call :meth:`z` on a perturbation.
    """
    mean_coef: np.ndarray
    sd_coef: np.ndarray
    n_groups: int
    size_range: tuple
    sd_floor: float = 0.0
    statistic: str = "position"

    @classmethod
    def from_controls(cls, control_cells, place_fn, sizes=None,
                      n_per_size: int = 40, statistic: str = "position",
                      degree: int = 2, seed: int = DEFAULT_SEED,
                      groups=None):
        """Resample control cells into groups and fit the null.

        Parameters
        ----------
        control_cells : ndarray, shape (n_genes, n_cells)
            Counts or log counts for cells carrying a control guide. Pass cells
            from the same lane, batch and timepoint as the perturbations you
            will score, or pass ``groups`` to keep them separate.
        place_fn : callable
            Takes a pooled profile (n_genes,) and returns the statistic.
        sizes : sequence of int, optional
            Group sizes to sample. Defaults to a log-spaced ladder spanning the
            cell counts you will actually score.
        n_per_size : int
            Groups drawn at each size.
        degree : int
            Polynomial degree in log10(size) for both the mean and the spread.
        groups : sequence, optional
            A label per cell (lane, batch); groups are drawn within one label.
        """
        control_cells = np.asarray(control_cells)
        n_cells = control_cells.shape[1]
        if sizes is None:
            sizes = np.unique(np.round(
                np.logspace(np.log10(10), np.log10(max(20, n_cells // 4)), 12)
            ).astype(int))
        rng = np.random.default_rng(seed)

        if groups is None:
            groups = np.zeros(n_cells, dtype=int)
        groups = np.asarray(groups)
        labels = np.unique(groups)

        xs, ys = [], []
        for lab in labels:
            pool = np.flatnonzero(groups == lab)
            for s in sizes:
                if s > len(pool):
                    continue
                for _ in range(n_per_size):
                    pick = rng.choice(pool, size=int(s), replace=False)
                    profile = np.asarray(control_cells[:, pick]).sum(axis=1)
                    xs.append(np.log10(s))
                    ys.append(_scalar(place_fn(profile)))
        xs = np.asarray(xs)
        ys = np.asarray(ys)
        if len(xs) < 20:
            raise ValueError(f"only {len(xs)} control groups; need many more "
                             "to calibrate a spread")

        mean_coef = _fit(xs, ys, degree)
        resid = ys - np.polyval(mean_coef, xs)

        # Spread against size, estimated robustly within each sampled size and
        # then fitted in log space. A polynomial fitted straight to the absolute
        # residuals goes to zero wherever a size happens to give identical
        # placements, which would make every Z score at that size infinite, so
        # the per-size scale is a median absolute deviation and the fit is
        # floored at a fraction of the overall scale.
        uniq = np.unique(xs)
        scales = []
        for u in uniq:
            r = resid[xs == u]
            scales.append(1.4826 * np.median(np.abs(r - np.median(r))))
        scales = np.asarray(scales)
        overall = 1.4826 * np.median(np.abs(resid - np.median(resid)))
        if overall <= 0:
            raise ValueError(
                "the control groups all placed identically, so there is no "
                "spread to calibrate; sample more sizes or more groups")
        floor = 0.1 * overall
        scales = np.maximum(scales, floor)
        sd_degree = min(degree, max(1, len(uniq) - 1))
        sd_coef = _fit(uniq, np.log(scales), sd_degree)

        return cls(mean_coef=mean_coef, sd_coef=sd_coef, n_groups=len(xs),
                   size_range=(int(round(10 ** xs.min())),
                               int(round(10 ** xs.max()))),
                   sd_floor=float(floor), statistic=statistic)

    def expected(self, n_cells):
        return np.polyval(self.mean_coef, np.log10(n_cells))

    def spread(self, n_cells):
        """Fitted standard deviation of the control groups at this size."""
        sd = np.exp(np.polyval(self.sd_coef, np.log10(n_cells)))
        return np.maximum(sd, self.sd_floor)

    def z(self, value, n_cells):
        """Z score of one perturbation against controls of its own size."""
        return (np.asarray(value, dtype=float) - self.expected(n_cells)) \
            / self.spread(n_cells)
