"""Calibration for pooled screens.

In a pooled screen each perturbation's profile is the sum of however many cells
carried its guide, and that number varies by an order of magnitude between
perturbations. Position and residual both depend on it: a profile built from
few cells is noisier, sits further off the path, and is placed differently along
it. In the macrophage screen analysed in the paper, control groups of ten cells
sit at 9.7 h on average and control groups of 250 cells at 15.1 h on the same
path, so a perturbation with tens of cells cannot be compared with a control
pool of hundreds.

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
                      groups=None, spread: str = "sd"):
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
        spread : {"sd", "mad"}
            How the spread of the control groups at one size is measured. See
            :meth:`from_placements`.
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
                    xs.append(int(s))
                    ys.append(_scalar(place_fn(profile)))
        return cls.from_placements(xs, ys, degree=degree, statistic=statistic,
                                   spread=spread)

    @classmethod
    def from_placements(cls, n_cells, values, statistic: str = "position",
                        degree: int = 2, spread: str = "sd"):
        """Fit the null from control groups that have already been placed.

        Use this when the pooling and placement are done outside the class, for
        instance because each profile is normalised by a depth computed over
        all genes while only the path's genes are kept in memory.

        Parameters
        ----------
        n_cells : sequence of int
            The number of cells pooled into each control group.
        values : sequence of float
            The statistic each group received.
        spread : {"sd", "mad"}
            The spread of the groups at one size: their standard deviation, or
            1.4826 times their median absolute deviation. The standard deviation
            is the default because a position is bounded by the ends of the
            path, so with few cells a good share of groups sit exactly at an
            end and the distribution within a size has two modes. A median
            absolute deviation of such a distribution swings between almost
            nothing and the whole length of the path from one size to the next,
            and the scores it gives are not on one scale. Check a calibration by
            scoring the control groups themselves: their Z scores should have a
            standard deviation close to one.
        """
        if spread not in ("sd", "mad"):
            raise ValueError("spread must be 'sd' or 'mad'")
        xs = np.log10(np.asarray(n_cells, dtype=float))
        ys = np.asarray(values, dtype=float)
        if len(xs) != len(ys):
            raise ValueError("n_cells and values must have the same length")
        if len(xs) < 20:
            raise ValueError(f"only {len(xs)} control groups; need many more "
                             "to calibrate a spread")

        mean_coef = _fit(xs, ys, degree)
        resid = ys - np.polyval(mean_coef, xs)

        def scale(r):
            if spread == "sd":
                return float(np.std(r, ddof=1)) if len(r) > 1 else 0.0
            return float(1.4826 * np.median(np.abs(r - np.median(r))))

        # Spread against size, measured within each sampled size and fitted in
        # log space. It is floored at a fraction of the overall scale, because
        # a size at which every group happens to be placed identically would
        # otherwise make every Z score at that size infinite.
        uniq = np.unique(xs)
        scales = np.asarray([scale(resid[xs == u]) for u in uniq])
        overall = scale(resid)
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
