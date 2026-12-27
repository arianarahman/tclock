"""The reference trajectory and the placement of samples on it.

A path is the polyline through the mean profiles of the reference samples at
each timepoint, restricted to the genes that vary most across them. A sample is
placed at the point of the path it correlates best with.

Author: Ariana Rahman
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

__all__ = ["ReferencePath", "make_path", "place"]


@dataclass
class ReferencePath:
    """A trajectory through expression space, interpolated between timepoints.

    Attributes
    ----------
    genes : ndarray of int
        Row indices of the expression matrix that define the space.
    grid : ndarray of float
        The interpolated positions, in the units of ``times``.
    curve : ndarray, shape (n_grid, n_genes)
        Each interpolated point, centred across genes and unit-normalised, so a
        dot product with a likewise-normalised sample is a correlation.
    times : ndarray of float
        The reference timepoints the path was built from.
    gene_mean : ndarray, shape (n_genes,)
        The reference's own per-gene mean.
    center_genes : bool
        Whether that mean is subtracted from the path and from every sample
        before placing it. False is the estimator validated on the CAR T,
        hepatocyte and motor neuron datasets, and it is strictly scale-free:
        multiplying a sample by a constant or adding one to it changes neither
        number. True is the variant used for pooled screens, where subtracting
        the reference's own gene mean stabilises profiles built from few cells;
        it gives up invariance to a change of scale, so every profile compared
        under it must be on one scale (counts summed over cells, as in a screen).
    """

    genes: np.ndarray
    grid: np.ndarray
    curve: np.ndarray
    times: np.ndarray
    gene_mean: np.ndarray = field(repr=False)
    center_genes: bool = False

    def place(self, X, preselected: bool = False):
        """Place one or more samples. See :func:`place`."""
        return place(self, X, preselected=preselected)

    def __len__(self) -> int:
        return len(self.grid)


def make_path(reference, times, n_grid: int = 801, n_genes: int = 2000,
              genes=None, center_genes: bool = False) -> ReferencePath:
    """Build a reference trajectory from one profile per timepoint.

    Parameters
    ----------
    reference : ndarray, shape (n_all_genes, n_timepoints)
        Log-scale expression, one column per reference timepoint, in time order.
        For the samples of one donor, build it from the samples of the *other*
        donors, so that no sample draws the path towards itself, and pool both
        arms, so that the path does not change when the arms of a donor are
        exchanged.
    times : sequence of float
        The timepoints, in the units you want positions reported in.
    n_grid : int
        How finely to interpolate between timepoints. The spacing of the grid is
        the resolution of the estimator, so keep it well below the effect size
        you expect. 801 points over five timepoints is about 0.3 of a timepoint
        interval.
    n_genes : int
        Use the this many most time-varying genes of the reference. Ignored when
        ``genes`` is given.
    genes : sequence of int, optional
        Explicit gene indices, for a pre-specified list.
    center_genes : bool
        See :class:`ReferencePath`. Leave False unless you are pooling cells.

    Returns
    -------
    ReferencePath
    """
    reference = np.asarray(reference, dtype=float)
    times = np.asarray(times, dtype=float)
    if reference.shape[1] != len(times):
        raise ValueError(
            f"reference has {reference.shape[1]} columns but {len(times)} times")
    if len(times) < 3:
        raise ValueError("a path needs at least 3 timepoints")
    if np.any(np.diff(times) <= 0):
        raise ValueError("times must be strictly increasing")

    if genes is None:
        sel = np.argsort(reference.var(axis=1))[-n_genes:]
        sel = np.sort(sel)
    else:
        sel = np.asarray(genes, dtype=int)

    idx = np.arange(len(times), dtype=float)
    grid_idx = np.linspace(0.0, len(times) - 1.0, n_grid)
    grid = np.interp(grid_idx, idx, times)

    sub = reference[sel]
    gene_mean = sub.mean(axis=1)
    curve = np.stack(
        [np.interp(grid_idx, idx, sub[i]) for i in range(sub.shape[0])], axis=1)
    if center_genes:
        curve = curve - gene_mean[None, :]
    curve = curve - curve.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(curve, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    curve = curve / norm

    return ReferencePath(genes=sel, grid=grid, curve=curve, times=times,
                         gene_mean=gene_mean, center_genes=center_genes)


def place(path: ReferencePath, X, preselected: bool = False):
    """Place samples on a path.

    Parameters
    ----------
    path : ReferencePath
    X : ndarray
        Log-scale expression. Either (n_all_genes,) / (n_all_genes, n_samples)
        with all genes, or the already-subset rows when ``preselected`` is True.
    preselected : bool
        True when ``X`` holds only the path's own genes, in the path's order.

    Returns
    -------
    position : ndarray, shape (n_samples,)
        Position along the path, in the units of the reference times.
    residual : ndarray, shape (n_samples,)
        sqrt(1 - r_max**2), between 0 (on the path) and 1 (orthogonal to it).

    Notes
    -----
    With ``path.center_genes`` False, both numbers are scale-free: multiplying a
    sample by a constant, or adding one, does not change them. Neither is
    interpretable in isolation.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if not preselected:
        if X.shape[0] <= int(path.genes.max()):
            raise ValueError(
                f"X has {X.shape[0]} rows but the path indexes gene "
                f"{int(path.genes.max())}; pass the same full expression matrix "
                "the path was built from, or preselected=True with the path's "
                "own genes")
    x = X if preselected else X[path.genes]
    if x.shape[0] != len(path.genes):
        raise ValueError(
            f"expected {len(path.genes)} genes, got {x.shape[0]}; pass "
            "preselected=True only when X already holds the path's genes")

    if path.center_genes:
        x = x - path.gene_mean[:, None]
    x = x - x.mean(axis=0, keepdims=True)
    norm = np.linalg.norm(x, axis=0, keepdims=True)
    norm[norm == 0] = 1.0
    x = x / norm

    r = path.curve @ x                      # (n_grid, n_samples)
    j = np.argmax(r, axis=0)
    r_max = r[j, np.arange(r.shape[1])]
    return path.grid[j], np.sqrt(np.clip(1.0 - r_max ** 2, 0.0, 1.0))
