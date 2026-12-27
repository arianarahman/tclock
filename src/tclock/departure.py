"""Testing a departure from the trajectory by direction instead of by distance.

The residual, ``sqrt(1 - r_max**2)``, is how far a sample sits off the path. A
paired test on the difference in residual between the arms looks like a test
for a departure, but what it reports depends on how the reference was built.
Against a reference built from controls alone, perturbed samples sit further
from the path whenever the arms differ in any way, a delay included, so the
difference is positive by construction. Against a reference built from both
arms that asymmetry is gone, but the residual is an angle, and the same noise
opens a wider angle where expression is closer to its mean over the time
course. The residual of a sample therefore depends on where along the path it
lies, and a pure delay changes it.

The alternative is to ask whether the perturbed arm leaves the path in a
consistent direction. Noise is close to isotropic, so the deviations of
independent donors are close to orthogonal to each other. A change of state
that the trajectory does not contain pushes every donor the same way, so their
deviation vectors align. Agreement in direction has three further properties:

* it does not depend on the overall size of the residual, so a reference that
  inflates every residual by much the same amount does not create a false
  positive;
* swapping the two arms of a pair flips the sign of that pair's deviation
  vector, so the exact sign-flip permutation test applies unchanged;
* the statistic is a mean of pairwise cosines, so its null expectation is zero
  whatever the dimension, with no calibration needed.

The statistic is

    A = mean over units i < j of  cos(v_i, v_j)

where ``v_i`` is the difference (treated minus control) of unit ``i`` with
everything the path can express projected out, normalised to unit length.
Under the null that the arms differ only in position along the path, or not at
all, the ``v_i`` are unrelated directions and ``A`` has expectation zero. Under
a shared departure ``A`` is positive, and it is roughly the share of a unit's
off-path difference that is common to the units.

When each donor is placed on a path built from the other donors, every path
keeps its own genes, so the donors' vectors have to be compared gene by gene:
ask :func:`deviation_vectors` for ``all_genes=True`` before stacking them.

Two limits. The path must be built from both arms: with samples centred within
donor, the mean difference between the arms lies inside the span of a path
built from control samples alone, so projecting out that span removes exactly
what the donors share. And the test cannot tell a departure from a delay along
a bend of the trajectory that falls between two sampled timepoints, because
delayed samples then lie off the polyline in the same direction in every donor.

Author: Ariana Rahman
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .estimate import DEFAULT_SEED, pd_unique

__all__ = ["deviation_vectors", "in_all_genes", "path_basis", "alignment",
           "alignment_p", "test_departure", "decompose", "DepartureResult"]


@dataclass
class DepartureResult:
    """The outcome of :func:`test_departure`."""

    alignment: float
    p_value: float
    p_floor: float
    n_pairs: int
    n_units: int
    mean_residual_difference: float
    exact: bool

    def __str__(self) -> str:
        return (f"alignment {self.alignment:+.3f}, p = {self.p_value:.4g} "
                f"(floor {self.p_floor:.4g}), {self.n_pairs} pairs in "
                f"{self.n_units} units, mean residual difference "
                f"{self.mean_residual_difference:+.4f}")


def _unit(x, axis=0):
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    n = np.where(n == 0.0, 1.0, n)
    return x / n


def _prepare(path, X):
    """Normalise samples the way ``place`` does, returning the gene-space rows."""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    x = X[path.genes] if X.shape[0] != len(path.genes) else X
    if path.center_genes:
        x = x - path.gene_mean[:, None]
    x = x - x.mean(axis=0, keepdims=True)
    return _unit(x, axis=0)


def in_all_genes(path, V, n_all_genes):
    """Vectors over a path's own genes, written into the space of all genes.

    A path keeps the genes that vary most in its own reference, so two paths
    built from different donors keep different genes, and row ``i`` of a vector
    from one is not the gene of row ``i`` of a vector from the other. Vectors
    from different paths can only be compared gene by gene. This puts each
    value at the row of its gene in the full expression matrix and leaves the
    genes the path does not use at zero.
    """
    V = np.asarray(V, dtype=float)
    if V.ndim == 1:
        V = V[:, None]
    if V.shape[0] != len(path.genes):
        raise ValueError(f"{V.shape[0]} rows for a path of {len(path.genes)} genes")
    if n_all_genes <= int(np.max(path.genes)):
        raise ValueError(f"the path indexes gene {int(np.max(path.genes))} but "
                         f"n_all_genes is {n_all_genes}")
    out = np.zeros((int(n_all_genes), V.shape[1]))
    out[np.asarray(path.genes)] = V
    return out


def deviation_vectors(path, X_treated, X_control, all_genes: bool = False):
    """Off-path deviation of each treated sample relative to its control.

    For each pair the treated sample's difference from its control is taken in
    the normalised gene space, and everything in the span of the path is
    removed (see :func:`path_basis`). What is left is the part of the
    difference the trajectory cannot express.

    Parameters
    ----------
    all_genes : bool
        Return the vectors in the space of every gene of the expression matrix
        (see :func:`in_all_genes`) instead of the path's own genes. Use it
        whenever vectors from more than one path are brought together, as when
        every donor is placed on a path built from the other donors: the paths
        then select different genes, and the vectors agree row for row only in
        the space of all genes. ``X_treated`` must then hold every gene.

    Returns
    -------
    V : ndarray, shape (n_genes, n_pairs)
        Unit deviation vectors, one per pair.
    """
    t = _prepare(path, X_treated)
    c = _prepare(path, X_control)
    if t.shape[1] != c.shape[1]:
        raise ValueError(f"{t.shape[1]} treated and {c.shape[1]} control "
                         "samples: the arms must be paired")
    d = t - c
    B = path_basis(path)                             # (n_genes, k)
    V = _unit(d - B @ (B.T @ d), axis=0)
    if not all_genes:
        return V
    n_all = np.asarray(X_treated).shape[0]
    return in_all_genes(path, V, n_all)


def path_basis(path, tol: float = 1e-8):
    """An orthonormal basis for everything the trajectory itself can express.

    Removing only the tangent at a pair's own position is not enough. The path
    is curved, so a large shift along it leaves a component perpendicular to the
    local tangent, and that component is the same for every pair, which the
    alignment statistic would read as a shared departure. Projecting out the
    whole linear span of the curve removes any movement along the trajectory,
    however curved, and any change of scale, so what is left is only what the
    trajectory cannot reach.

    The span has at most as many dimensions as the path has reference
    timepoints, and one fewer when the reference profiles sum to zero, as they
    do when every sample was centred within its donor and the reference pools
    complete donors. The dimension is therefore taken from the singular values
    of the curve and not assumed.
    """
    key = getattr(path, "_basis_cache", None)
    if key is not None:
        return key
    C = np.asarray(path.curve, dtype=float)
    # Every point of a segment is a combination of the segment's two ends, so
    # a few points per segment span what the whole curve spans.
    n = len(C)
    C = C[np.unique(np.round(np.linspace(0, n - 1, 8 * len(path.times)))
                    .astype(int))]
    _, S, Vt = np.linalg.svd(C, full_matrices=False)
    k = max(int((S > tol * S[0]).sum()), 1)
    B = Vt[:k].T
    try:
        object.__setattr__(path, "_basis_cache", B)
    except Exception:
        pass
    return B


def alignment(V):
    """Mean pairwise cosine between unit deviation vectors."""
    V = np.asarray(V, dtype=float)
    n = V.shape[1]
    if n < 2:
        raise ValueError(f"alignment needs at least 2 units, got {n}")
    G = V.T @ V
    return float((G.sum() - np.trace(G)) / (n * (n - 1)))


def alignment_p(V, exact_max: int = 22, n_resample: int = 100_000,
                seed: int = DEFAULT_SEED):
    """One-sided sign-flip p value for positive alignment.

    Swapping a pair's two arms negates its deviation vector, so the null
    distribution is generated by sign-flipping the columns of ``V``. The test is
    exact while the number of units allows the whole set of flips to be
    enumerated, and sampled above that. Because flipping every sign leaves the
    statistic unchanged, only half the flips are distinct, which is why the
    floor is 2 / 2**n as it is for the paired shift.
    """
    V = np.asarray(V, dtype=float)
    n = V.shape[1]
    G = V.T @ V
    iu = np.triu_indices(n, 1)
    g = G[iu]
    obs = float(2.0 * g.sum() / (n * (n - 1)))
    floor = 2.0 ** (1 - n) if n <= 60 else 0.0

    if n <= exact_max:
        s = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * -2 + 1
        exact = True
    else:
        rng = np.random.default_rng(seed)
        s = rng.choice(np.array([-1, 1]), size=(n_resample, n))
        exact = False
    stats = 2.0 * (s[:, iu[0]] * s[:, iu[1]] * g).sum(axis=1) / (n * (n - 1))
    p = float((stats >= obs - 1e-12).mean())
    return max(p, floor if exact else 1.0 / len(stats)), floor, exact


def test_departure(path, X_treated, X_control, cluster=None,
                   seed: int = DEFAULT_SEED) -> DepartureResult:
    """Test whether the treated arm departs from the trajectory consistently.

    Parameters
    ----------
    path : ReferencePath
        Built from held-out samples with **both arms pooled**. With samples
        centred within donor, a path built from control samples alone has the
        mean difference between the arms inside its span, and projecting that
        span out removes what the donors share.
    X_treated, X_control : ndarray
        Matched columns: column i of one is the partner of column i of the
        other.
    cluster : array-like, optional
        One label per pair. Pairs sharing a label are averaged into one unit
        before the test, so the donor rather than the pair sets the floor.
    """
    V = deviation_vectors(path, X_treated, X_control)
    n_pairs = V.shape[1]
    if cluster is None:
        U = V
        units = n_pairs
    else:
        cluster = np.asarray(cluster)
        labels = pd_unique(cluster)
        U = _unit(np.stack([V[:, cluster == k].mean(axis=1) for k in labels],
                           axis=1), axis=0)
        units = len(labels)
    a = alignment(U)
    p, floor, exact = alignment_p(U, seed=seed)

    t = _prepare(path, X_treated)
    c = _prepare(path, X_control)
    rt = (path.curve @ t).max(axis=0)
    rc = (path.curve @ c).max(axis=0)
    dres = float(np.mean(np.sqrt(np.clip(1 - rt ** 2, 0, 1))
                         - np.sqrt(np.clip(1 - rc ** 2, 0, 1))))
    return DepartureResult(alignment=a, p_value=p, p_floor=floor,
                           n_pairs=n_pairs, n_units=units,
                           mean_residual_difference=dres, exact=exact)


def decompose(path, X_treated, X_control, cluster=None):
    """Split the consistent arm difference by the path's span, against the
    dimensional null that makes the split interpretable.

    The raw split is not interpretable on its own. The path spans ``k`` of the
    ``d`` dimensions the samples live in, with ``k`` at most the number of
    reference timepoints and ``d`` one fewer than the number of genes, so a
    direction with no relation to the trajectory still falls mostly outside it:
    for an isotropic random direction the expected share of squared length
    inside a ``k`` dimensional subspace is exactly ``k / d``, about 0.002 with
    2000 genes. That is why the raw off-path fraction is above 0.88 for every
    comparison, and it is arithmetic rather than biology.

    Measured against that null the same number becomes useful. The share of
    squared length inside a ``k`` dimensional subspace, for an isotropic
    direction, is Beta(k/2, (d-k)/2) distributed, so the along-path share has an
    exact null distribution with no simulation. In the comparisons of the
    paper the along-path share was 3 to 56 times ``k / d`` and did not follow
    the size of the shift, so the ratio is reported as a description and not
    interpreted further.

    Pairs are averaged within a unit and then across units, so only what is
    consistent between donors is split; noise that differs between them cancels
    rather than inflating the off-path share.

    Returns
    -------
    dict
        ``along_path_fraction`` and ``off_path_fraction`` of the consistent
        difference's squared length; ``expected_along_fraction`` = ``k / d``;
        ``along_enrichment`` = the ratio of the two; ``along_p``, the one-sided
        Beta p value for an along-path component; ``consistency``, the squared
        length of the mean difference over the mean squared length of the
        per-unit differences, so 1 means every unit moved identically and 0
        means they cancel; and ``k``, ``d``.
    """
    from scipy.stats import beta as _beta

    t = _prepare(path, X_treated)
    c = _prepare(path, X_control)
    d_vec = t - c
    if cluster is not None:
        cluster = np.asarray(cluster)
        d_vec = np.stack([d_vec[:, cluster == u].mean(axis=1)
                          for u in pd_unique(cluster)], axis=1)
    per_unit = float(np.mean(np.sum(d_vec ** 2, axis=0)))
    D = d_vec.mean(axis=1)
    B = path_basis(path)
    along = B @ (B.T @ D)
    tot = float(D @ D)
    if tot == 0.0:
        raise ValueError("the two arms have an identical mean difference of zero")
    f_along = float(along @ along) / tot

    k = int(B.shape[1])
    # the samples are centred across genes, so one dimension is already spent
    dim = int(len(path.genes)) - 1
    expected = k / dim
    p = float(_beta.sf(f_along, k / 2.0, (dim - k) / 2.0))
    return dict(along_path_fraction=f_along, off_path_fraction=1.0 - f_along,
                expected_along_fraction=expected,
                along_enrichment=f_along / expected,
                along_p=p,
                consistency=tot / per_unit if per_unit else float("nan"),
                k=k, d=dim)


# pytest would otherwise collect this as a test case because of its name.
test_departure.__test__ = False
