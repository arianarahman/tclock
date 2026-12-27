"""Tests of the direction test for a departure from the path.

Author: Ariana Rahman
"""
import numpy as np
import pytest

from tclock import (make_path, place, deviation_vectors, path_basis,
                    alignment, alignment_p, test_departure, decompose)

RNG = np.random.default_rng(20261226)
TIMES = np.array([0.0, 24.0, 72.0, 168.0])


def toy(n_genes=400):
    """A curved reference path and a helper to read a time off it."""
    base = RNG.normal(size=(n_genes, len(TIMES)))
    base = np.cumsum(base, axis=1)            # a smooth, curved trajectory
    path = make_path(base, TIMES, n_genes=n_genes, n_grid=401)
    at = lambda h: np.stack(                  # noqa: E731
        [np.interp(h, TIMES, base[i]) for i in range(n_genes)], axis=0)
    return base, path, at


def test_basis_spans_the_path_and_is_small():
    base, path, _ = toy()
    B = path_basis(path)
    assert B.shape[1] <= len(TIMES) + 1
    # every point of the curve lies in the span, to numerical precision
    C = path.curve.T
    assert np.allclose(B @ (B.T @ C), C, atol=1e-8)


def test_a_pure_delay_does_not_align():
    """The whole point: moving along the path must not read as a departure."""
    base, path, at = toy()
    T, C = [], []
    for h in (24.0, 72.0, 120.0):
        for k in range(4):
            C.append(at(h) + 0.01 * RNG.normal(size=base.shape[0]))
            T.append(at(h - 12.0) + 0.01 * RNG.normal(size=base.shape[0]))
    V = deviation_vectors(path, np.stack(T, axis=1), np.stack(C, axis=1))
    assert abs(alignment(V)) < 0.25


def test_a_shared_departure_aligns_and_is_detected():
    base, path, at = toy()
    off = RNG.normal(size=base.shape[0])
    off -= off.mean()
    off /= np.linalg.norm(off)
    scale = np.linalg.norm(at(72.0) - at(24.0))
    T, C = [], []
    for h in (24.0, 72.0, 120.0):
        for k in range(3):
            C.append(at(h) + 0.01 * RNG.normal(size=base.shape[0]))
            T.append(at(h) + 0.3 * scale * off
                     + 0.01 * RNG.normal(size=base.shape[0]))
    r = test_departure(path, np.stack(T, axis=1), np.stack(C, axis=1))
    assert r.alignment > 0.5
    assert r.p_value <= r.p_floor + 1e-12


def test_alignment_is_blind_to_the_size_of_the_residual():
    """Scaling every deviation leaves alignment unchanged, which is why the
    control-reference bias cannot create a false positive."""
    V = RNG.normal(size=(50, 5))
    V = V / np.linalg.norm(V, axis=0, keepdims=True)
    a = alignment(V)
    W = V * np.array([1.0, 5.0, 0.2, 10.0, 3.0])
    W = W / np.linalg.norm(W, axis=0, keepdims=True)
    assert alignment(W) == pytest.approx(a)


def test_sign_flip_floor_and_exactness():
    V = RNG.normal(size=(80, 4))
    V /= np.linalg.norm(V, axis=0, keepdims=True)
    p, floor, exact = alignment_p(V)
    assert exact
    assert floor == pytest.approx(2.0 ** -3)
    assert p >= floor


def test_flipping_a_pair_flips_its_vector():
    base, path, at = toy()
    T = at(72.0)[:, None] + 0.01 * RNG.normal(size=(base.shape[0], 3))
    C = at(60.0)[:, None] + 0.01 * RNG.normal(size=(base.shape[0], 3))
    V1 = deviation_vectors(path, T, C)
    V2 = deviation_vectors(path, C, T)
    assert np.allclose(V1, -V2, atol=1e-10)


def test_clustering_collapses_pairs_to_units():
    base, path, at = toy()
    T = at(72.0)[:, None] + 0.05 * RNG.normal(size=(base.shape[0], 6))
    C = at(72.0)[:, None] + 0.05 * RNG.normal(size=(base.shape[0], 6))
    r = test_departure(path, T, C, cluster=["a", "a", "b", "b", "c", "c"])
    assert r.n_pairs == 6 and r.n_units == 3
    assert r.p_floor == pytest.approx(0.25)


def test_alignment_needs_two_units():
    V = RNG.normal(size=(10, 1))
    with pytest.raises(ValueError):
        alignment(V)


def test_decomposition_shares_sum_to_one_and_carry_their_null():
    base, path, at = toy()
    T = at(60.0)[:, None] + 0.01 * RNG.normal(size=(base.shape[0], 4))
    C = at(72.0)[:, None] + 0.01 * RNG.normal(size=(base.shape[0], 4))
    d = decompose(path, T, C)
    assert d["off_path_fraction"] + d["along_path_fraction"] == pytest.approx(1.0)
    assert d["expected_along_fraction"] == pytest.approx(d["k"] / d["d"])
    assert d["along_enrichment"] == pytest.approx(
        d["along_path_fraction"] / d["expected_along_fraction"])


def test_a_delay_is_mostly_along_the_path_and_a_departure_is_not():
    """The point of the dimensional null: corrected, the share separates the
    two cases that the raw off-path fraction cannot."""
    base, path, at = toy(n_genes=800)
    off = RNG.normal(size=base.shape[0])
    off -= off.mean()
    off /= np.linalg.norm(off)
    scale = np.linalg.norm(at(72.0) - at(24.0))
    Td, Tx, C = [], [], []
    for h in (24.0, 72.0, 120.0):
        for _ in range(3):
            c = at(h) + 0.01 * RNG.normal(size=base.shape[0])
            C.append(c)
            Td.append(at(h - 12.0) + 0.01 * RNG.normal(size=base.shape[0]))
            Tx.append(at(h) + 0.3 * scale * off
                      + 0.01 * RNG.normal(size=base.shape[0]))
    C = np.stack(C, axis=1)
    delay = decompose(path, np.stack(Td, axis=1), C)
    depart = decompose(path, np.stack(Tx, axis=1), C)
    assert delay["along_path_fraction"] > 0.5
    assert depart["along_path_fraction"] < 0.2
    assert delay["along_enrichment"] > 10 * depart["along_enrichment"]


def test_an_unperturbed_pair_sits_at_the_dimensional_null():
    base, path, at = toy(n_genes=800)
    T = at(72.0)[:, None] + 0.05 * RNG.normal(size=(base.shape[0], 8))
    C = at(72.0)[:, None] + 0.05 * RNG.normal(size=(base.shape[0], 8))
    d = decompose(path, T, C)
    assert d["along_enrichment"] < 12.0
