"""Tests of the pooled-screen calibration.

Author: Ariana Rahman
"""
import numpy as np
import pytest
from tclock import make_path, place, PooledCalibration
from tclock.estimate import DEFAULT_SEED


def toy_reference(n_genes=300, seed=5):
    rng = np.random.default_rng(seed)
    t = np.array([0.0, 6.0, 24.0, 48.0])
    tn = (t - t.min()) / np.ptp(t)
    base = rng.normal(5, 1.5, size=n_genes)[:, None]
    return base + 4 * rng.normal(0, 1, size=n_genes)[:, None] * tn[None, :], t


def toy_cells(profile, n_cells, seed=5):
    """Poisson cells around one profile, as a pooled screen gives them."""
    rng = np.random.default_rng(seed)
    rate = np.exp(profile)
    rate = rate / rate.sum() * 3000.0
    return rng.poisson(rate[:, None] * np.ones(n_cells)[None, :])


def test_gene_centring_is_optional_and_changes_the_answer():
    ref, t = toy_reference()
    free = make_path(ref, t, n_genes=150, center_genes=False)
    centred = make_path(ref, t, n_genes=150, center_genes=True)
    assert free.center_genes is False and centred.center_genes is True
    x = ref[:, 1] * 2.0 + 1.0
    # scale-free variant is unchanged by the rescaling, the other is not
    assert place(free, x)[0] == pytest.approx(place(free, ref[:, 1])[0])
    assert place(centred, x)[0] != pytest.approx(place(centred, ref[:, 1])[0])


def test_calibration_removes_the_cell_count_trend():
    ref, t = toy_reference()
    path = make_path(ref, t, n_genes=150, center_genes=True)
    cells = toy_cells(ref[:, 1], 600)
    logged = np.log1p(cells)

    def place_fn(profile):
        return place(path, np.log1p(profile))[0]

    cal = PooledCalibration.from_controls(
        logged, place_fn, sizes=[10, 25, 60, 150], n_per_size=25,
        seed=DEFAULT_SEED)
    assert cal.n_groups == 100

    rng = np.random.default_rng(99)
    z_small, z_big = [], []
    for _ in range(25):
        s = rng.choice(logged.shape[1], 12, replace=False)
        b = rng.choice(logged.shape[1], 150, replace=False)
        z_small.append(cal.z(place_fn(np.expm1(logged[:, s]).sum(1)), 12))
        z_big.append(cal.z(place_fn(np.expm1(logged[:, b]).sum(1)), 150))
    # control groups of either size should score near zero after calibration
    assert abs(np.mean(z_small)) < 2.5
    assert abs(np.mean(z_big)) < 2.5


def test_calibration_refuses_too_few_groups():
    ref, t = toy_reference()
    path = make_path(ref, t, n_genes=150, center_genes=True)
    cells = np.log1p(toy_cells(ref[:, 1], 100))
    with pytest.raises(ValueError, match="calibrate"):
        PooledCalibration.from_controls(
            cells, lambda p: place(path, np.log1p(p))[0],
            sizes=[10], n_per_size=3)
