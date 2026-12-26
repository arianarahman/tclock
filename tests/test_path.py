"""Tests of the reference path and of sample placement on it.

Author: Ariana Rahman
"""
import numpy as np
import pytest
from tclock import make_path, place, ReferencePath

SEED = 7


def toy(n_genes=400, times=(0, 24, 72, 168, 240), seed=SEED):
    """A smooth monotone-plus-transient trajectory, in log space."""
    rng = np.random.default_rng(seed)
    t = np.asarray(times, dtype=float)
    tn = (t - t.min()) / (t.max() - t.min())
    base = rng.normal(5, 2, size=n_genes)[:, None]
    up = rng.normal(0, 1, size=n_genes)[:, None] * tn[None, :]
    bump = rng.normal(0, 1, size=n_genes)[:, None] * np.exp(-((tn - 0.1) ** 2) / 0.01)[None, :]
    return base + 3 * up + 2 * bump, t


def test_path_shape_and_ends():
    ref, t = toy()
    p = make_path(ref, t, n_grid=401, n_genes=200)
    assert p.curve.shape == (401, 200)
    assert p.grid[0] == pytest.approx(t[0])
    assert p.grid[-1] == pytest.approx(t[-1])
    assert len(p.genes) == 200


def test_reference_samples_land_on_their_own_times():
    ref, t = toy()
    p = make_path(ref, t, n_genes=200)
    pos, res = place(p, ref)
    assert np.allclose(pos, t, atol=(t[-1] - t[0]) / 400 * 2)
    assert np.all(res < 1e-6), "a reference column must sit on its own path"


def test_scale_and_offset_invariance():
    ref, t = toy()
    p = make_path(ref, t, n_genes=200)
    x = ref[:, 2]
    base_pos, base_res = place(p, x)
    for factor, offset in [(3.0, 0.0), (0.2, 0.0), (1.0, 4.0), (2.5, -1.5)]:
        pos, res = place(p, x * factor + offset)
        assert pos == pytest.approx(base_pos)
        assert res == pytest.approx(base_res, abs=1e-9)


def test_interpolated_sample_lands_between_timepoints():
    ref, t = toy()
    p = make_path(ref, t, n_genes=200)
    mid = 0.5 * (ref[:, 1] + ref[:, 2])
    pos, _ = place(p, mid)
    assert t[1] < pos < t[2]


def test_orthogonal_change_raises_residual_without_moving_position():
    rng = np.random.default_rng(SEED)
    ref, t = toy()
    p = make_path(ref, t, n_genes=200)
    x = ref[:, 2].copy()
    on_pos, on_res = place(p, x)
    # a change in a direction the path does not travel in
    noise = rng.normal(0, 1, size=len(x))
    noise -= noise.mean()
    off = x + 0.5 * x.std() * noise
    off_pos, off_res = place(p, off)
    assert off_res > on_res + 0.05
    assert abs(off_pos - on_pos) < (t[-1] - t[0]) * 0.1


def test_preselected_matches_full_matrix():
    ref, t = toy()
    p = make_path(ref, t, n_genes=200)
    full = place(p, ref[:, 3])
    sub = place(p, ref[p.genes, 3], preselected=True)
    assert full[0] == pytest.approx(sub[0])
    assert full[1] == pytest.approx(sub[1])


def test_rejects_bad_input():
    ref, t = toy()
    with pytest.raises(ValueError):
        make_path(ref, t[:3])
    with pytest.raises(ValueError):
        make_path(ref[:, :2], t[:2])
    with pytest.raises(ValueError):
        make_path(ref, [0, 72, 24, 168, 240])
    p = make_path(ref, t, n_genes=200)
    with pytest.raises(ValueError):
        place(p, ref[p.genes, 3])  # preselected not declared
