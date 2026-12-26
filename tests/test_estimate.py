"""Tests of the paired estimator, its intervals and its permutation tests.

Author: Ariana Rahman
"""
import numpy as np
import pytest
from tclock import estimate, signflip_p, bootstrap_ci, paired_shift


def test_signflip_floor():
    for n, expected in [(6, 2 / 64), (10, 2 / 1024), (4, 2 / 16)]:
        _, floor, exact = signflip_p(np.arange(1.0, n + 1))
        assert floor == pytest.approx(expected)
        assert exact


def test_all_pairs_same_direction_hits_the_floor():
    d = np.array([-12.0, -11.0, -13.0, -12.5, -11.5, -12.2])
    p, floor, _ = signflip_p(d)
    assert p == pytest.approx(floor)


def test_null_differences_are_not_significant():
    rng = np.random.default_rng(11)
    for _ in range(5):
        d = rng.normal(0, 1, size=8)
        p, _, _ = signflip_p(d)
        assert p > 0.05 or abs(d.mean()) > 0.8


def test_large_n_falls_back_to_sampling():
    rng = np.random.default_rng(3)
    d = rng.normal(-2, 1, size=30)
    p, floor, exact = signflip_p(d, n_resample=5000)
    assert not exact
    assert p < 0.01
    assert floor < 1e-8


def test_bootstrap_is_reproducible_and_brackets_the_mean():
    d = np.array([-12.0, -11.0, -13.0, -12.5, -11.5, -12.2])
    lo1, hi1 = bootstrap_ci(d)
    lo2, hi2 = bootstrap_ci(d)
    assert (lo1, hi1) == (lo2, hi2)
    assert lo1 < d.mean() < hi1
    assert bootstrap_ci(d, level=0.99)[0] < lo1


def test_estimate_reports_everything():
    treated = np.array([60.0, 62.0, 58.0])
    control = np.array([72.0, 73.0, 70.0])
    r = estimate(treated, control)
    assert r.shift == pytest.approx(paired_shift(treated, control))
    assert r.shift < 0
    assert r.n_pairs == 3 and r.same_direction == 3
    assert r.p_value == pytest.approx(r.p_floor)
    assert r.ci_low < r.shift < r.ci_high
    assert "CI" in str(r)


def test_mismatched_pairs_rejected():
    with pytest.raises(ValueError):
        estimate(np.zeros(3), np.zeros(4))


# ----------------------------------------------------------- interval methods

def test_interval_methods_are_ordered_by_width():
    d = np.array([-12.0, -11.0, -13.0, -12.5, -11.5, -12.2])
    from tclock import bootstrap_ci as pct, bca_ci, t_ci, permutation_ci
    widths = {}
    for name, fn in (("percentile", pct), ("bca", bca_ci), ("t", t_ci),
                     ("permutation", permutation_ci)):
        lo, hi = fn(d)
        assert lo < d.mean() < hi
        widths[name] = hi - lo
    # the percentile bootstrap is the narrowest and the one that undercovers
    assert widths["percentile"] < widths["t"] < widths["permutation"]


def test_t_interval_matches_scipy():
    from scipy import stats
    from tclock import t_ci
    rng = np.random.default_rng(4)
    d = rng.normal(-8, 3, size=7)
    lo, hi = t_ci(d)
    ref = stats.t.interval(0.95, len(d) - 1, loc=d.mean(),
                           scale=stats.sem(d))
    assert lo == pytest.approx(ref[0])
    assert hi == pytest.approx(ref[1])


def test_permutation_interval_agrees_with_the_test_it_inverts():
    """A value just inside the interval is not rejected; just outside, it is."""
    from tclock import permutation_ci, signflip_p
    d = np.array([-12.0, -11.0, -13.0, -12.5, -11.5, -12.2])
    lo, hi = permutation_ci(d, tol=1e-5)
    eps = 0.01
    for inside in (lo + eps, hi - eps, d.mean()):
        assert signflip_p(d - inside)[0] >= 0.05
    for outside in (lo - eps, hi + eps):
        assert signflip_p(d - outside)[0] < 0.05


def test_permutation_interval_is_infinite_below_six_pairs():
    from tclock import permutation_ci
    d = np.array([-12.0, -11.0, -13.0, -12.5, -11.5])
    lo, hi = permutation_ci(d)
    assert lo == -np.inf and hi == np.inf
    lo6, hi6 = permutation_ci(np.append(d, -12.2))
    assert np.isfinite(lo6) and np.isfinite(hi6)


def test_estimate_defaults_to_the_t_interval_and_accepts_the_others():
    treated = np.array([60.0, 62.0, 58.0, 61.0, 59.0, 60.5])
    control = np.array([72.0, 73.0, 70.0, 71.0, 71.5, 72.5])
    r = estimate(treated, control)
    assert r.ci_method == "t"
    assert "t CI" in str(r)
    for m in ("percentile", "bca", "permutation"):
        assert estimate(treated, control, ci_method=m).ci_method == m
    with pytest.raises(ValueError):
        estimate(treated, control, ci_method="nope")


# ------------------------------------------------------------ clustered pairs

def test_clustering_collapses_pairs_to_units():
    rng = np.random.default_rng(2)
    donors = np.repeat([0, 1, 2], 5)
    d = np.concatenate([rng.normal(m, 1.0, 5) for m in (-13.0, -11.0, -12.0)])
    flat = estimate(d, np.zeros(15))
    clus = estimate(d, np.zeros(15), cluster=donors)
    assert flat.n_units == flat.n_pairs == 15
    assert clus.n_units == 3 and clus.n_pairs == 15
    # same point estimate, much weaker claim
    assert clus.shift == pytest.approx(flat.shift, abs=1e-9)
    assert clus.p_value > flat.p_value
    assert clus.p_floor == pytest.approx(0.25)
    assert (clus.ci_high - clus.ci_low) > 3 * (flat.ci_high - flat.ci_low)
    assert "in 3 units" in str(clus)


def test_cluster_label_count_is_checked():
    with pytest.raises(ValueError, match="one label per pair"):
        estimate(np.zeros(6), np.zeros(6), cluster=[0, 0, 1])


def test_clustering_is_a_no_op_when_every_pair_is_its_own_unit():
    d = np.array([-12.0, -11.0, -13.0, -12.5, -11.5, -12.2])
    a = estimate(d, np.zeros(6))
    b = estimate(d, np.zeros(6), cluster=np.arange(6))
    assert b.shift == pytest.approx(a.shift)
    assert b.p_value == pytest.approx(a.p_value)
    assert b.ci_low == pytest.approx(a.ci_low)
