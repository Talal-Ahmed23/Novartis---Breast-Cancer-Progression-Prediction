import numpy as np
import pytest

from nbc.metric import cindex, cindex_reference, domain_score, permissible_pairs


def test_hand_fixtures():
    # Two events and one censored. Permissible: (0,1), (0,2), (2,1) is not — 2 fails
    # later than 1 is censored, so only pairs where the earlier subject has an event.
    t = [120, 160, 210]
    e = [1, 0, 1]
    i, _ = permissible_pairs(t, e)
    assert i.size == 2
    assert cindex(t, e, [3, 2, 1]) == 1.0
    assert cindex(t, e, [1, 2, 3]) == 0.0
    assert cindex(t, e, [1, 1, 1]) == 0.5


def test_tied_times():
    # event vs censored on the same day is permissible, event ordered first
    assert cindex([120, 120], [1, 0], [2, 1]) == 1.0
    assert cindex([120, 120], [1, 0], [1, 2]) == 0.0
    # two events on the same day are excluded entirely
    assert np.isnan(cindex([120, 120], [1, 1], [2, 1]))


def test_no_permissible_pairs():
    assert np.isnan(cindex([100, 200], [0, 0], [1, 2]))


def test_rejects_non_finite_risk():
    with pytest.raises(ValueError):
        cindex([100, 200], [1, 0], [1, np.nan])
    with pytest.raises(ValueError):
        cindex([100, 200], [1, 0], [1, np.inf])


def test_shape_mismatch():
    with pytest.raises(ValueError):
        cindex([100, 200], [1, 0], [1, 2, 3])


def test_matches_brute_force_reference():
    rng = np.random.default_rng(99)
    for _ in range(400):
        n = int(rng.integers(3, 16))
        t = rng.integers(100, 105, size=n).astype(float)  # many ties on purpose
        e = rng.integers(0, 2, size=n)
        r = rng.integers(0, 4, size=n).astype(float)  # many tied risks on purpose
        fast, slow = cindex(t, e, r), cindex_reference(t, e, r)
        assert np.isclose(fast, slow, equal_nan=True), (t, e, r, fast, slow)


def test_monotone_transform_invariance():
    rng = np.random.default_rng(7)
    t = rng.integers(100, 2000, size=200).astype(float)
    e = rng.integers(0, 2, size=200)
    r = rng.normal(size=200)
    base = cindex(t, e, r)
    for f in (lambda x: 3 * x + 11, np.exp, lambda x: x**3):
        assert np.isclose(cindex(t, e, f(r)), base)


def test_domain_score_ignores_cross_study_shifts():
    # The metric must not care that one study's risks sit on a different scale.
    t = [120, 160, 210, 120, 160, 210]
    e = [1, 0, 1, 1, 0, 1]
    g = [1, 1, 1, 2, 2, 2]
    for offset in (0.0, 1e6, -1e6):
        r = [3, 2, 1, 1 + offset, 2 + offset, 3 + offset]
        # study 1 perfectly ordered, study 2 perfectly reversed -> mean 0.5
        assert domain_score(t, e, r, g) == 0.5


def test_domain_score_equals_mean_of_strata():
    rng = np.random.default_rng(3)
    n = 300
    t = rng.integers(100, 2000, size=n).astype(float)
    e = rng.integers(0, 2, size=n)
    r = rng.normal(size=n)
    g = rng.choice([1, 2], size=n)
    expected = np.mean([cindex(t[g == s], e[g == s], r[g == s]) for s in (1, 2)])
    assert np.isclose(domain_score(t, e, r, g), expected)


def test_domain_score_skips_absent_stratum():
    # registry-only validation fold: score should equal that stratum's C alone
    t = [120, 160, 210]
    e = [1, 0, 1]
    r = [3, 2, 1]
    g = [2, 2, 2]
    assert domain_score(t, e, r, g) == cindex(t, e, r)


def test_domain_score_raises_without_pairs():
    with pytest.raises(ValueError):
        domain_score([100, 200], [0, 0], [1, 2], [2, 2])
