import numpy as np
import pandas as pd
import pytest

from nbc.metric import cindex
from nbc.models import (
    Preprocessor,
    RankBlend,
    RidgeCox,
    TwoHead,
    XGBCox,
    breslow_negative_log_likelihood,
    study_rank,
)


def _cox_sample(n=600, p=5, seed=0, censor_scale=900.0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    beta = np.array([0.8, -0.5, 0.3, 0.0, 0.0])[:p]
    risk = X @ beta
    event_time = rng.exponential(300.0 * np.exp(-risk))
    censor_time = rng.exponential(censor_scale, size=n)
    time = np.minimum(event_time, censor_time)
    event = (event_time <= censor_time).astype(int)
    frame = pd.DataFrame(X, columns=[f"x{i}" for i in range(p)])
    return frame, time, event, beta


def test_gradient_matches_finite_differences():
    X, time, event, _ = _cox_sample(n=200, p=4, seed=1)
    design = X.to_numpy()
    rng = np.random.default_rng(2)
    beta = rng.normal(scale=0.3, size=design.shape[1])
    _, analytic = breslow_negative_log_likelihood(beta, design, time, event, 0.1)
    step = 1e-6
    numeric = np.zeros_like(beta)
    for i in range(beta.size):
        up, down = beta.copy(), beta.copy()
        up[i] += step
        down[i] -= step
        loss_up, _ = breslow_negative_log_likelihood(up, design, time, event, 0.1)
        loss_down, _ = breslow_negative_log_likelihood(down, design, time, event, 0.1)
        numeric[i] = (loss_up - loss_down) / (2 * step)
    assert np.allclose(analytic, numeric, atol=1e-6), (analytic, numeric)


def test_gradient_handles_heavy_ties():
    # Day-resolution times produce many tied event times; Breslow must cope.
    rng = np.random.default_rng(3)
    n, p = 150, 3
    design = rng.normal(size=(n, p))
    time = rng.integers(100, 110, size=n).astype(float)
    event = rng.integers(0, 2, size=n)
    beta = rng.normal(scale=0.2, size=p)
    _, analytic = breslow_negative_log_likelihood(beta, design, time, event, 0.05)
    step = 1e-6
    for i in range(p):
        up, down = beta.copy(), beta.copy()
        up[i] += step
        down[i] -= step
        a, _ = breslow_negative_log_likelihood(up, design, time, event, 0.05)
        b, _ = breslow_negative_log_likelihood(down, design, time, event, 0.05)
        assert np.isclose(analytic[i], (a - b) / (2 * step), atol=1e-6)


def test_no_events_returns_penalty_only():
    design = np.ones((5, 2))
    beta = np.array([1.0, -2.0])
    loss, grad = breslow_negative_log_likelihood(beta, design, np.arange(5.0), np.zeros(5), 0.4)
    assert np.isclose(loss, 0.5 * 0.4 * (1 + 4))
    assert np.allclose(grad, 0.4 * beta)


def test_ridge_cox_recovers_coefficient_signs():
    X, time, event, beta = _cox_sample(n=3000, p=5, seed=4)
    model = RidgeCox(alpha=0.01).fit(X, time, event)
    fitted = model.coef_
    # the two strong effects must come out with the right sign and ordering
    assert fitted[0] > 0 and fitted[1] < 0
    assert abs(fitted[0]) > abs(fitted[2])
    assert abs(fitted[3]) < abs(fitted[0])


def test_ridge_cox_ranks_better_than_chance():
    X, time, event, _ = _cox_sample(n=1200, p=5, seed=5)
    split = 800
    model = RidgeCox(alpha=0.3).fit(X.iloc[:split], time[:split], event[:split])
    risk = model.predict(X.iloc[split:])
    assert cindex(time[split:], event[split:], risk) > 0.62


def test_stronger_penalty_shrinks_coefficients():
    X, time, event, _ = _cox_sample(n=800, p=5, seed=6)
    loose = RidgeCox(alpha=0.01).fit(X, time, event)
    tight = RidgeCox(alpha=10.0).fit(X, time, event)
    assert np.abs(tight.coef_).sum() < np.abs(loose.coef_).sum()


def test_preprocessor_imputes_and_rejects_mismatch():
    frame = pd.DataFrame({"a": [1.0, 2.0, np.nan, 4.0], "b": [np.nan] * 4})
    pre = Preprocessor().fit(frame)
    out = pre.transform(frame)
    assert np.isfinite(out).all()
    with pytest.raises(ValueError):
        pre.transform(frame.rename(columns={"a": "z"}))


def test_preprocessor_clips_outliers():
    frame = pd.DataFrame({"a": list(range(100)) + [1e9]})
    pre = Preprocessor(clip_quantile=0.01).fit(frame)
    assert pre.transform(frame).max() < 100


def test_predict_before_fit_raises():
    frame = pd.DataFrame({"a": [1.0, 2.0]})
    with pytest.raises(RuntimeError):
        RidgeCox().predict(frame)
    with pytest.raises(RuntimeError):
        XGBCox().predict(frame)


def test_xgb_cox_ranks_better_than_chance():
    X, time, event, _ = _cox_sample(n=1200, p=5, seed=7)
    split = 800
    model = XGBCox(rounds=120).fit(X.iloc[:split], time[:split], event[:split])
    risk = model.predict(X.iloc[split:])
    assert np.isfinite(risk).all()
    assert cindex(time[split:], event[split:], risk) > 0.60


def test_rank_blend_sits_between_or_above_members():
    X, time, event, _ = _cox_sample(n=1400, p=5, seed=8)
    split = 900
    members = [RidgeCox(alpha=0.3), XGBCox(rounds=120)]
    blend = RankBlend(members=members).fit(X.iloc[:split], time[:split], event[:split])
    scores = [
        cindex(time[split:], event[split:], m.predict(X.iloc[split:])) for m in members
    ]
    blended = cindex(time[split:], event[split:], blend.predict(X.iloc[split:]))
    assert blended >= min(scores) - 0.01


def test_rank_blend_weights_validated():
    X, time, event, _ = _cox_sample(n=200, p=3, seed=9)
    blend = RankBlend(members=[RidgeCox()], weights=[1.0, 2.0])
    blend.fit(X, time, event)
    with pytest.raises(ValueError):
        blend.predict(X)


def test_study_rank_is_within_study():
    risk = np.array([10.0, 20.0, 30.0, 1.0, 2.0, 3.0])
    study = np.array([1, 1, 1, 2, 2, 2])
    ranked = study_rank(risk, study)
    assert np.allclose(ranked[:3], [0.0, 0.5, 1.0])
    assert np.allclose(ranked[3:], [0.0, 0.5, 1.0])


def test_study_rank_single_member_stratum():
    ranked = study_rank(np.array([5.0, 1.0, 2.0]), np.array([1, 2, 2]))
    assert ranked[0] == 0.5


def test_two_head_routes_by_study_and_never_emits_nan():
    X, time, event, _ = _cox_sample(n=900, p=5, seed=10)
    split = 600
    head = TwoHead(registry=RidgeCox(alpha=0.3), trial=RidgeCox(alpha=3.0))
    head.fit(X.iloc[:split], time[:split], event[:split])

    held = X.iloc[split:]
    study = np.where(np.arange(len(held)) % 3 == 0, 1, 2)
    out = head.predict(held, study)
    assert np.isfinite(out).all()
    assert out.min() >= 0.0 and out.max() <= 1.0

    # an unexpected study code must still produce a finite prediction
    odd = np.full(len(held), 7)
    assert np.isfinite(head.predict(held, odd)).all()


def test_two_head_rejects_bad_studytype_length():
    X, time, event, _ = _cox_sample(n=300, p=3, seed=11)
    head = TwoHead(registry=RidgeCox(), trial=RidgeCox()).fit(X, time, event)
    with pytest.raises(ValueError):
        head.predict(X, np.array([2, 2]))
