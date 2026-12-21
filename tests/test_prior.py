"""Tests for the literature-prior risk score."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nbc.data import Data
from nbc.metric import cindex
from nbc.prior import LITERATURE_LOG_HAZARDS, LiteraturePrior, _resolve
from nbc.schema import ID
from nbc.synth import make_split


def _frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _toy(n: int = 8) -> Data:
    ids = [f"P{i:03d}" for i in range(n)]
    base = pd.DataFrame(
        {
            ID: ids,
            # RECSTATUS1 near-always positive (ER), RECSTATUS2 mixed (PgR),
            # RECSTATUS3 always negative (HER2).
            "RECSTATUS1": [1] * n,
            "RECSTATUS2": [1, 0, 1, 1, 0, 1, 1, 1][:n],
            "RECSTATUS3": [0] * n,
            "METALOC1": [1, 1, 1, 1, 1, 1, 1, 0][:n],  # commonest -> bone
            "METALOC2": [0, 1, 0, 1, 0, 0, 1, 0][:n],
            "METALOC3": [0, 0, 0, 0, 0, 0, 0, 1][:n],  # rarest -> brain
            "HISTGRAD": [1, 3, 2, 99, 3, 1, 2, 4][:n],
            "STUDYTYPE": [2] * n,
        }
    )
    ecog = _frame(
        [{ID: pid, "ECOGDAY": day, "ECOG": val} for pid, day, val in
         [("P000", 1, 0), ("P000", 60, 2), ("P001", 1, 1), ("P002", 1, 0)]]
    )
    med = _frame([{ID: "P001", "PTMEDSTARTDAY": -400, "PTMEDENDDAY": -200}])
    return Data(base=base, tables={"ECOG": ecog, "PriorMED": med})


def test_coefficients_are_the_published_log_hazard_ratios():
    expected = {
        "PGR_NEGATIVE": 1.442,
        "ECOG_1_2": 1.606,
        "GRADE_3": 1.752,
        "GRADE_UNKNOWN": 1.614,
        "BONE_AND_VISCERAL": 1.470,
        "NO_PRIOR_ADVANCED_THERAPY": 0.669,
    }
    assert set(LITERATURE_LOG_HAZARDS) == set(expected)
    for name, hazard_ratio in expected.items():
        assert LITERATURE_LOG_HAZARDS[name] == pytest.approx(np.log(hazard_ratio))
    # The only protective factor is the absence of prior therapy.
    negative = [k for k, v in LITERATURE_LOG_HAZARDS.items() if v < 0]
    assert negative == ["NO_PRIOR_ADVANCED_THERAPY"]


def test_resolution_picks_the_variable_receptor_and_the_extreme_sites():
    resolution = _resolve(_toy().base)
    assert resolution.pgr == "RECSTATUS2"
    assert resolution.bone == "METALOC1"
    assert resolution.brain == "METALOC3"
    assert resolution.visceral == ["METALOC2"]


def test_fit_never_reads_the_outcome():
    data = _toy()
    scored = LiteraturePrior().fit(data).predict(data)
    # Adding outcome columns after the fact must not change anything, which it cannot
    # if the outcome was never consulted.
    with_outcome = Data(
        base=data.base.assign(
            PROGRESS=np.arange(len(data.base)) % 2,
            PROGRESSDAY=np.arange(len(data.base)) * 37 + 120,
        ),
        tables=data.tables,
    )
    again = LiteraturePrior().fit(with_outcome).predict(with_outcome)
    assert np.allclose(scored, again)


def test_terms_match_hand_computed_values():
    data = _toy()
    model = LiteraturePrior(standardise=False).fit(data)
    terms = model.contributions(data)

    # P001: PgR negative, baseline ECOG 1, grade 3, bone plus another site, has prior
    # medication so the protective term is off.
    row = terms.loc[1]
    assert row["PGR_NEGATIVE"] == pytest.approx(np.log(1.442))
    assert row["ECOG_1_2"] == pytest.approx(np.log(1.606))
    assert row["GRADE_3"] == pytest.approx(np.log(1.752))
    assert row["BONE_AND_VISCERAL"] == pytest.approx(np.log(1.470))
    assert row["NO_PRIOR_ADVANCED_THERAPY"] == 0.0

    # P000: baseline ECOG is 0 even though a later visit records 2, and there is no
    # prior therapy of any kind.
    first = terms.loc[0]
    assert first["ECOG_1_2"] == 0.0
    assert first["NO_PRIOR_ADVANCED_THERAPY"] == pytest.approx(np.log(0.669))

    # HISTGRAD 99 is unknown, not grade 3.
    unknown = terms.loc[3]
    assert unknown["GRADE_UNKNOWN"] == pytest.approx(np.log(1.614))
    assert unknown["GRADE_3"] == 0.0


def test_grade_four_counts_as_high_grade_not_unknown():
    terms = LiteraturePrior(standardise=False).fit(_toy()).contributions(_toy())
    assert terms.loc[7, "GRADE_3"] == pytest.approx(np.log(1.752))
    assert terms.loc[7, "GRADE_UNKNOWN"] == 0.0


def test_missing_receptor_is_treated_as_positive():
    data = _toy()
    data.base.loc[0, "RECSTATUS2"] = np.nan
    terms = LiteraturePrior(standardise=False).fit(data).contributions(data)
    assert terms.loc[0, "PGR_NEGATIVE"] == 0.0


def test_absent_columns_degrade_to_zero_rather_than_crashing():
    data = _toy()
    stripped = Data(
        base=data.base.drop(
            columns=[
                "HISTGRAD",
                "METALOC1",
                "METALOC2",
                "METALOC3",
                "RECSTATUS1",
                "RECSTATUS2",
                "RECSTATUS3",
            ]
        ),
        tables={},
    )
    model = LiteraturePrior(standardise=False).fit(stripped)
    scored = model.predict(stripped)
    # Only the no-prior-therapy term survives, and with no tables nobody has prior
    # therapy recorded, so every patient gets the same protective value.
    assert np.allclose(scored, np.log(0.669))


def test_predict_before_fit_is_an_error():
    with pytest.raises(RuntimeError):
        LiteraturePrior().predict(_toy())


def test_standardisation_preserves_ranking():
    data = _toy()
    raw = LiteraturePrior(standardise=False).fit(data).predict(data)
    scaled = LiteraturePrior(standardise=True).fit(data).predict(data)
    assert np.allclose(np.argsort(raw), np.argsort(scaled))
    assert abs(float(np.mean(scaled))) < 1e-9


def test_resolution_is_frozen_at_fit_and_reused_on_new_data():
    train = _toy()
    model = LiteraturePrior().fit(train)
    # A test split where a different receptor column happens to look variable must
    # still be scored with the column chosen on train.
    shifted = Data(
        base=train.base.assign(RECSTATUS1=[1, 0, 0, 1, 0, 1, 0, 1][: len(train.base)]),
        tables=train.tables,
    )
    assert model.resolution_ is not None
    assert model.resolution_.pgr == "RECSTATUS2"
    model.predict(shifted)  # must not re-resolve or raise
    assert model.resolution_.pgr == "RECSTATUS2"


def test_score_separates_risk_on_synthetic_data():
    """A sanity floor, not a performance claim.

    The synthetic generator plants its own coefficients, which are not the published
    ones, so this only checks the score is oriented the right way and beats a coin
    flip. It says nothing about real-data performance.
    """
    base, tables = make_split(600, seed=7)
    train = Data(base=base, tables=tables)
    model = LiteraturePrior().fit(train)
    scored = model.predict(train)
    score = cindex(
        train.base["PROGRESSDAY"].to_numpy(float),
        train.base["PROGRESS"].to_numpy(int),
        scored,
    )
    assert score > 0.5


# --- blending the prior into the trial stratum ------------------------------------


def test_blend_leaves_registry_predictions_untouched():
    from nbc.pipeline import apply_trial_prior

    prediction = np.array([5.0, 1.0, 3.0, 9.0, 2.0, 7.0])
    studytype = np.array([2, 2, 2, 1, 1, 1])
    prior = np.array([0.0, 0.0, 0.0, -1.0, 1.0, 0.0])
    out = apply_trial_prior(prediction, studytype, prior, weight=0.5)
    registry = studytype == 2
    assert np.allclose(out[registry], prediction[registry])
    assert not np.allclose(out[~registry], prediction[~registry])


def test_blend_can_reorder_the_trial_stratum():
    from nbc.pipeline import apply_trial_prior

    # The fitted head ranks these trial patients 9 > 7 > 2; the prior ranks them the
    # other way round. At full weight the prior wins outright.
    prediction = np.array([9.0, 7.0, 2.0])
    studytype = np.array([1, 1, 1])
    prior = np.array([0.0, 1.0, 2.0])
    out = apply_trial_prior(prediction, studytype, prior, weight=1.0)
    assert list(np.argsort(out)) == [0, 1, 2]


def test_blend_at_zero_weight_is_a_no_op():
    from nbc.pipeline import apply_trial_prior

    prediction = np.array([5.0, 1.0, 3.0])
    studytype = np.array([1, 1, 2])
    out = apply_trial_prior(prediction, studytype, np.array([1.0, 2.0, 3.0]), weight=0.0)
    assert np.allclose(out, prediction)


def test_blend_rejects_bad_weights_and_mismatched_lengths():
    from nbc.pipeline import apply_trial_prior

    with pytest.raises(ValueError):
        apply_trial_prior(np.zeros(3), np.ones(3), np.zeros(3), weight=1.5)
    with pytest.raises(ValueError):
        apply_trial_prior(np.zeros(3), np.ones(3), np.zeros(3), weight=-0.1)
    with pytest.raises(ValueError):
        apply_trial_prior(np.zeros(3), np.ones(2), np.zeros(3), weight=0.5)


def test_blend_is_a_no_op_when_no_trial_patients_are_present():
    from nbc.pipeline import apply_trial_prior

    prediction = np.array([5.0, 1.0, 3.0])
    out = apply_trial_prior(prediction, np.array([2, 2, 2]), np.array([1.0, 2.0, 3.0]))
    assert np.allclose(out, prediction)


def test_fit_predict_changes_only_trial_rows_when_the_prior_is_switched_on():
    from nbc.data import check_landmark
    from nbc.pipeline import fit_predict

    train_base, train_tables = make_split(300, seed=11)
    test_base, test_tables = make_split(
        200, seed=12, trial_fraction=0.5, with_targets=False
    )
    train = Data(base=train_base, tables=train_tables)
    test = Data(base=test_base, tables=test_tables)
    check_landmark(train)

    off = fit_predict(train, test, prior_weight=0.0)
    on = fit_predict(train, test, prior_weight=0.25)
    assert list(off[ID]) == list(on[ID])

    trial = test_base["STUDYTYPE"].to_numpy() == 1
    assert np.allclose(off.loc[~trial, "prediction"], on.loc[~trial, "prediction"])
    assert not np.allclose(off.loc[trial, "prediction"], on.loc[trial, "prediction"])


# --- submission variants ------------------------------------------------------------


def test_every_variant_leaves_the_registry_stratum_identical():
    """The probe design depends on this and nothing else.

    Diagnostics are excluded on purpose: ``measure-trial`` and ``measure-registry``
    silence a stratum, which is the one thing this invariant forbids. They are listed
    in DIAGNOSTIC_VARIANTS and tested separately below.

    Two submissions differ only in their trial predictions, so the change in public
    score is exactly half the change in trial C. If a variant perturbed registry rows,
    that reading would be contaminated and the whole ladder would be meaningless.
    """
    from nbc import features as FEAT
    from nbc.pipeline import MODEL_VARIANTS, fit_predict, make_head, variant_prior_weight

    train_base, train_tables = make_split(300, seed=21)
    test_base, test_tables = make_split(
        200, seed=22, trial_fraction=0.5, with_targets=False
    )
    train = Data(base=train_base, tables=train_tables)
    test = Data(base=test_base, tables=test_tables)

    predictions = {
        name: fit_predict(
            train,
            test,
            groups=FEAT.DEFAULT_GROUPS,
            head=make_head(name),
            prior_weight=variant_prior_weight(name),
        )["prediction"].to_numpy()
        for name in MODEL_VARIANTS
    }
    registry = test_base["STUDYTYPE"].to_numpy() == 2
    reference = predictions["baseline"][registry]
    for name, values in predictions.items():
        assert np.allclose(values[registry], reference), f"{name} moved registry rows"

    # And at a realistic trial size the variants must actually differ somewhere, or
    # the ladder would measure nothing.
    trial = ~registry
    assert not np.allclose(predictions["baseline"][trial], predictions["prior-only"][trial])


def test_unknown_variant_is_rejected():
    from nbc.pipeline import make_head, variant_prior_weight

    for call in (make_head, variant_prior_weight):
        with pytest.raises(ValueError):
            call("no-such-variant")


def test_flatten_stratum_silences_one_half_and_leaves_the_other_alone():
    from nbc.pipeline import flatten_stratum

    prediction = np.array([0.1, 0.9, 0.3, 0.7, 0.2])
    studytype = np.array([1, 1, 2, 2, 2])

    trial_measured = flatten_stratum(prediction, studytype, "registry")
    assert np.allclose(trial_measured[studytype == 2], 0.5)
    assert np.allclose(trial_measured[studytype == 1], [0.1, 0.9])

    registry_measured = flatten_stratum(prediction, studytype, "trial")
    assert np.allclose(registry_measured[studytype == 1], 0.5)
    assert np.allclose(registry_measured[studytype == 2], [0.3, 0.7, 0.2])

    # and it must not write through to the caller's array
    assert np.allclose(prediction, [0.1, 0.9, 0.3, 0.7, 0.2])

    with pytest.raises(ValueError):
        flatten_stratum(prediction, studytype, "neither")


def test_a_flattened_stratum_scores_exactly_one_half():
    """The whole measurement rests on this identity, so it is tested, not assumed.

    With one stratum constant the domain score must equal 0.5 * C(other) + 0.25,
    which is what lets us read a stratum's C straight off the public leaderboard.
    """
    from nbc.metric import cindex, domain_score
    from nbc.pipeline import flatten_stratum

    rng = np.random.default_rng(0)
    n = 400
    studytype = np.where(np.arange(n) < 150, 1, 2)
    time = rng.uniform(100, 1500, size=n)
    event = rng.integers(0, 2, size=n)
    risk = rng.normal(size=n)

    for which, kept in (("registry", 1), ("trial", 2)):
        flattened = flatten_stratum(risk, studytype, which)
        mask = studytype == kept
        expected = 0.5 * cindex(time[mask], event[mask], risk[mask]) + 0.25
        assert domain_score(time, event, flattened, studytype) == pytest.approx(expected)


def test_the_diagnostic_variants_produce_a_submission_the_checker_accepts():
    from nbc import features as FEAT
    from nbc.pipeline import (
        DIAGNOSTIC_VARIANTS,
        fit_predict,
        make_head,
        variant_flatten,
        variant_prior_weight,
    )
    from nbc.schema import ID
    from nbc.submit import check_submission

    train_base, train_tables = make_split(300, seed=21)
    test_base, test_tables = make_split(200, seed=22, trial_fraction=0.5, with_targets=False)
    train = Data(base=train_base, tables=train_tables)
    test = Data(base=test_base, tables=test_tables)
    studytype = test_base["STUDYTYPE"].to_numpy()

    for name in sorted(DIAGNOSTIC_VARIANTS):
        frame = fit_predict(
            train,
            test,
            groups=FEAT.DEFAULT_GROUPS,
            head=make_head(name),
            prior_weight=variant_prior_weight(name),
            flatten=variant_flatten(name),
        )
        check_submission(frame, test_base[ID])
        values = frame["prediction"].to_numpy()
        silenced = studytype == (1 if variant_flatten(name) == "trial" else 2)
        assert np.unique(values[silenced]).size == 1, f"{name} left the silenced half varying"
        assert np.unique(values[~silenced]).size > 1, f"{name} flattened the half it measures"
