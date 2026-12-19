"""End-to-end tests, including the shapes that only appear at rerun."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nbc import features as F
from nbc.data import load
from nbc.pipeline import Experiment, evaluate, fit_predict, main, registry_blend
from nbc.schema import ID, N_TEST_COLUMNS, N_TRAIN_COLUMNS
from nbc.submit import check_submission
from nbc.synth import write_dataset


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    write_dataset(root, n_train=500, n_test=160, trial_fraction=0.38, seed=0)
    return root


@pytest.fixture(scope="module")
def placeholder(tmp_path_factory):
    """Six test rows, as shipped for interactive development."""
    root = tmp_path_factory.mktemp("placeholder")
    write_dataset(root, n_train=400, n_test=6, trial_fraction=0.5, seed=5)
    return root


def test_schema_matches_data_page(dataset):
    train = load("train", dataset)
    test = load("test", dataset)
    assert train.base.shape[1] == N_TRAIN_COLUMNS
    assert test.base.shape[1] == N_TEST_COLUMNS
    assert set(train.base.columns) - set(test.base.columns) == {"PROGRESS", "PROGRESSDAY"}
    assert train.base["STUDYTYPE"].eq(2).all()
    assert train.base["PROGRESSDAY"].gt(99).all()


def test_train_and_test_features_align(dataset):
    train = load("train", dataset)
    test = load("test", dataset)
    for groups in [F.DEFAULT_GROUPS, F.GROUPS]:
        built_train = F.build(train, groups)
        built_test = F.build(test, groups)
        assert list(built_train.columns) == list(built_test.columns)
        keep = F.screen_columns(built_train)
        assert F.align(built_test, keep).shape == (len(test.base), len(keep))


def test_screening_drops_train_constant_columns(dataset):
    train = load("train", dataset)
    built = F.build(train, ("patient", "counts", "sparse"))
    keep = set(F.screen_columns(built))
    # THERAPY5 is all-zero in the registry and active for trial patients
    assert "THERAPY5" in built.columns
    assert "THERAPY5" not in keep


def test_no_trial_missing_column_reaches_the_features(dataset):
    train = load("train", dataset)
    built = F.build(train, F.GROUPS)
    assert not [c for c in built.columns if "QRSINTERV" in c or "PRINTERV" in c]


def test_align_fills_absent_columns(dataset):
    test = load("test", dataset)
    built = F.build(test, F.DEFAULT_GROUPS)
    aligned = F.align(built, list(built.columns) + ["A_COLUMN_THAT_DOES_NOT_EXIST"])
    assert aligned["A_COLUMN_THAT_DOES_NOT_EXIST"].isna().all()


def test_fit_predict_on_full_test(dataset):
    train = load("train", dataset)
    test = load("test", dataset)
    submission = fit_predict(train, test)
    check_submission(submission, test.base[ID])
    assert len(submission) == len(test.base)


def test_fit_predict_on_six_placeholder_rows(placeholder):
    """The published placeholder is 6 rows; a pipeline must not assume more."""
    train = load("train", placeholder)
    test = load("test", placeholder)
    assert len(test.base) == 6
    submission = fit_predict(train, test)
    check_submission(submission, test.base[ID])


def test_main_writes_a_valid_file(dataset, tmp_path):
    out = main(dataset, tmp_path / "submission.csv")
    frame = pd.read_csv(out, dtype={ID: "string"})
    test = load("test", dataset)
    check_submission(frame, test.base[ID])


def test_predictions_are_ranked_within_each_study(dataset):
    train = load("train", dataset)
    test = load("test", dataset)
    submission = fit_predict(train, test)
    merged = submission.merge(test.base[[ID, "STUDYTYPE"]], on=ID)
    for _, group in merged.groupby("STUDYTYPE"):
        if len(group) > 1:
            assert np.isclose(group["prediction"].min(), 0.0)
            assert np.isclose(group["prediction"].max(), 1.0)


def test_single_study_test_set_still_works(dataset):
    """A test split containing only registry patients must not fall over."""
    train = load("train", dataset)
    test = load("test", dataset)
    registry_only = test.subset(test.base.loc[test.base.STUDYTYPE == 2, ID])
    submission = fit_predict(train, registry_only)
    check_submission(submission, registry_only.base[ID])


def test_evaluate_recovers_signal_and_compares(dataset):
    train = load("train", dataset)
    experiments = [
        Experiment("patient", ("patient",), registry_blend),
        Experiment("patient+prior+vitals", F.DEFAULT_GROUPS, registry_blend),
    ]
    table, results = evaluate(train, experiments, n_splits=4, n_repeats=2, shift="trial_like")

    assert set(table.index) == {"patient", "patient+prior+vitals"}
    # planted signal must be found: well clear of chance
    assert table["c_index"].max() > 0.60
    assert table["c_index"].min() > 0.50
    # the shift test must run and report a cost column
    assert "c_trial_like" in table.columns
    assert table["c_trial_like"].notna().all()
    assert all(len(r.folds) == 8 for r in results.values())


def test_shift_test_neutralises_visit_counts(dataset):
    """A schedule-only model should lose its edge once the schedule is frozen."""
    from nbc.cv import run_cv
    from nbc.models import RidgeCox
    from nbc.shift import make_transform

    train = load("train", dataset)
    built = F.build(train, ("schedule",))
    matrix = built[F.screen_columns(built)]
    time = train.base["PROGRESSDAY"].to_numpy(float)
    event = train.base["PROGRESS"].to_numpy(int)

    plain = run_cv(lambda: RidgeCox(alpha=0.3), matrix, time, event, n_splits=4, n_repeats=2)
    frozen = run_cv(
        lambda: RidgeCox(alpha=0.3),
        matrix,
        time,
        event,
        n_splits=4,
        n_repeats=2,
        transform=make_transform("trial_like"),
    )
    # With every schedule column constant the model can no longer separate anyone.
    assert abs(frozen.mean - 0.5) < 0.02
    assert abs(frozen.mean - 0.5) <= abs(plain.mean - 0.5) + 1e-9
