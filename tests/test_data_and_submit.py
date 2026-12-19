import numpy as np
import pandas as pd
import pytest

from nbc.data import load
from nbc.schema import ID
from nbc.submit import check_submission, write_submission
from nbc.synth import write_dataset


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    write_dataset(root, n_train=200, n_test=60, seed=1)
    return root


def test_load_reads_every_long_table(dataset):
    train = load("train", dataset)
    assert set(train.tables) == {
        "VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR",
    }
    for table in train.tables.values():
        assert ID in table.columns


def test_load_tolerates_a_missing_long_table(dataset, tmp_path):
    import shutil

    root = tmp_path / "partial"
    shutil.copytree(dataset, root)
    (root / "train" / "ECG.csv").unlink()
    train = load("train", root)
    assert train.tables["ECG"].empty


def test_load_rejects_a_day_past_the_landmark(dataset, tmp_path):
    import shutil

    root = tmp_path / "broken"
    shutil.copytree(dataset, root)
    ecog = pd.read_csv(root / "train" / "ECOG.csv")
    ecog.loc[0, "ECOGDAY"] = 400
    ecog.to_csv(root / "train" / "ECOG.csv", index=False)
    with pytest.raises(ValueError, match="landmark"):
        load("train", root)


def test_load_rejects_unknown_ids(dataset, tmp_path):
    import shutil

    root = tmp_path / "orphan"
    shutil.copytree(dataset, root)
    ecog = pd.read_csv(root / "train" / "ECOG.csv")
    ecog.loc[0, ID] = "ffffffffffffffff"
    ecog.to_csv(root / "train" / "ECOG.csv", index=False)
    with pytest.raises(ValueError, match="unknown ids"):
        load("train", root)


def test_subset_filters_every_table(dataset):
    train = load("train", dataset)
    keep = train.base[ID].iloc[:20]
    small = train.subset(keep)
    assert len(small.base) == 20
    for table in small.tables.values():
        if not table.empty:
            assert table[ID].isin(keep).all()


def test_missing_data_root_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load("train", tmp_path / "nothing-here")


def test_check_submission_accepts_a_good_frame():
    frame = pd.DataFrame({ID: pd.Series(["a", "b", "c"], dtype="string"), "prediction": [0.1, 0.5, 0.9]})
    assert check_submission(frame, ["a", "b", "c"]) is frame


def test_check_submission_rejects_each_failure_mode():
    good_ids = ["a", "b", "c"]

    def frame(ids, values):
        return pd.DataFrame({ID: pd.Series(ids, dtype="string"), "prediction": values})

    with pytest.raises(ValueError, match="duplicate"):
        check_submission(frame(["a", "a", "c"], [0.1, 0.2, 0.3]), good_ids)
    with pytest.raises(ValueError, match="expected 3 rows"):
        check_submission(frame(["a", "b"], [0.1, 0.2]), good_ids)
    with pytest.raises(ValueError, match="NaN or inf"):
        check_submission(frame(good_ids, [0.1, np.nan, 0.3]), good_ids)
    with pytest.raises(ValueError, match="NaN or inf"):
        check_submission(frame(good_ids, [0.1, np.inf, 0.3]), good_ids)
    with pytest.raises(ValueError, match="identical"):
        check_submission(frame(good_ids, [0.0, 0.0, 0.0]), good_ids)
    # Substituting an id makes one expected id missing and one extra; the missing one
    # is reported first because that is the more actionable message.
    with pytest.raises(ValueError, match="missing from the submission"):
        check_submission(frame(["a", "b", "z"], [0.1, 0.2, 0.3]), good_ids)
    with pytest.raises(ValueError, match="not in test.csv"):
        check_submission(frame(["a", "b", "c", "z"], [0.1, 0.2, 0.3, 0.4]), good_ids + ["c"])
    with pytest.raises(ValueError, match="columns must be"):
        check_submission(
            pd.DataFrame({ID: pd.Series(good_ids, dtype="string"), "risk": [0.1, 0.2, 0.3]}), good_ids
        )


def test_write_submission_round_trip(tmp_path):
    path = write_submission(["a", "b"], [0.25, 0.75], tmp_path / "sub" / "submission.csv")
    frame = pd.read_csv(path, dtype={ID: "string"})
    assert list(frame.columns) == [ID, "prediction"]
    assert frame["prediction"].tolist() == [0.25, 0.75]
