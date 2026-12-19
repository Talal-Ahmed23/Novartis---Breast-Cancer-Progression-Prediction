"""Building and checking submission.csv.

The submission format rejects NaN, inf, missing ids and duplicate ids, and those
failures only surface at rerun when the 6 placeholder rows become ~920 real ones.
`check_submission` is therefore called on every write, not just on request.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from nbc.schema import ID

__all__ = ["check_submission", "write_submission"]


def check_submission(submission: pd.DataFrame, expected_ids) -> pd.DataFrame:
    """Raise unless the frame is a valid submission for exactly `expected_ids`."""
    if list(submission.columns) != [ID, "prediction"]:
        raise ValueError(f"columns must be ['{ID}', 'prediction'], got {list(submission.columns)}")

    expected = pd.Index(pd.Series(expected_ids, dtype="string"))
    actual = pd.Index(submission[ID].astype("string"))

    if not actual.is_unique:
        duplicates = actual[actual.duplicated()].unique().tolist()
        raise ValueError(f"duplicate ids: {duplicates[:5]}")
    if len(actual) != len(expected):
        raise ValueError(f"expected {len(expected)} rows, got {len(actual)}")

    missing = expected.difference(actual)
    if len(missing):
        raise ValueError(f"{len(missing)} ids missing from the submission, e.g. {missing[:3].tolist()}")
    extra = actual.difference(expected)
    if len(extra):
        raise ValueError(f"{len(extra)} ids not in test.csv, e.g. {extra[:3].tolist()}")

    values = submission["prediction"].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        bad = int((~np.isfinite(values)).sum())
        raise ValueError(f"{bad} predictions are NaN or inf")
    if np.unique(values).size == 1:
        raise ValueError("every prediction is identical, which scores 0.5 by construction")
    return submission


def write_submission(
    ids,
    prediction,
    path: str | Path = "submission.csv",
    *,
    expected_ids=None,
) -> Path:
    """Write submission.csv after checking it. Returns the path written."""
    frame = pd.DataFrame(
        {ID: pd.Series(ids, dtype="string"), "prediction": np.asarray(prediction, dtype=float)}
    )
    check_submission(frame, expected_ids if expected_ids is not None else ids)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path
