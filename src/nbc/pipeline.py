"""The end-to-end run: load, build features, validate, fit, predict, write.

Kept thin on purpose. Experiments belong in notebooks that import these pieces; this
module only holds the path that produces a submission, so what gets scored is the
same code that gets tested.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from nbc import features as F
from nbc.cv import CVResult, compare, run_cv
from nbc.data import Data, load
from nbc.models import RankBlend, RidgeCox, TwoHead, XGBCox
from nbc.schema import ID, TARGETS
from nbc.shift import make_transform
from nbc.submit import write_submission

__all__ = ["Experiment", "registry_blend", "trial_blend", "evaluate", "fit_predict", "main"]


def registry_blend() -> RankBlend:
    """Rank blend of a penalised linear fit and a shallow boosted fit.

    The two fail differently: one is smooth and linear, the other picks up thresholds.
    Published ablations put a wide range of settings inside each other's noise, so
    these are deliberately conservative rather than tuned.
    """
    return RankBlend(
        members=[
            RidgeCox(alpha=0.3),
            XGBCox(rounds=150, max_depth=2, seed=0),
            XGBCox(rounds=150, max_depth=3, seed=1),
        ],
        weights=[0.5, 0.3, 0.2],
    )


def trial_blend() -> RankBlend:
    """Trial head: the same families, penalised harder.

    No trial patient is labelled, so this cannot be validated locally and nothing
    here is tuned to a leaderboard reading. Leaning on stronger regularisation is a
    prior, not a measurement: the trial half differs in case mix and recording, and
    a flatter model travels further. Published evidence points the other way for the
    panel recipe, which is a live disagreement, not a settled question.
    """
    return RankBlend(
        members=[
            RidgeCox(alpha=1.0),
            XGBCox(rounds=120, max_depth=2, min_child_weight=16.0, seed=2),
        ],
        weights=[0.6, 0.4],
    )


@dataclass
class Experiment:
    """A named feature-group choice paired with a model factory."""

    name: str
    groups: tuple[str, ...]
    make_model: callable


def _targets(train: Data) -> tuple[np.ndarray, np.ndarray]:
    missing = [c for c in TARGETS if c not in train.base.columns]
    if missing:
        raise ValueError(f"train.csv is missing {missing}")
    time = train.base["PROGRESSDAY"].to_numpy(dtype=float)
    event = train.base["PROGRESS"].to_numpy(dtype=int)
    return time, event


def evaluate(
    train: Data,
    experiments: list[Experiment],
    *,
    n_splits: int = 5,
    n_repeats: int = 3,
    seed: int = 42,
    shift: str | None = "trial_like",
) -> tuple[pd.DataFrame, dict[str, CVResult]]:
    """Score each experiment on identical folds, plain and under the shift test."""
    time, event = _targets(train)
    results: dict[str, CVResult] = {}
    rows = []

    for experiment in experiments:
        built = F.build(train, experiment.groups)
        keep = F.screen_columns(built)
        matrix = built[keep]

        plain = run_cv(
            experiment.make_model,
            matrix,
            time,
            event,
            name=experiment.name,
            n_splits=n_splits,
            n_repeats=n_repeats,
            seed=seed,
        )
        results[experiment.name] = plain
        row = {
            "experiment": experiment.name,
            "n_features": matrix.shape[1],
            "c_index": plain.mean,
            "se": plain.se,
        }

        if shift:
            shifted = run_cv(
                experiment.make_model,
                matrix,
                time,
                event,
                name=f"{experiment.name} [{shift}]",
                n_splits=n_splits,
                n_repeats=n_repeats,
                seed=seed,
                transform=make_transform(shift),
            )
            results[shifted.name] = shifted
            row[f"c_{shift}"] = shifted.mean
            row["shift_cost"] = shifted.mean - plain.mean
        rows.append(row)

    table = pd.DataFrame(rows).set_index("experiment").sort_values("c_index", ascending=False)

    if len(experiments) > 1:
        reference = results[experiments[0].name]
        comparisons = [
            compare(results[e.name], reference) for e in experiments[1:]
        ]
        table = table.join(
            pd.DataFrame(comparisons).set_index("model")[["delta", "se", "folds_won"]].rename(
                columns={"se": "delta_se"}
            ),
            how="left",
        )
    return table, results


def fit_predict(
    train: Data,
    test: Data,
    *,
    groups: tuple[str, ...] = F.DEFAULT_GROUPS,
    head: TwoHead | None = None,
) -> pd.DataFrame:
    """Fit on all of train and predict every test patient present at run time."""
    time, event = _targets(train)

    built = F.build(train, groups)
    keep = F.screen_columns(built)
    train_matrix = built[keep]
    test_matrix = F.align(F.build(test, groups), keep)

    if head is None:
        head = TwoHead(registry=registry_blend(), trial=trial_blend())
    head.fit(train_matrix, time, event)

    if "STUDYTYPE" not in test.base.columns:
        raise ValueError("test.csv has no STUDYTYPE column")
    studytype = test.base["STUDYTYPE"].to_numpy()
    prediction = head.predict(test_matrix, studytype)

    return pd.DataFrame({ID: test.base[ID].to_numpy(), "prediction": prediction})


def main(root: str | Path | None = None, out: str | Path = "submission.csv") -> Path:
    """Produce submission.csv. Safe to call on the 6 placeholder rows or the real test."""
    train = load("train", root)
    test = load("test", root)
    submission = fit_predict(train, test)
    return write_submission(
        submission[ID], submission["prediction"], out, expected_ids=test.base[ID]
    )


if __name__ == "__main__":  # pragma: no cover
    print(main())
