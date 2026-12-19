"""Registry-to-trial shift testing.

Half the score comes from trial patients and none of them are labelled, so no
cross-validation can measure that half. Adversarial validation is impossible too:
train has no trial rows to discriminate against.

What is possible is to make validation patients look more like trial patients and
see which models fall over. A feature that ranks registry patients well and collapses
under the transform is measuring the care setting rather than the patient. Published
work found visit counts drop to exactly 0.500 under this treatment while clinical
scores are untouched, which is the behaviour to aim for.

This operates on the feature matrix rather than the raw tables, so it applies to the
validation fold only and the model is never refitted on shifted data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["trial_like", "make_transform", "SHIFTS"]

# Columns whose meaning changes between the two studies, with what the trial does.
_ALWAYS_MISSING_IN_TRIAL = ("QRSINTERV", "PRINTERV")
_SCHEDULE_MARKERS = ("_N_VISITS", "_SPAN", "_LAST_DAY")


def trial_like(
    features: pd.DataFrame,
    *,
    blank_trial_missing: bool = True,
    freeze_schedule: bool = True,
    inflate_counts: float = 0.0,
    seed: int = 0,
) -> pd.DataFrame:
    """Return a copy of `features` shifted towards how the trial records things.

    blank_trial_missing
        Blank any column derived from QRS or PR intervals, which the trial never has.
    freeze_schedule
        Replace visit-count and visit-span columns with a single constant, imitating
        a fixed protocol where every patient has the same number of assessments. Any
        model leaning on attendance then has nothing to lean on.
    inflate_counts
        Add Poisson noise to the adverse-event, history and medication totals, as a
        trial with fuller capture would record. Expressed as a multiple of each
        column's own mean.
    """
    rng = np.random.default_rng(seed)
    out = features.copy()

    if blank_trial_missing:
        for column in out.columns:
            if any(marker in column for marker in _ALWAYS_MISSING_IN_TRIAL):
                out[column] = np.nan

    if freeze_schedule:
        for column in out.columns:
            if any(column.endswith(marker) for marker in _SCHEDULE_MARKERS):
                out[column] = float(np.nanmedian(features[column])) if len(features) else 0.0

    if inflate_counts > 0:
        for column in ("SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT", "CM_REGISTRY"):
            if column not in out.columns:
                continue
            mean = float(np.nanmean(features[column]))
            if not np.isfinite(mean) or mean <= 0:
                continue
            extra = rng.poisson(inflate_counts * mean, size=len(out))
            out[column] = out[column].to_numpy(float) + extra
        for prefix in ("SAESOC_", "SAEHLG_", "CTCSOC_", "CTCHLG_", "MHSOC_", "MHHLG_", "CMATC_"):
            columns = [c for c in out.columns if c.startswith(prefix)]
            if not columns:
                continue
            # categories are stored log1p-transformed, so inflate on the count scale
            counts = np.expm1(out[columns].to_numpy(float))
            counts = np.nan_to_num(counts, nan=0.0)
            mean = counts.mean()
            if mean > 0:
                counts = counts + rng.poisson(inflate_counts * mean, size=counts.shape)
            out[columns] = np.log1p(counts)

    return out


SHIFTS = {
    "plain": {},
    "trial_like": {"blank_trial_missing": True, "freeze_schedule": True},
    "hard": {"blank_trial_missing": True, "freeze_schedule": True, "inflate_counts": 2.0},
}


def make_transform(name: str = "trial_like", seed: int = 0):
    """A transform for `run_cv`, applied to the validation fold only."""
    if name not in SHIFTS:
        raise ValueError(f"unknown shift {name!r}; expected one of {sorted(SHIFTS)}")
    options = SHIFTS[name]
    if not options:
        return None

    def transform(valid_features: pd.DataFrame, valid_index) -> pd.DataFrame:
        # Seed off the fold so different folds get different noise but a rerun of the
        # same fold reproduces exactly.
        fold_seed = seed + int(np.asarray(valid_index)[0])
        return trial_like(valid_features, seed=fold_seed, **options)

    return transform
