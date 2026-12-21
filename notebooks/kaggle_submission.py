"""Kaggle notebook entry point. Paste this into one cell and run.

Runs offline on CPU and depends only on numpy, pandas, scipy, scikit-learn and
xgboost, all of which the Kaggle image provides. lifelines and scikit-survival are
deliberately not used: neither is installed there with internet disabled.

To use it, attach this repository's `src/` directory as a Kaggle dataset alongside
the competition data. The loop below finds it wherever it is mounted.

The notebook writes `submission.csv` to /kaggle/working and prints a summary. During
interactive development the test files hold 6 placeholder rows; at rerun they become
the ~920 hidden patients, and nothing here depends on which it is.
"""

import sys
from pathlib import Path

# --- locate the package ------------------------------------------------------
for candidate in sorted(Path("/kaggle/input").rglob("nbc/pipeline.py")) if Path(
    "/kaggle/input"
).is_dir() else []:
    sys.path.insert(0, str(candidate.parent.parent))
    break
else:
    for fallback in (Path("src"), Path("../src"), Path("/kaggle/working/src")):
        if (fallback / "nbc" / "pipeline.py").is_file():
            sys.path.insert(0, str(fallback.resolve()))
            break

import numpy as np
import pandas as pd

from nbc import features as F
from nbc.data import load
from nbc.metric import cindex
from nbc.pipeline import (
    fit_predict,
    make_head,
    registry_blend,
    variant_flatten,
    variant_prior_weight,
    variant_trial_groups,
)
from nbc.schema import ID
from nbc.submit import write_submission

OUTPUT = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path(".")

# Which submission variant this notebook builds. The build script rewrites this line,
# so one word is the whole difference between two leaderboard probes.
VARIANT = "baseline"

train = load("train")
test = load("test")
print(f"train {train.base.shape}  test {test.base.shape}")
print("test STUDYTYPE:", test.base["STUDYTYPE"].value_counts().to_dict())

# --- a quick registry sanity score, skipped on the rerun to save the clock -----
import os

if os.environ.get("KAGGLE_IS_COMPETITION_RERUN", "").lower() not in {"1", "true"}:
    from nbc.cv import bootstrap_interval, run_cv

    built = F.build(train, F.DEFAULT_GROUPS)
    matrix = built[F.screen_columns(built)]
    time = train.base["PROGRESSDAY"].to_numpy(float)
    event = train.base["PROGRESS"].to_numpy(int)

    result = run_cv(registry_blend, matrix, time, event, name="registry blend")
    print("\n" + result.summary())
    pooled = np.nanmean(result.oof, axis=0)
    point, low, high = bootstrap_interval(time, event, pooled)
    print(f"pooled OOF C = {point:.4f}  bootstrap 95% CI [{low:.4f}, {high:.4f}]")
    print("\nThis is the registry half only. No trial patient is labelled, so the")
    print("other half of the score cannot be estimated from here at all.")

# --- fit on everything and predict -------------------------------------------
print(f"\nvariant: {VARIANT}  (prior weight {variant_prior_weight(VARIANT)})")
if variant_flatten(VARIANT):
    print(f"DIAGNOSTIC: the {variant_flatten(VARIANT)} stratum is flattened to a "
          "constant. This throws away half the score on purpose.")
submission = fit_predict(
    train,
    test,
    groups=F.DEFAULT_GROUPS,
    trial_groups=variant_trial_groups(VARIANT),
    head=make_head(VARIANT),
    prior_weight=variant_prior_weight(VARIANT),
    flatten=variant_flatten(VARIANT),
)

path = write_submission(
    submission[ID], submission["prediction"], OUTPUT / "submission.csv", expected_ids=test.base[ID]
)
print(f"\nwrote {path}  ({len(submission)} rows)")
print(submission.head())
