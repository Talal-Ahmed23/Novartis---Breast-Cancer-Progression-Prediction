"""Measure one half of the score directly, instead of inferring it.

Every reading we have of how the two halves divide has come from arithmetic resting
on a cross-validated registry number, which is a selected maximum and so optimistic.
This measures each half instead.

The metric credits a tied pair 0.5, so a stratum ranked by a constant scores exactly
C = 0.5, with no sampling noise. The public score then collapses to

    score = 0.5 * C(the other stratum) + 0.5 * 0.5

so the stratum under test reads straight off the leaderboard:

    C = 2 * (score - 0.25)

Run it twice, once per MEASURE value below. The two results must satisfy

    score(trial) + score(registry) = baseline + 0.5

which is a free check that the whole measurement is sound.

This file is deliberately self-contained in its post-processing: it calls the shipped
baseline pipeline unchanged and flattens afterwards, so it runs against the `nbc`
dataset already attached without needing it re-uploaded. The trial predictions are
therefore byte-identical to the submission that scored 0.68.

These are diagnostics. Each throws away half the score on purpose and will read far
below baseline. That is the point; it is not a regression.
"""

import os
import sys
from pathlib import Path

# ---- which half to MEASURE. "trial" silences registry; "registry" silences trial. ----
MEASURE = "trial"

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

from nbc import features as F
from nbc.data import load
from nbc.pipeline import fit_predict, make_head, variant_prior_weight, variant_trial_groups
from nbc.schema import ID
from nbc.submit import write_submission

if MEASURE not in {"trial", "registry"}:
    raise ValueError("MEASURE must be 'trial' or 'registry'")

OUTPUT = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path(".")
TRIAL, REGISTRY = 1, 2

train = load("train")
test = load("test")
print(f"train {train.base.shape}  test {test.base.shape}")
print("test STUDYTYPE:", test.base["STUDYTYPE"].value_counts().to_dict())

# The shipped baseline, unchanged, so the half we keep is exactly the one that scored 0.68.
submission = fit_predict(
    train,
    test,
    groups=F.DEFAULT_GROUPS,
    trial_groups=variant_trial_groups("baseline"),
    head=make_head("baseline"),
    prior_weight=variant_prior_weight("baseline"),
)

studytype = test.base["STUDYTYPE"].to_numpy()
silenced = REGISTRY if MEASURE == "trial" else TRIAL
prediction = submission["prediction"].to_numpy(dtype=float).copy()
prediction[studytype == silenced] = 0.5

kept = int((studytype != silenced).sum())
print(f"\nmeasuring the {MEASURE} half: {kept} patients keep their ranking, "
      f"{int((studytype == silenced).sum())} are flattened to a constant")
print(f"read the result as  C({MEASURE}) = 2 * (public score - 0.25)")

path = write_submission(
    submission[ID], prediction, OUTPUT / "submission.csv", expected_ids=test.base[ID]
)
print(f"\nwrote {path}  ({len(submission)} rows)")
