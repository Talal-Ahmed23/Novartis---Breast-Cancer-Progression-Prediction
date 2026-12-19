# Novartis — Breast Cancer Progression Prediction

Rank how soon advanced breast cancer will progress, from a patient's history plus
their first 99 days on a ribociclib-based regimen.

Full competition context, including the metric, the two source studies, the published
clinical models for these cohorts and the state of the public field, is in
[`docs/competition-brief.md`](docs/competition-brief.md). Read that first.

## What this is

A survival-ranking pipeline built around three facts about the problem:

1. **The metric scores each study separately**, so nothing is lost by fitting a
   different model per study and ranking inside each. `TwoHead` does that.
2. **Half the score comes from trial patients and none of them are labelled.** No
   cross-validation can see that half. `nbc.shift` makes validation patients look
   more like trial patients instead, so a model that relies on the care setting is
   caught locally rather than on the private leaderboard.
3. **The signal is thin and the leaderboard is noisy.** No single feature exceeds
   C ≈ 0.57 and the same model can swing ±0.04 at test-set size. `nbc.cv` therefore
   reports paired per-fold differences and bootstrap intervals, not bare means.

## Layout

```
src/nbc/
  schema.py    column inventory; reconciles to the documented 295 / 293 columns
  data.py      loading, with landmark and referential checks on every load
  synth.py     synthetic data in the competition's shape, for testing offline
  features.py  feature groups: patient, prior, vitals, longit, counts, sparse, schedule
  models.py    ridge Cox (hand-written), XGBoost Cox, rank blending, per-study heads
  cv.py        repeated stratified folds, paired comparison, patient bootstrap
  shift.py     registry-to-trial stress transforms
  submit.py    submission construction and validity checks
  pipeline.py  the end-to-end run
notebooks/
  kaggle_submission.py   the Kaggle entry point
tests/         48 tests, all against synthetic data
```

## Running it

```bash
pip install -r requirements.txt
```

```bash
python -m pytest -q
```

Produce a submission from data in `./data` (or set `NBC_DATA`):

```bash
PYTHONPATH=src python -m nbc.pipeline
```

Compare feature groups on identical folds:

```python
from nbc.data import load
from nbc.pipeline import Experiment, evaluate, registry_blend
from nbc import features as F

train = load("train")
table, results = evaluate(train, [
    Experiment("patient", ("patient",), registry_blend),
    Experiment("patient+prior+vitals", F.DEFAULT_GROUPS, registry_blend),
], shift="trial_like")
print(table.round(4))
```

On Kaggle, attach `src/` as a dataset next to the competition data and run
`notebooks/kaggle_submission.py` in a single cell. It is CPU-only, needs no internet,
and finishes well inside the 9-hour limit.

## Dependencies

numpy, pandas, scipy, scikit-learn, xgboost. Nothing else.

`lifelines` and `scikit-survival` are **not** used anywhere: neither is installed in
the Kaggle image with internet disabled. Harrell's C-index and the Cox partial
likelihood are implemented in `nbc.metric` and `nbc.models`, with the gradient checked
against finite differences, including under the heavy time ties that day-resolution
follow-up produces.

## A caveat about the numbers

Every test and every score in this repository currently runs on **synthetic** data
from `nbc.synth`, because the real files need a Kaggle login. The generator
reproduces the documented schema and its quirks (the 59 train-constant columns, the
trial's missing QRS and PR intervals, blanked category columns, the Day-99 landmark)
and plants signal in the places the literature points to. So the ablation table
confirms the harness finds signal that is there. It says nothing about the real data.
Treat the first run on real data as the first measurement.
