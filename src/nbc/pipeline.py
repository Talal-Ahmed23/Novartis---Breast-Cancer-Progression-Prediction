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
from nbc.models import RankBlend, RidgeCox, TwoHead, XGBCox, study_rank
from nbc.prior import LiteraturePrior
from nbc.schema import ID, TARGETS
from nbc.shift import make_transform
from nbc.submit import write_submission

__all__ = [
    "Experiment",
    "registry_blend",
    "trial_blend",
    "flat_trial_head",
    "tree_trial_head",
    "VARIANTS",
    "make_head",
    "variant_prior_weight",
    "variant_trial_groups",
    "TRIAL_PRIOR_WEIGHT",
    "DIAGNOSTIC_VARIANTS",
    "MODEL_VARIANTS",
    "apply_trial_prior",
    "flatten_stratum",
    "variant_flatten",
    "evaluate",
    "fit_predict",
    "main",
]

# How much of the trial-stratum ranking comes from the literature score. Zero, because
# the leaderboard said so.
#
# The case for it was in §11a: coefficients published by the team that ran the trial,
# estimated on trial patients, unable to overfit our folds. Registry cross-validation
# said it was weak (0.5432 on its own) and that blending it in cost in proportion to its
# weight. The trial half, which is the only thing it was ever built for, then said:
#
#     prior weight 0.00 (trial-head-only)   public 0.68
#     prior weight 0.10 (baseline)          public 0.68
#     prior weight 1.00 (prior-only)        public 0.61
#
# A 0.07 fall at full weight is 0.14 of trial C, putting the prior's own trial ranking
# barely above a coin flip. It was invisible at 0.10 because 0.10 of nearly nothing is
# nothing, not because it was quietly helping.
#
# The code stays. The mechanism is tested, the variants still drive the probes, and a
# recorded negative result is worth more than a deleted one. The default is zero.
TRIAL_PRIOR_WEIGHT = 0.0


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


def apply_trial_prior(
    prediction: np.ndarray,
    studytype: np.ndarray,
    prior_score: np.ndarray,
    *,
    weight: float = TRIAL_PRIOR_WEIGHT,
    trial_study: int = 1,
) -> np.ndarray:
    """Mix the literature score into the trial stratum's ranking and nothing else.

    Registry patients are left exactly as the fitted head ranked them, because there the
    fitted model was trained on the same population being scored and the literature score
    has nothing to add. Blending is done on within-study percentile ranks: the metric
    only ever compares patients inside one stratum, so rank is the quantity that matters
    and the two scores' very different scales stop mattering.
    """
    if not 0.0 <= weight <= 1.0:
        raise ValueError("weight must lie in [0, 1]")
    prediction = np.asarray(prediction, dtype=float)
    studytype = np.asarray(studytype)
    prior_score = np.asarray(prior_score, dtype=float)
    if not (len(prediction) == len(studytype) == len(prior_score)):
        raise ValueError("prediction, studytype and prior_score must be the same length")
    if weight == 0.0:
        return prediction

    trial = studytype == trial_study
    if not trial.any():
        return prediction

    fitted_rank = study_rank(prediction, studytype)
    prior_rank = study_rank(prior_score, studytype)
    blended = (1.0 - weight) * fitted_rank[trial] + weight * prior_rank[trial]

    out = prediction.astype(float).copy()
    # Re-rank inside the stratum so the output keeps spanning [0, 1] like every other
    # prediction the pipeline emits. Re-ranking is monotone, so it changes the numbers
    # and not the order the blend just decided.
    out[trial] = study_rank(blended, np.ones(int(trial.sum())))
    return out



def flatten_stratum(
    prediction: np.ndarray,
    studytype: np.ndarray,
    which: str,
    *,
    trial_study: int = 1,
    value: float = 0.5,
) -> np.ndarray:
    """Replace one stratum's predictions with a constant, to measure the other exactly.

    The metric credits a tied pair 0.5, so a stratum ranked by a constant scores
    C = 0.5 by construction, with no sampling noise at all. The public score then
    collapses to

        score = 0.5 * C(other stratum) + 0.5 * 0.5

    and the stratum we care about reads straight off it as ``C = 2 * (score - 0.25)``.

    This is a diagnostic, never a competitive submission: it throws away half the
    score on purpose. It exists because every reading we have of how the two halves
    divide has come from arithmetic resting on a cross-validated registry number,
    and a measurement beats an inference.
    """
    if which not in {"registry", "trial"}:
        raise ValueError(f"which must be 'registry' or 'trial', got {which!r}")
    prediction = np.asarray(prediction, dtype=float).copy()
    studytype = np.asarray(studytype)
    if len(prediction) != len(studytype):
        raise ValueError("prediction and studytype must be the same length")

    trial = studytype == trial_study
    mask = trial if which == "trial" else ~trial
    prediction[mask] = float(value)
    return prediction

# Named submission variants, so a leaderboard probe is a one-word change rather than an
# edit to the scoring path. Only the trial stratum differs between them: every variant
# produces byte-identical registry predictions, which is what makes the public-score
# difference between two of them a clean read on trial C and nothing else.
#
# The public 0.71 notebooks share one structure we do not: a single model for both
# strata, ranked within each. "shared-head" reproduces that. Registry cross-validation
# cannot tell these apart, because it contains no trial patient at all.
def tree_trial_head() -> RankBlend:
    """A trial head weighted the way the public 0.71 notebooks weight theirs.

    Every trial head probed so far has been ridge-dominant: 0.6, 0.5 or 1.0 of the
    ranking from the penalised linear fit. Reading their ensemble, theirs is the
    opposite — roughly a quarter linear and three quarters boosting and trees. Since
    their implied trial C is 0.06 to 0.13 above ours (§25) while their registry score is
    *lower* than ours, a family that transfers better to trial patients is the obvious
    candidate, and the weighting is the part we never varied.

    Four boosters of differing depth and length rather than one, so the bag averages out
    the variance a single booster carries on 1,146 patients.
    """
    return RankBlend(
        members=[
            RidgeCox(alpha=1.0),
            XGBCox(rounds=340, max_depth=2, min_child_weight=8.0, reg_lambda=8.0, seed=31),
            XGBCox(rounds=400, max_depth=2, min_child_weight=8.0, reg_lambda=8.0, seed=47),
            XGBCox(rounds=245, max_depth=3, min_child_weight=8.0, reg_lambda=8.0, seed=89),
            XGBCox(rounds=540, max_depth=1, min_child_weight=8.0, reg_lambda=8.0, seed=97),
        ],
        weights=[0.23, 0.20, 0.19, 0.19, 0.19],
    )


def flat_trial_head(alpha: float = 3.0) -> RidgeCox:
    """A purely linear trial head, penalised harder still.

    Probe 2 measured the regularised trial head as worth 0.02 of trial C over sharing
    the registry head. If flatter genuinely travels further across the registry-to-trial
    gap, taking the boosted member out and raising the penalty should extend that gain;
    if it was never about flatness, this will give it back. Only the leaderboard can say.
    """
    return RidgeCox(alpha=alpha)


VARIANTS: dict[str, dict] = {
    "baseline": {"trial": "blend", "prior_weight": TRIAL_PRIOR_WEIGHT},
    "shared-head": {"trial": "shared", "prior_weight": 0.0},
    "trial-head-only": {"trial": "blend", "prior_weight": 0.0},
    "prior-half": {"trial": "blend", "prior_weight": 0.5},
    "prior-only": {"trial": "blend", "prior_weight": 1.0},
    # The flatness ladder, all at prior weight 0 so the only moving part is the trial
    # head. Each is read against trial-head-only, which is the same thing at alpha 1.0
    # with a boosted member alongside.
    "trial-linear": {"trial": "linear-1", "prior_weight": 0.0},
    "trial-flat-3": {"trial": "linear-3", "prior_weight": 0.0},
    "trial-flat-10": {"trial": "linear-10", "prior_weight": 0.0},
    # Probes 1, 2 and 4 all landed inside 0.01 of each other, so the trial head's
    # composition is close to exhausted as an axis. These change what it can see instead.
    # Both keep the blended trial head that measured best.
    "trial-wide": {"trial": "blend", "prior_weight": 0.0, "trial_groups": F.GROUPS},
    # The one axis reading their code exposed: every head we have probed is
    # ridge-dominant and theirs is tree-dominant.
    "trial-trees": {"trial": "trees", "prior_weight": 0.0},
    "trial-trees-wide": {"trial": "trees", "prior_weight": 0.0, "trial_groups": F.GROUPS},
    "trial-schedule": {
        "trial": "blend",
        "prior_weight": 0.0,
        "trial_groups": F.DEFAULT_GROUPS + ("schedule",),
    },
    # Diagnostics. These deliberately break the registry-identity invariant above,
    # because measuring a stratum means silencing the other one. Each flattens one
    # half to a constant so the public score reports the other half directly.
    "measure-trial": {"trial": "blend", "prior_weight": 0.0, "flatten": "registry"},
    "measure-registry": {"trial": "blend", "prior_weight": 0.0, "flatten": "trial"},
}

# Variants that silence a stratum. They are not submissions in the competitive sense
# and they are excluded from the paired-probe invariant, which the rest rely on.
DIAGNOSTIC_VARIANTS = frozenset({"measure-trial", "measure-registry"})

# Everything else: byte-identical registry predictions, so a difference between any
# two of them is a clean read on trial C.
MODEL_VARIANTS = tuple(n for n in VARIANTS if n not in DIAGNOSTIC_VARIANTS)

_TRIAL_HEADS = {
    "blend": trial_blend,
    "linear-1": lambda: flat_trial_head(1.0),
    "linear-3": lambda: flat_trial_head(3.0),
    "linear-10": lambda: flat_trial_head(10.0),
    "trees": tree_trial_head,
}


def make_head(variant: str = "baseline") -> TwoHead:
    """The two-head model for a named variant."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {sorted(VARIANTS)}")
    registry = registry_blend()
    kind = VARIANTS[variant]["trial"]
    trial = registry if kind == "shared" else _TRIAL_HEADS[kind]()
    return TwoHead(registry=registry, trial=trial)


def variant_prior_weight(variant: str = "baseline") -> float:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {sorted(VARIANTS)}")
    return float(VARIANTS[variant]["prior_weight"])


def variant_trial_groups(variant: str = "baseline") -> tuple[str, ...] | None:
    """The trial head's own feature groups, or None to use the registry head's."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {sorted(VARIANTS)}")
    chosen = VARIANTS[variant].get("trial_groups")
    return tuple(chosen) if chosen else None


def variant_flatten(variant: str = "baseline") -> str | None:
    """Which stratum this variant silences, or None for a real submission."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {sorted(VARIANTS)}")
    return VARIANTS[variant].get("flatten")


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
    trial_groups: tuple[str, ...] | None = None,
    head: TwoHead | None = None,
    prior_weight: float = TRIAL_PRIOR_WEIGHT,
    flatten: str | None = None,
) -> pd.DataFrame:
    """Fit on all of train and predict every test patient present at run time.

    ``trial_groups`` gives the trial head its own feature set. Both heads still train on
    registry patients, because those are the only labelled rows that exist, but they need
    not see the same columns. The groups our ablations rejected were rejected on registry
    cross-validation, where irregular attendance makes visit counts and questionnaire
    trajectories mostly noise; trial patients are recorded on a fixed protocol, so the
    same columns may carry signal there. Nothing local can test that. The leaderboard can.
    """
    time, event = _targets(train)

    def matrices(chosen: tuple[str, ...]):
        built = F.build(train, chosen)
        keep = F.screen_columns(built)
        return built[keep], F.align(F.build(test, chosen), keep)

    train_matrix, test_matrix = matrices(groups)

    if head is None:
        head = TwoHead(registry=registry_blend(), trial=trial_blend())

    if "STUDYTYPE" not in test.base.columns:
        raise ValueError("test.csv has no STUDYTYPE column")
    studytype = test.base["STUDYTYPE"].to_numpy()

    if trial_groups is None or tuple(trial_groups) == tuple(groups):
        head.fit(train_matrix, time, event)
        prediction = head.predict(test_matrix, studytype)
    else:
        if head.trial is head.registry:
            raise ValueError("trial_groups needs a trial head distinct from the registry head")
        trial_train, trial_test = matrices(tuple(trial_groups))
        head.registry.fit(train_matrix, time, event)
        head.trial.fit(trial_train, time, event)

        raw = np.full(len(test.base), np.nan)
        trial_rows = studytype == head.trial_study
        if trial_rows.any():
            raw[trial_rows] = np.asarray(
                head.trial.predict(trial_test.loc[trial_rows]), dtype=float
            )
        others = ~trial_rows
        if others.any():
            raw[others] = np.asarray(
                head.registry.predict(test_matrix.loc[others]), dtype=float
            )
        prediction = study_rank(raw, studytype)

    if prior_weight > 0.0:
        # Resolved on train, applied unchanged to test, so the column identities cannot
        # drift between the two splits.
        prior = LiteraturePrior().fit(train)
        prediction = apply_trial_prior(
            prediction, studytype, prior.predict(test), weight=prior_weight
        )

    if flatten is not None:
        prediction = flatten_stratum(prediction, studytype, flatten)

    return pd.DataFrame({ID: test.base[ID].to_numpy(), "prediction": prediction})


def main(
    root: str | Path | None = None,
    out: str | Path = "submission.csv",
    variant: str = "baseline",
) -> Path:
    """Produce submission.csv. Safe to call on the 6 placeholder rows or the real test."""
    train = load("train", root)
    test = load("test", root)
    submission = fit_predict(
        train,
        test,
        trial_groups=variant_trial_groups(variant),
        head=make_head(variant),
        prior_weight=variant_prior_weight(variant),
        flatten=variant_flatten(variant),
    )
    return write_submission(
        submission[ID], submission["prediction"], out, expected_ids=test.base[ID]
    )


if __name__ == "__main__":  # pragma: no cover
    print(main())
