"""Survival models that rank risk.

Only numpy, scipy, scikit-learn and xgboost are used, all of which the Kaggle image
provides with internet off. The ridge Cox fit is written out by hand because
lifelines and scikit-survival are not available there.

Published ablations on this competition agree that the model family moves the score
by thousandths while the feature groups move it by hundredths, and that less fitting
beats more. Defaults here are therefore deliberately tight: a strong L2 penalty on
the linear fit, depth-2 trees, and few rounds.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata

__all__ = [
    "Preprocessor",
    "RidgeCox",
    "XGBCox",
    "RankBlend",
    "TwoHead",
    "study_rank",
    "breslow_negative_log_likelihood",
]


def study_rank(risk: np.ndarray, studytype: np.ndarray) -> np.ndarray:
    """Percentile rank within each study, in [0, 1].

    The metric compares patients only inside their own stratum, so ranking per study
    is free and keeps one study's scale from swamping the other when blending.
    """
    risk = np.asarray(risk, dtype=float)
    studytype = np.asarray(studytype)
    out = np.zeros_like(risk)
    for value in np.unique(studytype):
        mask = studytype == value
        n = int(mask.sum())
        if n == 1:
            out[mask] = 0.5
        else:
            out[mask] = (rankdata(risk[mask]) - 1.0) / (n - 1.0)
    return out


@dataclass
class Preprocessor:
    """Median imputation, quantile clipping and standardisation, fitted on train."""

    clip_quantile: float = 0.005
    min_scale: float = 0.1
    median_: np.ndarray | None = None
    low_: np.ndarray | None = None
    high_: np.ndarray | None = None
    scale_: np.ndarray | None = None
    columns_: list[str] = field(default_factory=list)

    def fit(self, X: pd.DataFrame) -> "Preprocessor":
        values = X.to_numpy(dtype=float)
        self.columns_ = list(X.columns)
        with warnings.catch_warnings():
            # An all-blank column is legitimate here (a measure nobody in this fold
            # had recorded); it falls back to 0.0 below.
            warnings.simplefilter("ignore", RuntimeWarning)
            median = np.nanmedian(values, axis=0)
        self.median_ = np.where(np.isfinite(median), median, 0.0)
        filled = np.where(np.isfinite(values), values, self.median_)
        q = self.clip_quantile
        self.low_ = np.quantile(filled, q, axis=0)
        self.high_ = np.quantile(filled, 1.0 - q, axis=0)
        clipped = np.clip(filled, self.low_, self.high_)
        self.scale_ = np.maximum(clipped.std(axis=0), self.min_scale)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if self.median_ is None:
            raise RuntimeError("Preprocessor.fit must be called first")
        if list(X.columns) != self.columns_:
            raise ValueError("column mismatch; align features before transforming")
        values = X.to_numpy(dtype=float)
        filled = np.where(np.isfinite(values), values, self.median_)
        clipped = np.clip(filled, self.low_, self.high_)
        return (clipped - self.median_) / self.scale_


def breslow_negative_log_likelihood(beta, design, time, event, penalty):
    """Cox partial likelihood with Breslow ties, plus an L2 penalty. Returns (loss, grad).

    Scaled by the number of events so the penalty means the same thing whatever the
    fold size.
    """
    beta = np.asarray(beta, dtype=float)
    order = np.argsort(-time, kind="stable")  # descending time
    X = design[order]
    e = event[order].astype(float)
    t = time[order]

    log_risk = X @ beta
    shift = log_risk.max() if log_risk.size else 0.0
    risk = np.exp(log_risk - shift)

    # Ties: patients sharing a time share one risk set. Group ids run with descending
    # time, so the cumulative sum up to a group's last row is that group's risk set.
    _, inverse, counts = np.unique(-t, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts) - 1
    event_counts = np.bincount(inverse, weights=e, minlength=counts.size)
    denominators = np.cumsum(risk)[ends]

    n_events = e.sum()
    if n_events == 0:
        return 0.5 * penalty * beta @ beta, penalty * beta

    log_likelihood = e @ log_risk - event_counts @ (np.log(denominators) + shift)
    exposure = np.cumsum((event_counts / denominators)[::-1])[::-1][inverse]
    gradient = X.T @ (risk * exposure - e)
    loss = -log_likelihood / n_events + 0.5 * penalty * beta @ beta
    return loss, gradient / n_events + penalty * beta


@dataclass
class RidgeCox:
    """L2-penalised Cox proportional hazards, Breslow ties, L-BFGS."""

    alpha: float = 0.3
    max_iter: int = 300
    pre_: Preprocessor | None = None
    coef_: np.ndarray | None = None
    centre_: float = 0.0
    spread_: float = 1.0

    def fit(self, X: pd.DataFrame, time, event) -> "RidgeCox":
        self.pre_ = Preprocessor().fit(X)
        design = self.pre_.transform(X)
        t = np.asarray(time, dtype=float)
        e = np.asarray(event).astype(int)
        result = minimize(
            breslow_negative_log_likelihood,
            np.zeros(design.shape[1]),
            args=(design, t, e, self.alpha),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.max_iter},
        )
        self.coef_ = result.x
        scores = design @ self.coef_
        self.centre_ = float(scores.mean())
        self.spread_ = float(max(scores.std(), 1e-8))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.coef_ is None or self.pre_ is None:
            raise RuntimeError("RidgeCox.fit must be called first")
        scores = self.pre_.transform(X) @ self.coef_
        return (scores - self.centre_) / self.spread_

    def coefficients(self) -> pd.Series:
        if self.coef_ is None or self.pre_ is None:
            raise RuntimeError("RidgeCox.fit must be called first")
        return pd.Series(self.coef_, index=self.pre_.columns_).sort_values(key=abs, ascending=False)


@dataclass
class XGBCox:
    """XGBoost with the `survival:cox` objective.

    Its label convention is a signed time: positive for an observed event, negative
    for a right-censored record.
    """

    rounds: int = 150
    max_depth: int = 2
    learning_rate: float = 0.03
    subsample: float = 0.8
    colsample_bytree: float = 0.7
    min_child_weight: float = 8.0
    reg_lambda: float = 2.0
    seed: int = 0
    booster_: object | None = None
    columns_: list[str] = field(default_factory=list)

    def _params(self) -> dict:
        return {
            "objective": "survival:cox",
            "eval_metric": "cox-nloglik",
            "max_depth": self.max_depth,
            "eta": self.learning_rate,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "min_child_weight": self.min_child_weight,
            "lambda": self.reg_lambda,
            "seed": self.seed,
            "nthread": 4,
            "verbosity": 0,
        }

    def fit(self, X: pd.DataFrame, time, event) -> "XGBCox":
        import xgboost as xgb

        self.columns_ = list(X.columns)
        t = np.asarray(time, dtype=float)
        e = np.asarray(event).astype(int)
        matrix = xgb.DMatrix(X.to_numpy(dtype=float), label=np.where(e == 1, t, -t), nthread=4)
        self.booster_ = xgb.train(self._params(), matrix, num_boost_round=self.rounds)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        import xgboost as xgb

        if self.booster_ is None:
            raise RuntimeError("XGBCox.fit must be called first")
        if list(X.columns) != self.columns_:
            raise ValueError("column mismatch; align features before predicting")
        matrix = xgb.DMatrix(X.to_numpy(dtype=float), nthread=4)
        # survival:cox returns a hazard ratio; log makes blending better behaved
        return np.log(np.clip(self.booster_.predict(matrix), 1e-12, None))


@dataclass
class RankBlend:
    """Average the members' predictions after converting each to ranks.

    Ranking before averaging is free under this metric and stops one member's scale
    from dominating. Blending also cut the seed-to-seed spread of the score by about
    a factor of three in published experiments, which is reason enough on its own.
    """

    members: list = field(default_factory=list)
    weights: list[float] | None = None

    def fit(self, X: pd.DataFrame, time, event) -> "RankBlend":
        for member in self.members:
            member.fit(X, time, event)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.members:
            raise RuntimeError("RankBlend has no members")
        weights = self.weights or [1.0] * len(self.members)
        if len(weights) != len(self.members):
            raise ValueError("weights and members differ in length")
        total = float(sum(weights))
        n = len(X)
        stacked = np.zeros(n)
        for member, weight in zip(self.members, weights):
            prediction = np.asarray(member.predict(X), dtype=float)
            ranks = (rankdata(prediction) - 1.0) / max(n - 1, 1)
            stacked += weight * ranks
        return stacked / total


@dataclass
class TwoHead:
    """One model for registry patients, another for trial patients.

    The metric never compares across studies, so nothing is lost by fitting each half
    separately, and the two populations differ in both recording and case mix. Both
    heads train on the registry because that is the only labelled data there is; they
    differ in which features and how much regularisation they use.
    """

    registry: object
    trial: object
    registry_study: int = 2
    trial_study: int = 1

    def fit(self, X: pd.DataFrame, time, event) -> "TwoHead":
        self.registry.fit(X, time, event)
        if self.trial is not self.registry:
            self.trial.fit(X, time, event)
        return self

    def predict(self, X: pd.DataFrame, studytype) -> np.ndarray:
        studytype = np.asarray(studytype)
        if studytype.shape[0] != len(X):
            raise ValueError("studytype length does not match the feature matrix")
        out = np.full(len(X), np.nan)
        for value, model in ((self.registry_study, self.registry), (self.trial_study, self.trial)):
            mask = studytype == value
            if not mask.any():
                continue
            predictions = np.asarray(model.predict(X.loc[mask]), dtype=float)
            out[mask] = predictions
        unseen = np.isnan(out)
        if unseen.any():
            # A study code we were not told about: fall back to the registry head
            # rather than emitting NaN, which the submission check would reject.
            out[unseen] = np.asarray(self.registry.predict(X.loc[unseen]), dtype=float)
        return study_rank(out, studytype)
