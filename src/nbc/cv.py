"""Cross-validation built for a signal this thin.

A published simulation on this competition found the same model scoring 0.565 to
0.643 across public-sized draws, and fold-seed changes alone moving CV by 0.0014 to
0.0208 depending on the model family. Comparing two mean scores therefore says very
little. Everything here is built around the two things that do work at n = 1,146:

  * repeated stratified folds, with identical folds for every model compared
  * paired per-fold differences, with the standard error taken across repeats

`compare` reports both, and `bootstrap_interval` resamples patients rather than
pairs, since one patient contributes to many pairs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from nbc.metric import cindex

__all__ = ["make_folds", "run_cv", "CVResult", "compare", "bootstrap_interval"]


def stratification_label(time, event, n_bins: int = 4) -> np.ndarray:
    """Event status crossed with follow-up quartile.

    Stratifying on the event alone leaves folds with very different amounts of
    follow-up, and the C-index is sensitive to that.
    """
    time = np.asarray(time, dtype=float)
    event = np.asarray(event).astype(int)
    quartile = pd.qcut(time, n_bins, labels=False, duplicates="drop")
    return np.asarray(event * n_bins + quartile)


def make_folds(time, event, n_splits: int = 5, n_repeats: int = 3, seed: int = 42):
    """Yield (repeat, fold, train_index, valid_index) with stratified assignment."""
    labels = stratification_label(time, event)
    for repeat in range(n_repeats):
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + repeat)
        for fold, (train_index, valid_index) in enumerate(
            splitter.split(np.zeros(len(labels)), labels)
        ):
            yield repeat, fold, train_index, valid_index


@dataclass
class CVResult:
    """Per-fold scores plus out-of-fold predictions for one model."""

    name: str
    folds: pd.DataFrame
    oof: np.ndarray

    @property
    def mean(self) -> float:
        return float(self.folds["c_index"].mean())

    @property
    def se(self) -> float:
        """Standard error across repeats, not across folds.

        Folds within a repeat share training data, so treating them as independent
        understates the error.
        """
        per_repeat = self.folds.groupby("repeat")["c_index"].mean()
        if len(per_repeat) < 2:
            return float("nan")
        return float(per_repeat.std(ddof=1) / np.sqrt(len(per_repeat)))

    def summary(self) -> str:
        return f"{self.name:36} C = {self.mean:.4f} ± {self.se:.4f}"


def run_cv(
    make_model,
    features: pd.DataFrame,
    time,
    event,
    *,
    name: str = "model",
    n_splits: int = 5,
    n_repeats: int = 3,
    seed: int = 42,
    transform=None,
) -> CVResult:
    """Fit and score one model over repeated stratified folds.

    `make_model` is a zero-argument factory, so each fold gets a fresh model.
    `transform` optionally alters the validation fold only, for shift testing; it
    receives (features, valid_index) and returns a replacement feature frame.
    """
    time = np.asarray(time, dtype=float)
    event = np.asarray(event).astype(int)
    rows = []
    oof = np.full((n_repeats, len(features)), np.nan)

    for repeat, fold, train_index, valid_index in make_folds(
        time, event, n_splits=n_splits, n_repeats=n_repeats, seed=seed
    ):
        model = make_model()
        model.fit(features.iloc[train_index], time[train_index], event[train_index])

        valid_features = features.iloc[valid_index]
        if transform is not None:
            valid_features = transform(valid_features, valid_index)
        prediction = np.asarray(model.predict(valid_features), dtype=float)

        oof[repeat, valid_index] = prediction
        rows.append(
            {
                "repeat": repeat,
                "fold": fold,
                "n_valid": len(valid_index),
                "n_events": int(event[valid_index].sum()),
                "c_index": cindex(time[valid_index], event[valid_index], prediction),
            }
        )

    return CVResult(name=name, folds=pd.DataFrame(rows), oof=oof)


def compare(result: CVResult, reference: CVResult) -> dict:
    """Paired per-fold difference against a reference scored on the same folds.

    Much sharper than comparing two means, each of which carries its own fold noise.
    """
    if len(result.folds) != len(reference.folds):
        raise ValueError("results were not scored on the same folds")
    if not result.folds[["repeat", "fold"]].equals(reference.folds[["repeat", "fold"]]):
        raise ValueError("fold assignments differ between the two results")

    difference = result.folds["c_index"].to_numpy() - reference.folds["c_index"].to_numpy()
    per_repeat = pd.Series(difference).groupby(result.folds["repeat"].to_numpy()).mean()
    se = (
        float(per_repeat.std(ddof=1) / np.sqrt(len(per_repeat)))
        if len(per_repeat) > 1
        else float("nan")
    )
    return {
        "model": result.name,
        "reference": reference.name,
        "delta": float(np.mean(difference)),
        "se": se,
        "folds_won": float((difference > 0).mean()),
        "n_folds": int(len(difference)),
    }


def bootstrap_interval(
    time,
    event,
    risk,
    *,
    n_resamples: int = 400,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Percentile bootstrap over patients for one set of predictions.

    Resampling patients rather than pairs keeps the dependence between the many pairs
    a single patient appears in.
    """
    time = np.asarray(time, dtype=float)
    event = np.asarray(event).astype(int)
    risk = np.asarray(risk, dtype=float)
    keep = np.isfinite(risk)
    time, event, risk = time[keep], event[keep], risk[keep]

    rng = np.random.default_rng(seed)
    point = cindex(time, event, risk)
    draws = []
    for _ in range(n_resamples):
        pick = rng.integers(0, len(time), size=len(time))
        value = cindex(time[pick], event[pick], risk[pick])
        if not np.isnan(value):
            draws.append(value)
    if not draws:
        return point, float("nan"), float("nan")
    low, high = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return point, float(low), float(high)
