"""A risk score whose coefficients come from the literature, not from the training set.

Every model in this repository other than this one is fitted on registry patients
(``STUDYTYPE = 2``), because those are the only labelled rows that exist. Half the
competition score is computed on trial patients (``STUDYTYPE = 1``), and nothing in the
training data tells us how a fitted model transfers to them.

This module takes the other route. RIBECCA, the phase IIIb single-arm study that the
trial stratum appears to come from, published a multivariable Cox model for
progression-free survival on its own patients. Its coefficients are therefore estimated
*on trial patients*, by the people who ran the trial, with no access to our training
labels and no way to overfit our folds. Using them costs one degree of freedom (the
scale, and even that is only needed for blending, not for ranking) instead of several
hundred.

The published hazard ratios, multivariable, PFS:

===========================================  ======  ==========
Factor                                       HR      log HR
===========================================  ======  ==========
Progesterone receptor negative               1.442    0.3661
ECOG performance status 1-2 (vs 0)           1.606    0.4738
Histological grade 3                         1.752    0.5609
Histological grade unknown                   1.614    0.4788
Bone and visceral disease (vs bone only)     1.470    0.3853
No prior therapy for advanced disease        0.669   -0.4019
===========================================  ======  ==========

Two honest caveats, because the score is only as good as its inputs.

1. The masked columns have to be resolved before the coefficients can be applied, and
   that is done here from *prevalence on the training set alone* -- never from the
   outcome, and never written out anywhere. ``RECSTATUS`` holds ER, PgR and HER2 in some
   order; in RIBECCA those are 99.0%, 80.3% and 0.0% positive, so the PgR column is the
   one whose positive rate sits nearest the middle. ``METALOC`` holds six sites, of which
   bone is far the commonest and brain far the rarest, so those two are separable by
   frequency while liver, lung and other are not.

2. Because liver and lung cannot be told apart from "other" by frequency, "bone and
   visceral" is approximated as "bone present, plus at least one site that is neither
   bone nor brain". That is wider than the published definition -- it will pick up some
   soft-tissue-only patients -- and the approximation is stated rather than hidden.

The score is deliberately *not* refitted. ``fit`` resolves column identity and records
the training mean and standard deviation so the score can be standardised for blending;
it does not touch ``PROGRESSDAY`` or ``PROGRESS``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import Data
from .schema import ID

__all__ = ["LITERATURE_LOG_HAZARDS", "LiteraturePrior"]


# log(HR) for each published factor. Named rather than positional so a change to the
# source paper is a one-line edit here and nowhere else.
LITERATURE_LOG_HAZARDS: dict[str, float] = {
    "PGR_NEGATIVE": float(np.log(1.442)),
    "ECOG_1_2": float(np.log(1.606)),
    "GRADE_3": float(np.log(1.752)),
    "GRADE_UNKNOWN": float(np.log(1.614)),
    "BONE_AND_VISCERAL": float(np.log(1.470)),
    "NO_PRIOR_ADVANCED_THERAPY": float(np.log(0.669)),
}

TERMS = tuple(LITERATURE_LOG_HAZARDS)

# RIBECCA's reported positive rates, used only to decide which masked receptor column
# behaves like PgR. ER is near-universally positive and HER2 near-universally negative,
# so PgR is the one with real variance.
_PGR_TARGET_RATE = 0.803


def _receptor_columns(base: pd.DataFrame) -> list[str]:
    return sorted(c for c in base.columns if c.startswith("RECSTATUS"))


def _site_columns(base: pd.DataFrame) -> list[str]:
    return sorted(c for c in base.columns if c.startswith("METALOC"))


@dataclass
class _Resolution:
    """Which masked column plays which clinical role, decided on train prevalence."""

    pgr: str | None = None
    bone: str | None = None
    brain: str | None = None
    visceral: list[str] = field(default_factory=list)

    def describe(self) -> dict[str, object]:
        return {
            "pgr": self.pgr,
            "bone": self.bone,
            "brain": self.brain,
            "visceral_candidates": list(self.visceral),
        }


def _resolve(base: pd.DataFrame) -> _Resolution:
    """Map masked columns onto clinical roles using positive rates only.

    No outcome column is read. A column that is entirely missing on train is left
    unresolved, and the terms that depend on it then contribute nothing.
    """
    resolution = _Resolution()

    receptors = _receptor_columns(base)
    if receptors:
        rates = {c: base[c].mean(skipna=True) for c in receptors}
        usable = {c: r for c, r in rates.items() if not pd.isna(r)}
        if usable:
            # The PgR column is the one whose positive rate lies closest to RIBECCA's
            # 80.3%; ER sits at ~99% and HER2 at ~0%, so the gap is wide and the choice
            # is not a close call on real data.
            resolution.pgr = min(usable, key=lambda c: abs(usable[c] - _PGR_TARGET_RATE))

    sites = _site_columns(base)
    if len(sites) >= 2:
        rates = {c: base[c].mean(skipna=True) for c in sites}
        usable = {c: r for c, r in rates.items() if not pd.isna(r)}
        if len(usable) >= 2:
            ordered = sorted(usable, key=lambda c: usable[c])
            resolution.brain = ordered[0]
            resolution.bone = ordered[-1]
            resolution.visceral = [
                c for c in sites if c not in (resolution.bone, resolution.brain)
            ]
    return resolution


def _prior_advanced_therapy(data: Data, ids: np.ndarray) -> np.ndarray:
    """1.0 where a patient has no recorded prior therapy of any kind.

    RIBECCA's factor was "no prior therapy for advanced disease". We cannot see which
    prior therapies were palliative, so this uses the stricter, cleaner proxy: no prior
    medication, radiotherapy or surgery recorded at all. Those patients are de novo stage
    IV, and de novo patients are a subset of the published category, so the indicator is
    specific at the cost of some sensitivity.
    """
    seen = np.zeros(len(ids), dtype=bool)
    index = pd.Index(ids)
    for name in ("PriorMED", "PriorRAD", "PriorSUR"):
        table = data.tables.get(name)
        if table is None or table.empty or ID not in table.columns:
            continue
        present = pd.Index(table[ID].unique())
        seen |= np.asarray(index.isin(present))
    return (~seen).astype(float)


def prior_terms(data: Data, resolution: _Resolution) -> pd.DataFrame:
    """The six published indicators, one column each, aligned to ``data.base``."""
    base = data.base
    ids = base[ID].to_numpy()
    index = pd.RangeIndex(len(base))
    out = pd.DataFrame(0.0, index=index, columns=list(TERMS))

    if resolution.pgr is not None and resolution.pgr in base:
        pgr = base[resolution.pgr]
        # Missing receptor status is treated as positive, the commoner state, so the
        # term never invents risk it cannot see.
        out["PGR_NEGATIVE"] = pgr.fillna(1).eq(0).to_numpy(float)

    ecog = data.tables.get("ECOG")
    if ecog is not None and not ecog.empty and {"ECOG", "ECOGDAY"} <= set(ecog.columns):
        # Baseline, not worst: the published covariate is performance status at study
        # entry, and worst-over-99-days would both overstate it and leak follow-up
        # intensity, which differs sharply between the registry and the trial.
        first = (
            ecog.dropna(subset=["ECOG"])
            .sort_values([ID, "ECOGDAY"])
            .groupby(ID)["ECOG"]
            .first()
            .reindex(ids)
        )
        out["ECOG_1_2"] = first.fillna(0).ge(1).to_numpy(float)

    if "HISTGRAD" in base:
        grade = base["HISTGRAD"]
        known = grade.between(1, 4)
        out["GRADE_3"] = (known & grade.ge(3)).to_numpy(float)
        out["GRADE_UNKNOWN"] = (~known).to_numpy(float)

    if resolution.bone is not None:
        bone = base[resolution.bone].fillna(0).gt(0)
        if resolution.visceral:
            other = base[resolution.visceral].fillna(0).max(axis=1).gt(0)
        else:
            other = pd.Series(False, index=base.index)
        out["BONE_AND_VISCERAL"] = (bone & other).to_numpy(float)

    out["NO_PRIOR_ADVANCED_THERAPY"] = _prior_advanced_therapy(data, ids)
    return out


@dataclass
class LiteraturePrior:
    """Fixed-coefficient Cox risk score. Higher means progression sooner.

    ``fit`` learns no coefficients. It resolves which masked column is which from train
    prevalence, then records the resulting score's mean and standard deviation so
    ``predict`` can return a standardised value that blends sensibly with fitted models.
    """

    log_hazards: dict[str, float] = field(
        default_factory=lambda: dict(LITERATURE_LOG_HAZARDS)
    )
    standardise: bool = True
    resolution_: _Resolution | None = None
    center_: float = 0.0
    scale_: float = 1.0

    def fit(self, data: Data, y=None) -> "LiteraturePrior":
        del y  # never used; that is the point of this model
        self.resolution_ = _resolve(data.base)
        raw = self._raw(data)
        self.center_ = float(np.mean(raw)) if raw.size else 0.0
        spread = float(np.std(raw)) if raw.size else 0.0
        self.scale_ = spread if spread > 1e-9 else 1.0
        return self

    def _raw(self, data: Data) -> np.ndarray:
        if self.resolution_ is None:
            raise RuntimeError("call fit before predict")
        terms = prior_terms(data, self.resolution_)
        weights = np.array([self.log_hazards.get(t, 0.0) for t in terms.columns])
        return terms.to_numpy(float) @ weights

    def predict(self, data: Data) -> np.ndarray:
        raw = self._raw(data)
        if not self.standardise:
            return raw
        return (raw - self.center_) / self.scale_

    def contributions(self, data: Data) -> pd.DataFrame:
        """Per-term contribution to the score, for inspection rather than scoring."""
        if self.resolution_ is None:
            raise RuntimeError("call fit before contributions")
        terms = prior_terms(data, self.resolution_)
        return terms.mul(pd.Series(self.log_hazards).reindex(terms.columns).fillna(0.0))

    def describe(self) -> dict[str, object]:
        resolved = self.resolution_.describe() if self.resolution_ else {}
        return {
            "log_hazards": dict(self.log_hazards),
            "resolved_columns": resolved,
            "center": self.center_,
            "scale": self.scale_,
        }
