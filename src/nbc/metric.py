"""The competition metric, in NumPy only.

`lifelines` is not in the Kaggle image when internet is off, so Harrell's C is
implemented here from the pair rules on the evaluation page:

    A pair (i, j) is permissible if  T_i < T_j with E_i = 1,
    or if  T_i == T_j  with E_i = 1 and E_j = 0.
    Equal-time event pairs (T_i == T_j, E_i == E_j == 1) are excluded.
    Each permissible pair scores 1.0 if r_i > r_j, 0.5 if equal, 0.0 if r_i < r_j.

A higher prediction means higher risk, so shorter expected PROGRESSDAY. This
matches lifelines.utils.concordance_index(time, -risk, event).
"""

from __future__ import annotations

import numpy as np

__all__ = ["cindex", "domain_score", "permissible_pairs", "cindex_reference"]


def _as_arrays(time, event, risk):
    t = np.asarray(time, dtype=float)
    e = np.asarray(event).astype(bool)
    r = np.asarray(risk, dtype=float)
    if not (t.shape == e.shape == r.shape):
        raise ValueError(f"shape mismatch: {t.shape}, {e.shape}, {r.shape}")
    if t.ndim != 1:
        raise ValueError("expected 1-D inputs")
    if not np.isfinite(r).all():
        raise ValueError("risk contains NaN or inf")
    return t, e, r


def permissible_pairs(time, event) -> tuple[np.ndarray, np.ndarray]:
    """Row indices (i, j) of permissible pairs, i the earlier-failing subject."""
    t = np.asarray(time, dtype=float)
    e = np.asarray(event).astype(bool)
    earlier = t[:, None] < t[None, :]
    tied = t[:, None] == t[None, :]
    ok = e[:, None] & (earlier | (tied & ~e[None, :]))
    return np.nonzero(ok)


def cindex(time, event, risk) -> float:
    """Harrell's C over one stratum. NaN when no pair is permissible."""
    t, e, r = _as_arrays(time, event, risk)
    i, j = permissible_pairs(t, e)
    if i.size == 0:
        return float("nan")
    diff = r[i] - r[j]
    # +1 concordant, 0 tied, -1 discordant -> credits 1.0, 0.5, 0.0
    return float((np.sign(diff) + 1.0).mean() / 2.0)


def domain_score(time, event, risk, studytype, strata=(1, 2)) -> float:
    """Mean of Harrell's C within each STUDYTYPE stratum, equally weighted.

    Strata absent from the input are skipped, so this also works on a registry-only
    validation fold. Raises if no stratum yields a permissible pair.
    """
    t, e, r = _as_arrays(time, event, risk)
    s = np.asarray(studytype)
    if s.shape != t.shape:
        raise ValueError(f"studytype shape {s.shape} != {t.shape}")
    scores = []
    for value in strata:
        mask = s == value
        if not mask.any():
            continue
        c = cindex(t[mask], e[mask], r[mask])
        if not np.isnan(c):
            scores.append(c)
    if not scores:
        raise ValueError("no stratum had a permissible pair")
    return float(np.mean(scores))


def cindex_reference(time, event, risk) -> float:
    """Deliberately slow O(n^2) C-index written straight off the stated rules.

    Only for testing `cindex`; never call it on a full fold.
    """
    t = list(map(float, time))
    e = [bool(x) for x in event]
    r = list(map(float, risk))
    credits = []
    for i in range(len(t)):
        for j in range(len(t)):
            if i == j:
                continue
            permissible = (t[i] < t[j] and e[i]) or (t[i] == t[j] and e[i] and not e[j])
            if not permissible:
                continue
            credits.append(1.0 if r[i] > r[j] else 0.5 if r[i] == r[j] else 0.0)
    if not credits:
        return float("nan")
    return sum(credits) / len(credits)
