"""Synthetic data in the competition's shape, for testing the pipeline offline.

The real files need a Kaggle login, so every test here runs against generated data
built to the Data page: the same columns, the same masking quirks, and the same
structural differences between the registry and the trial.

Reproduced on purpose:
  * train is STUDYTYPE = 2 only; test mixes STUDYTYPE 1 and 2
  * THERAPY5 and most CMATC_ classes are all-zero in train, active in the trial
  * QRSINTERV and PRINTERV are always missing for STUDYTYPE = 1
  * SOC/HLG category columns are blank when their family total is 0
  * every feature day is <= 99 and every PROGRESSDAY > 99
  * the registry has an irregular visit schedule, the trial a fixed protocol grid

The outcome is driven by a known linear predictor, so tests can assert that a model
recovers signal rather than merely running without raising.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from nbc.schema import ID, LANDMARK, block_columns, patient_columns

__all__ = ["make_split", "write_dataset", "TRUE_COEFFICIENTS", "LIVER_INDEX", "PGR_INDEX"]

# Which masked index stands for what, inside this generator only. The pipeline must
# never read these; they exist so tests can check that signal is found.
LIVER_INDEX = 4  # METALOC4
PGR_INDEX = 2  # RECSTATUS2

TRUE_COEFFICIENTS = {
    "liver": 0.45,
    "ecog": 0.40,
    "grade3": 0.55,
    "pgr_negative": 0.35,
    "short_tfi": 0.70,
    "prior_palliative": 0.50,
    "n_sites": 0.12,
}

# Registry classes that are ever recorded; the rest stay zero outside the trial.
_REGISTRY_CMATC = (1, 2, 3, 4, 7, 11, 14, 19, 23, 31, 42, 55, 60)


def _ids(rng: np.random.Generator, n: int) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    while len(out) < n:
        candidate = "".join(rng.choice(list("0123456789abcdef"), size=16))
        if candidate not in seen:
            seen.add(candidate)
            out.append(candidate)
    return out


def _measure_days(rng: np.random.Generator, trial: bool, table: str) -> np.ndarray:
    """Protocol grid for the trial, irregular attendance for the registry."""
    if trial:
        grid = {
            "VS": [0, 14, 28, 56, 84],
            "ECOG": [0, 28, 56, 84],
            "ECG": [0, 14, 28],
            "QS1": [0, 84],
            "QS2": [0, 84],
        }[table]
        return np.asarray(grid, dtype=float)
    if table in ("QS1", "QS2"):
        # registry questionnaires cluster at baseline and around three months
        days = [0] if rng.random() < 0.55 else []
        if rng.random() < 0.45:
            days.append(float(rng.integers(88, 96)))
        return np.asarray(days, dtype=float)
    count = int(rng.integers(0, 9))
    if count == 0:
        return np.asarray([], dtype=float)
    return np.sort(rng.integers(0, LANDMARK + 1, size=count).astype(float))


def make_split(
    n: int,
    *,
    seed: int = 0,
    trial_fraction: float = 0.0,
    with_targets: bool = True,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Build one split: the patient table and the eight long tables."""
    rng = np.random.default_rng(seed)
    ids = _ids(rng, n)
    is_trial = rng.random(n) < trial_fraction

    base = pd.DataFrame({ID: pd.Series(ids, dtype="string")})
    base["STUDYTYPE"] = np.where(is_trial, 1, 2)
    base["ETHNIC"] = rng.choice([1, 2, 3, 97, 98], size=n, p=[0.78, 0.04, 0.06, 0.08, 0.04])
    # the trial enrolled more premenopausal women than the registry
    base["MENOSTAT"] = np.where(
        rng.random(n) < np.where(is_trial, 0.10, 0.08), 1, 2
    )
    base["AGEGROUP"] = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.12, 0.22, 0.28, 0.26, 0.12])

    base["STAGEINIT"] = rng.choice(range(9), size=n)
    base["STAGEBSL"] = np.minimum(8, base["STAGEINIT"] + rng.integers(0, 3, size=n))
    # de novo disease sits near day 0; relapse is years earlier
    de_novo = rng.random(n) < 0.35
    base["STAGEINITDAY"] = np.where(
        de_novo,
        -rng.integers(0, 90, size=n),
        -rng.integers(90, 365 * 12, size=n),
    )
    base["META"] = (rng.random(n) < 0.97).astype(int)
    base["LOC"] = (rng.random(n) < 0.74).astype(int)

    # Site frequencies loosely after the published tables: one common (bone), one rare
    # (brain), the rest in between. Index LIVER_INDEX carries the strongest hazard.
    site_rates = {1: 0.70, 2: 0.015, 3: 0.28, 4: 0.30, 5: 0.26, 6: 0.18}
    for i, rate in site_rates.items():
        base[f"METALOC{i}"] = (rng.random(n) < rate).astype(int)

    base["RECSTATUS1"] = (rng.random(n) < 0.99).astype(int)  # ER, near-constant positive
    base["RECSTATUS2"] = (rng.random(n) < 0.80).astype(int)  # PgR, genuinely variable
    base["RECSTATUS3"] = 0  # HER2, negative by eligibility
    base["HISTGRAD"] = rng.choice([1, 2, 3, 99], size=n, p=[0.18, 0.47, 0.26, 0.09])

    base["AEACNRIB"] = np.where(rng.random(n) < 0.35, rng.choice([1, 2], size=n), np.nan)

    for total, prefixes in (
        ("SAECOUNT", ("SAESOC_", "SAEHLG_")),
        ("CTCCOUNT", ("CTCSOC_", "CTCHLG_")),
        ("MHCOUNT", ("MHSOC_", "MHHLG_")),
        ("CMCOUNT", ("CMATC_",)),
    ):
        lam = {"SAECOUNT": 0.4, "CTCCOUNT": 0.7, "MHCOUNT": 2.5, "CMCOUNT": 3.0}[total]
        counts = rng.poisson(lam, size=n)
        base[total] = counts
        for prefix in prefixes:
            columns = block_columns(prefix)
            if prefix == "CMATC_":
                allowed = [f"CMATC_{i}" for i in _REGISTRY_CMATC]
            else:
                allowed = columns
            block = np.zeros((n, len(columns)))
            lookup = {name: k for k, name in enumerate(columns)}
            for row in range(n):
                if counts[row] == 0:
                    continue
                pool = columns if is_trial[row] else allowed
                picks = rng.choice(len(pool), size=counts[row])
                for pick in picks:
                    block[row, lookup[pool[pick]]] += 1
            frame = pd.DataFrame(block, columns=columns)
            if prefix != "CMATC_":
                # SAE / CTC / MH categories are blank, not zero, when the total is 0.
                # The Data page states no such rule for CMATC_, so those stay numeric,
                # which is why the 56 never-recorded classes are exactly constant.
                frame[counts == 0] = np.nan
            base = pd.concat([base, frame], axis=1)

    base["THERAPY1"] = np.where(is_trial, 0, (rng.random(n) < 0.22).astype(int))
    base["THERAPY2"] = np.where(is_trial, 1, (rng.random(n) < 0.62).astype(int))
    base["THERAPY3"] = np.where(is_trial, 0, (rng.random(n) < 0.06).astype(int))
    base["THERAPY4"] = np.where(is_trial, 0, (rng.random(n) < 0.08).astype(int))
    # GnRH analogue: only ever set in the trial
    base["THERAPY5"] = np.where(is_trial & (base["MENOSTAT"] == 1), 1, 0)

    tables = _long_tables(rng, base, is_trial)

    if with_targets:
        risk = _linear_predictor(base, tables)
        time, event = _draw_outcome(rng, risk)
        base["PROGRESS"] = event
        base["PROGRESSDAY"] = time

    base = base[[c for c in patient_columns(with_targets) if c in base.columns]]
    return base, tables


def _long_tables(rng, base, is_trial) -> dict[str, pd.DataFrame]:
    ids = base[ID].tolist()
    rows: dict[str, list[dict]] = {
        name: [] for name in ("VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR")
    }

    for position, patient in enumerate(ids):
        trial = bool(is_trial[position])
        ecog_level = int(rng.choice([0, 1, 2], p=[0.62, 0.32, 0.06] if trial else [0.46, 0.38, 0.16]))

        for day in _measure_days(rng, trial, "VS"):
            rows["VS"].append(
                {
                    ID: patient,
                    "VSTESTDAY": day,
                    "HRTRATE": round(float(rng.normal(74, 10)), 1),
                    "DIABP": round(float(rng.normal(78, 9)), 1),
                    "SYSBP": round(float(rng.normal(132, 16)), 1),
                    "WEIGHT": round(float(rng.normal(71, 14)), 1),
                    "HEIGHT": round(float(rng.normal(165, 7)), 1),
                }
            )
        for day in _measure_days(rng, trial, "ECOG"):
            drift = 1 if rng.random() < 0.12 else 0
            rows["ECOG"].append(
                {ID: patient, "ECOGDAY": day, "ECOG": min(4, ecog_level + drift * (day > 28))}
            )
        for day in _measure_days(rng, trial, "ECG"):
            qtcf = float(rng.normal(420, 22))
            rows["ECG"].append(
                {
                    ID: patient,
                    "ECGDAY": day,
                    "QTCFTIME": round(qtcf, 1),
                    "QTINTERV": round(float(rng.normal(395, 30)), 1),
                    "QTINTERCAT": 1 if qtcf < 480 else (2 if qtcf <= 500 else 3),
                    # always missing in the trial
                    "QRSINTERV": np.nan if trial else round(float(rng.normal(92, 12)), 1),
                    "PRINTERV": np.nan if trial else round(float(rng.normal(162, 24)), 1),
                    "RRINTERV": round(float(rng.normal(830, 120)), 1),
                    "EGHEARTRAT": round(float(rng.normal(73, 11)), 1),
                }
            )
        for table, scores in (("QS1", ["SCORE1", "SCORE2", "SCORE3"]), ("QS2", ["SCORE4", "SCORE5"])):
            for day in _measure_days(rng, trial, table):
                record = {ID: patient, "QSDAY": day}
                for score in scores:
                    worse = score in ("SCORE3", "SCORE4")
                    centre = 35 + 12 * ecog_level if worse else 70 - 11 * ecog_level
                    record[score] = round(float(np.clip(rng.normal(centre, 16), 0, 100)), 1)
                rows[table].append(record)

        # Prior therapy. De novo patients genuinely have none.
        stage_day = float(base["STAGEINITDAY"].iloc[position])
        if stage_day > -90 and rng.random() < 0.8:
            n_prior = 0
        else:
            n_prior = int(rng.integers(0, 4))
        for line in range(n_prior):
            start = float(-rng.integers(120, 365 * 10))
            end = start + float(rng.integers(30, 400))
            ended_in_window = end <= LANDMARK
            rows["PriorMED"].append(
                {
                    ID: patient,
                    "PTMEDNAM": int(rng.integers(1, 7)),
                    "PTMEDSTARTDAY": start,
                    # masked to blank when the regimen ran past the landmark
                    "PTMEDENDDAY": end if ended_in_window else np.nan,
                    "PTMEDSET": int(rng.choice([1, 2, 3], p=[0.55, 0.15, 0.30])),
                    "PTMEDBRESP": (
                        int(rng.choice([1, 2, 3, 4]))
                        if ended_in_window and rng.random() < 0.37
                        else np.nan
                    ),
                    "PTMEDREAS": (
                        int(rng.choice([1, 2])) if ended_in_window and rng.random() < 0.77 else np.nan
                    ),
                }
            )
        if rng.random() < 0.49:
            start = float(-rng.integers(100, 365 * 9))
            rows["PriorRAD"].append(
                {
                    ID: patient,
                    "RADIOSTARTDAY": start,
                    "RADIOENDDAY": min(LANDMARK, start + float(rng.integers(14, 60))),
                    "RADIOSET": int(rng.choice([1, 2, 3], p=[0.6, 0.15, 0.25])),
                    "RADIOLOC": int(rng.integers(1, 7)),
                }
            )
        if rng.random() < 0.63:
            rows["PriorSUR"].append(
                {
                    ID: patient,
                    "SURGERYDAY": float(-rng.integers(60, 365 * 10)),
                    "SURGERYRESIDIS": int(rng.choice([0, 1, 98, 99], p=[0.62, 0.18, 0.12, 0.08])),
                }
            )

    from nbc.schema import MEASURE_VALUES, PRIOR_COLUMNS, DAY_COLUMN

    frames = {}
    for name, records in rows.items():
        if name in MEASURE_VALUES:
            columns = [ID, DAY_COLUMN[name]] + MEASURE_VALUES[name]
        else:
            columns = [ID] + PRIOR_COLUMNS[name]
        frame = pd.DataFrame(records, columns=columns)
        frame[ID] = frame[ID].astype("string")
        frames[name] = frame.reset_index(drop=True)
    return frames


def _linear_predictor(base: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> np.ndarray:
    c = TRUE_COEFFICIENTS
    sites = base[[f"METALOC{i}" for i in range(1, 7)]].sum(axis=1).to_numpy(float)

    worst_ecog = (
        tables["ECOG"].groupby(ID)["ECOG"].max().reindex(base[ID]).fillna(1.0).to_numpy(float)
    )
    last_end = (
        tables["PriorMED"].groupby(ID)["PTMEDENDDAY"].max().reindex(base[ID]).to_numpy(float)
    )
    # short treatment-free interval: prior therapy ended close to the landmark
    short_tfi = np.where(np.isnan(last_end), 0.0, (last_end > -365).astype(float))
    palliative = (
        tables["PriorMED"].assign(flag=lambda d: d["PTMEDSET"].eq(3).astype(float))
        .groupby(ID)["flag"]
        .max()
        .reindex(base[ID])
        .fillna(0.0)
        .to_numpy(float)
    )

    risk = (
        c["liver"] * base[f"METALOC{LIVER_INDEX}"].to_numpy(float)
        + c["ecog"] * worst_ecog
        + c["grade3"] * base["HISTGRAD"].eq(3).to_numpy(float)
        + c["pgr_negative"] * (1.0 - base[f"RECSTATUS{PGR_INDEX}"].to_numpy(float))
        + c["short_tfi"] * short_tfi
        + c["prior_palliative"] * palliative
        + c["n_sites"] * sites
    )
    return risk - risk.mean()


def _draw_outcome(rng: np.random.Generator, risk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exponential times conditioned past the landmark, with late censoring."""
    n = risk.size
    scale = 900.0 * np.exp(-risk)
    progression = LANDMARK + 1 + rng.exponential(scale)
    censoring = LANDMARK + 1 + rng.exponential(1500.0, size=n)
    time = np.minimum(progression, censoring)
    event = (progression <= censoring).astype(int)
    return np.round(time).astype(int), event


def write_dataset(
    root: str | Path,
    *,
    n_train: int = 400,
    n_test: int = 120,
    trial_fraction: float = 0.38,
    seed: int = 0,
) -> Path:
    """Write train.csv, test.csv, sample_submission.csv and both long-table folders."""
    root = Path(root)
    (root / "train").mkdir(parents=True, exist_ok=True)
    (root / "test").mkdir(parents=True, exist_ok=True)

    train_base, train_tables = make_split(n_train, seed=seed, trial_fraction=0.0, with_targets=True)
    test_base, test_tables = make_split(
        n_test, seed=seed + 1, trial_fraction=trial_fraction, with_targets=False
    )

    train_base.to_csv(root / "train.csv", index=False)
    test_base.to_csv(root / "test.csv", index=False)
    for name, frame in train_tables.items():
        frame.to_csv(root / "train" / f"{name}.csv", index=False)
    for name, frame in test_tables.items():
        frame.to_csv(root / "test" / f"{name}.csv", index=False)

    pd.DataFrame({ID: test_base[ID], "prediction": 0.0}).to_csv(
        root / "sample_submission.csv", index=False
    )
    return root
