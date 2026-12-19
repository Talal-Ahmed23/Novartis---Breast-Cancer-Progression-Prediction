"""Feature construction, organised by group so each can be ablated.

Every function here is a pure per-patient transform. Nothing is fitted across
patients, so there is no way to leak across a CV fold from this module; imputation
and scaling are fitted inside the models instead.

Group choices follow the research in docs/competition-brief.md:

  patient   the clinical base. Always on.
  prior     prior therapy, above all its timing. The one group that helped under
            every published stress test, and the treatment-free interval is the
            largest single split in RIBANNA (17.9 vs 40.1 months median PFS).
  vitals    worst ECOG and mean systolic BP, the two hand-picked repeated measures
            that survived ablation where whole groups did not.
  longit    wider summaries of the repeated measures. Hurt on registry CV in public
            work, but may carry signal on the trial's fixed schedule, so it stays
            available rather than deleted.
  counts    the four adverse-event / history / medication totals, plus a
            registry-comparable medication count.
  sparse    the 263 masked category columns. Known to hurt; kept for ablation.
  schedule  visit counts and spacing. Known to be an artefact of the care setting;
            kept for ablation only.

QRSINTERV and PRINTERV never enter any group: they are always missing for
STUDYTYPE = 1, which is half the score.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from nbc.data import Data
from nbc.schema import (
    DAY_COLUMN,
    DISEASE,
    ID,
    LANDMARK,
    MEASURE_VALUES,
    SPARSE_BLOCKS,
    THERAPY,
    TRIAL_MISSING,
    block_columns,
)

__all__ = ["build", "screen_columns", "align", "GROUPS", "DEFAULT_GROUPS", "constant_columns"]

GROUPS = ("patient", "prior", "vitals", "longit", "counts", "sparse", "schedule")

# "counts" earned its place on the real data and the others did not. Added to
# patient+prior+vitals one at a time, measured on 15 folds and then replicated on 25
# folds whose seeds had been used for nothing: counts +0.0024 (17 of 25 folds, t about
# 2.0), schedule -0.0028, sparse -0.0054, longit -0.0136. Those three stay out.
DEFAULT_GROUPS = ("patient", "prior", "vitals", "counts")

# Medication classes the registry ever records. CMCOUNT means something different
# between the two studies because the trial captures all 69 classes; counting only
# these keeps one column that means the same thing in both.
REGISTRY_CMATC = (1, 2, 3, 4, 7, 11, 14, 19, 23, 31, 42, 55, 60)

_ETHNIC_CODES = (1, 2, 3, 97, 98)


def constant_columns(base: pd.DataFrame) -> list[str]:
    """Columns carrying no information in this frame.

    Treats a column that is only zero and blank as uninformative too, so the
    registry-inactive medication classes are caught whichever way they are encoded.
    """
    out = []
    for column in base.columns:
        if column == ID:
            continue
        values = base[column]
        if values.nunique(dropna=False) <= 1:
            out.append(column)
            continue
        if pd.api.types.is_numeric_dtype(values) and values.fillna(0).eq(0).all():
            out.append(column)
    return out


def _visits(table: pd.DataFrame, day: str, values: list[str]) -> pd.DataFrame:
    """One row per patient-day, repeated same-day records reduced to their median."""
    if table.empty or day not in table:
        return pd.DataFrame(columns=[ID, day] + values)
    present = [v for v in values if v in table.columns]
    frame = table.dropna(subset=[day]).copy()
    frame[day] = frame[day].astype(float)
    if frame.empty:
        return pd.DataFrame(columns=[ID, day] + present)
    return frame.groupby([ID, day], as_index=False, sort=True)[present].median()


def _patient_group(base: pd.DataFrame, index: pd.Index) -> pd.DataFrame:
    out = pd.DataFrame(index=index)
    for column in ["AGEGROUP", "MENOSTAT", "STAGEINIT", "STAGEBSL", "META", "LOC"]:
        if column in base:
            out[column] = base[column].to_numpy(float)

    if "HISTGRAD" in base:
        grade = base["HISTGRAD"].where(base["HISTGRAD"].between(1, 4))
        out["HISTGRAD"] = grade.to_numpy(float)
        # Grade 3 and unknown-grade both carried raised hazard in RIBECCA
        # (HR 1.752 and 1.614), so unknown is a level, not only a missing value.
        out["GRADE_HIGH"] = grade.ge(3).eq(True).to_numpy(float)
        out["GRADE_UNKNOWN"] = (~base["HISTGRAD"].between(1, 4)).to_numpy(float)

    sites = [c for c in base.columns if c.startswith("METALOC")]
    for column in sites:
        out[column] = base[column].to_numpy(float)
    if sites:
        out["N_METASITES"] = base[sites].sum(axis=1, min_count=1).to_numpy(float)
        out["ANY_METASITE"] = base[sites].max(axis=1).fillna(0).to_numpy(float)

    for column in [c for c in base.columns if c.startswith("RECSTATUS")]:
        out[column] = base[column].to_numpy(float)
    for column in [c for c in THERAPY if c in base]:
        out[column] = base[column].to_numpy(float)

    if "ETHNIC" in base:
        for code in _ETHNIC_CODES:
            out[f"ETHNIC_{code}"] = base["ETHNIC"].eq(code).to_numpy(float)

    if "STAGEINITDAY" in base:
        since = (-base["STAGEINITDAY"]).clip(lower=0, upper=365 * 40)
        out["DX_LOG_DAYS"] = np.log1p(since).to_numpy(float)
        # De novo stage IV: diagnosed within three months of starting treatment.
        # Shorter diagnosis-to-treatment time tracked worse outcomes in the host
        # team's own SHAP analysis, and these patients have no prior therapy.
        out["DENOVO"] = (base["STAGEINITDAY"] > -90).to_numpy(float)
        # Early relapse, 1-5 years out, was the one masked-block probe that helped
        # in public work (+0.003 C).
        out["EARLY_RELAPSE"] = since.between(365, 365 * 5).to_numpy(float)

    if {"STAGEBSL", "STAGEINIT"} <= set(base.columns):
        out["STAGE_CHANGE"] = (base["STAGEBSL"] - base["STAGEINIT"]).to_numpy(float)
    return out


def _prior_group(data: Data, index: pd.Index) -> pd.DataFrame:
    base, tables = data.base, data.tables
    out = pd.DataFrame(index=index)
    ids = base[ID]

    med = tables.get("PriorMED", pd.DataFrame(columns=[ID]))
    rad = tables.get("PriorRAD", pd.DataFrame(columns=[ID]))
    sur = tables.get("PriorSUR", pd.DataFrame(columns=[ID]))

    def per_patient(frame, column, how):
        if frame.empty or column not in frame:
            return pd.Series(np.nan, index=ids.to_numpy())
        return getattr(frame.groupby(ID)[column], how)().reindex(ids.to_numpy())

    out["PM_N"] = (
        med.groupby(ID).size().reindex(ids.to_numpy()).fillna(0).to_numpy(float)
        if not med.empty
        else 0.0
    )
    out["RAD_N"] = (
        rad.groupby(ID).size().reindex(ids.to_numpy()).fillna(0).to_numpy(float)
        if not rad.empty
        else 0.0
    )
    out["SUR_N"] = (
        sur.groupby(ID).size().reindex(ids.to_numpy()).fillna(0).to_numpy(float)
        if not sur.empty
        else 0.0
    )
    out["ANY_PRIOR_MED"] = (out["PM_N"] > 0).astype(float)

    # --- Treatment-free interval -------------------------------------------------
    # Day 0 is the start of this line, so a prior regimen ending at day -30 means a
    # 30-day gap. PTMEDENDDAY is blanked when the regimen ran past the landmark, so
    # an unknown end is its own state rather than a missing number.
    last_med_end = per_patient(med, "PTMEDENDDAY", "max").to_numpy(float)
    last_rad_end = per_patient(rad, "RADIOENDDAY", "max").to_numpy(float)
    last_sur_day = per_patient(sur, "SURGERYDAY", "max").to_numpy(float)

    stacked = np.vstack([last_med_end, last_rad_end, last_sur_day])
    # A patient with no prior therapy at all has an all-NaN column here, which is the
    # expected state for de novo disease rather than a problem, so the warning is muted.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        any_end = np.nanmax(stacked, axis=0)
    tfi = -any_end  # days between the end of prior therapy and this treatment
    out["TFI_DAYS"] = tfi
    out["TFI_LOG"] = np.log1p(np.clip(tfi, 0, None))
    # The RIBANNA split: 17.9 months median PFS at or under a year, 40.1 above it.
    out["TFI_SHORT"] = np.where(np.isnan(tfi), 0.0, (tfi <= 365).astype(float))
    out["TFI_UNKNOWN"] = np.isnan(tfi).astype(float)

    out["PM_LAST_END"] = last_med_end
    out["PM_FIRST_START"] = per_patient(med, "PTMEDSTARTDAY", "min").to_numpy(float)
    out["PM_LAST_START"] = per_patient(med, "PTMEDSTARTDAY", "max").to_numpy(float)
    out["RAD_LAST_END"] = last_rad_end
    out["SUR_LAST_DAY"] = last_sur_day
    out["PM_ONGOING"] = 0.0
    if not med.empty and "PTMEDENDDAY" in med:
        ongoing = med["PTMEDENDDAY"].isna().groupby(med[ID]).max()
        out["PM_ONGOING"] = ongoing.reindex(ids.to_numpy()).eq(True).to_numpy(float)

    # --- Setting, response, reason -----------------------------------------------
    # PTMEDSET 3 ("other") is the candidate for prior treatment of advanced disease.
    # In RIBECCA that group had median PFS 8.8 months against 21.8 for the untreated,
    # the single largest prognostic division in the trial.
    for value, name in ((1, "ADJUVANT"), (2, "NEOADJUVANT"), (3, "OTHER")):
        if not med.empty and "PTMEDSET" in med:
            flag = med["PTMEDSET"].eq(value).groupby(med[ID]).max()
            out[f"PM_SET_{name}"] = flag.reindex(ids.to_numpy()).eq(True).to_numpy(float)
        else:
            out[f"PM_SET_{name}"] = 0.0

    for value in (1, 2, 3, 4):
        if not med.empty and "PTMEDBRESP" in med:
            flag = med["PTMEDBRESP"].eq(value).groupby(med[ID]).max()
            out[f"PM_BRESP_{value}"] = flag.reindex(ids.to_numpy()).eq(True).to_numpy(float)
        else:
            out[f"PM_BRESP_{value}"] = 0.0
    out["PM_BRESP_WORST"] = per_patient(med, "PTMEDBRESP", "max").to_numpy(float)

    for value in (1, 2):
        if not med.empty and "PTMEDREAS" in med:
            flag = med["PTMEDREAS"].eq(value).groupby(med[ID]).max()
            out[f"PM_REAS_{value}"] = flag.reindex(ids.to_numpy()).eq(True).to_numpy(float)
        else:
            out[f"PM_REAS_{value}"] = 0.0

    if not med.empty and "PTMEDNAM" in med:
        out["PM_NAM_DISTINCT"] = (
            med.groupby(ID)["PTMEDNAM"].nunique().reindex(ids.to_numpy()).fillna(0).to_numpy(float)
        )
    else:
        out["PM_NAM_DISTINCT"] = 0.0

    if not rad.empty and "RADIOLOC" in rad:
        out["RAD_LOC_DISTINCT"] = (
            rad.groupby(ID)["RADIOLOC"].nunique().reindex(ids.to_numpy()).fillna(0).to_numpy(float)
        )
        # Brain irradiation is the one site with an unambiguous published meaning.
        brain = rad["RADIOLOC"].eq(3).groupby(rad[ID]).max()
        out["RAD_BRAIN"] = brain.reindex(ids.to_numpy()).eq(True).to_numpy(float)
    else:
        out["RAD_LOC_DISTINCT"] = 0.0
        out["RAD_BRAIN"] = 0.0

    if not sur.empty and "SURGERYRESIDIS" in sur:
        resid = sur["SURGERYRESIDIS"].eq(1).groupby(sur[ID]).max()
        out["SUR_RESIDUAL"] = resid.reindex(ids.to_numpy()).eq(True).to_numpy(float)
    else:
        out["SUR_RESIDUAL"] = 0.0
    return out


def _measure_summary(data: Data, index: pd.Index, wide: bool) -> pd.DataFrame:
    """Summaries of the repeated measures.

    Means and worst values rather than last values: they depend far less on how many
    visits a patient happened to have, which is the main registry/trial difference.
    """
    columns: dict[str, np.ndarray] = {}
    ids = data.base[ID].to_numpy()

    for name in ("VS", "ECOG", "ECG", "QS1", "QS2"):
        table = data.tables.get(name)
        if table is None:
            continue
        values = [v for v in MEASURE_VALUES[name] if v not in TRIAL_MISSING]
        day = DAY_COLUMN[name]
        visits = _visits(table, day, values)
        if visits.empty:
            continue
        if name == "VS" and {"WEIGHT", "HEIGHT"} <= set(visits.columns):
            height = visits["HEIGHT"].where(visits["HEIGHT"].between(100, 230)) / 100.0
            visits = visits.assign(BMI=visits["WEIGHT"] / height.pow(2))
            values = values + ["BMI"]
        if name == "VS" and {"SYSBP", "DIABP"} <= set(visits.columns):
            visits = visits.assign(PULSE_PRESSURE=visits["SYSBP"] - visits["DIABP"])
            values = values + ["PULSE_PRESSURE"]

        grouped = visits.groupby(ID)
        early = visits[visits[day] <= 14].sort_values([ID, day]).groupby(ID)
        late = visits[visits[day] > 14].groupby(ID)

        for column in values:
            if column not in visits.columns:
                continue
            series = grouped[column]
            columns[f"{name}_{column}_mean"] = series.mean().reindex(ids).to_numpy(float)
            if name == "ECOG" or wide:
                columns[f"{name}_{column}_max"] = series.max().reindex(ids).to_numpy(float)
            if wide:
                columns[f"{name}_{column}_min"] = series.min().reindex(ids).to_numpy(float)
                columns[f"{name}_{column}_last"] = series.last().reindex(ids).to_numpy(float)
                baseline = early[column].first().reindex(ids).to_numpy(float)
                recent = late[column].last().reindex(ids).to_numpy(float)
                columns[f"{name}_{column}_baseline"] = baseline
                columns[f"{name}_{column}_change"] = recent - baseline

    if not columns:
        return pd.DataFrame(index=index)
    return pd.DataFrame(columns, index=index)


def _vitals_group(data: Data, index: pd.Index) -> pd.DataFrame:
    """Worst ECOG and mean systolic BP only.

    These two were the picks that added on plain CV and under stress for both model
    families in published ablations, where whole measure groups cost 0.02 C.
    """
    summary = _measure_summary(data, index, wide=False)
    keep = [c for c in ("ECOG_ECOG_max", "ECOG_ECOG_mean", "VS_SYSBP_mean") if c in summary]
    return summary[keep]


def _counts_group(base: pd.DataFrame, index: pd.Index) -> pd.DataFrame:
    out = pd.DataFrame(index=index)
    for column in ("SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"):
        if column in base:
            out[column] = base[column].to_numpy(float)
    if "AEACNRIB" in base:
        # Dose reduction did not predict worse PFS in RIBANNA; encode presence only.
        out["AEACN_ANY"] = base["AEACNRIB"].notna().to_numpy(float)
    registry = [f"CMATC_{i}" for i in REGISTRY_CMATC if f"CMATC_{i}" in base.columns]
    if registry:
        out["CM_REGISTRY"] = base[registry].fillna(0).sum(axis=1).to_numpy(float)
    return out


def _sparse_group(base: pd.DataFrame, index: pd.Index) -> pd.DataFrame:
    columns: dict[str, np.ndarray] = {}
    for prefix in SPARSE_BLOCKS:
        present = [c for c in block_columns(prefix) if c in base.columns]
        if not present:
            continue
        block = base[present].fillna(0)
        columns[f"{prefix}DISTINCT"] = block.gt(0).sum(axis=1).to_numpy(float)
        logged = np.log1p(block.to_numpy(dtype=float))
        for position, column in enumerate(present):
            columns[column] = logged[:, position]
    if not columns:
        return pd.DataFrame(index=index)
    return pd.DataFrame(columns, index=index)


def _schedule_group(data: Data, index: pd.Index) -> pd.DataFrame:
    """Visit counts and spacing. An artefact of the care setting, not the patient."""
    out = pd.DataFrame(index=index)
    ids = data.base[ID].to_numpy()
    for name in ("VS", "ECOG", "ECG", "QS1", "QS2"):
        table = data.tables.get(name)
        if table is None or table.empty:
            out[f"{name}_N_VISITS"] = 0.0
            continue
        day = DAY_COLUMN[name]
        visits = _visits(table, day, MEASURE_VALUES[name])
        if visits.empty:
            out[f"{name}_N_VISITS"] = 0.0
            continue
        grouped = visits.groupby(ID)[day]
        out[f"{name}_N_VISITS"] = grouped.size().reindex(ids).fillna(0).to_numpy(float)
        out[f"{name}_LAST_DAY"] = grouped.max().reindex(ids).to_numpy(float)
        out[f"{name}_SPAN"] = (grouped.max() - grouped.min()).reindex(ids).to_numpy(float)
    return out


def build(data: Data, groups=DEFAULT_GROUPS) -> pd.DataFrame:
    """Feature matrix for one split, indexed by USUBJID in the order of `base`.

    The column set depends only on the schema and the chosen groups, never on the
    contents of the split, so train and test always align. Dropping uninformative
    columns is a fitted decision and lives in `screen_columns`, which is given the
    training fold alone.
    """
    unknown = set(groups) - set(GROUPS)
    if unknown:
        raise ValueError(f"unknown feature groups: {sorted(unknown)}")

    base = data.base
    index = pd.Index(base[ID], name=ID)
    parts = []

    if "patient" in groups:
        parts.append(_patient_group(base, index))
    if "prior" in groups:
        parts.append(_prior_group(data, index))
    if "vitals" in groups:
        parts.append(_vitals_group(data, index))
    if "longit" in groups:
        parts.append(_measure_summary(data, index, wide=True))
    if "counts" in groups:
        parts.append(_counts_group(base, index))
    if "sparse" in groups:
        parts.append(_sparse_group(base, index))
    if "schedule" in groups:
        parts.append(_schedule_group(data, index))

    if not parts:
        raise ValueError("no feature groups selected")

    features = pd.concat(parts, axis=1).copy()
    features = features.loc[:, ~features.columns.duplicated()]
    features = features.replace([np.inf, -np.inf], np.nan)
    return features.astype(float)


def screen_columns(train_features: pd.DataFrame, *, min_coverage: float = 0.0) -> list[str]:
    """Columns worth keeping, decided on the training fold only.

    Drops anything constant in training, including the medication classes the registry
    never records, which are all-zero in train yet active for trial patients. A model
    fitted on train has never seen them move, so a tree would route trial patients on a
    split it learned nothing about.
    """
    dead = set(constant_columns(train_features))
    keep = []
    for column in train_features.columns:
        if column in dead:
            continue
        if train_features[column].notna().mean() < min_coverage:
            continue
        keep.append(column)
    return keep


def align(features: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Reindex to a fitted column list, adding all-NaN columns for anything absent."""
    missing = [c for c in columns if c not in features.columns]
    if missing:
        filler = pd.DataFrame(np.nan, index=features.index, columns=missing)
        features = pd.concat([features, filler], axis=1)
    return features[columns]
