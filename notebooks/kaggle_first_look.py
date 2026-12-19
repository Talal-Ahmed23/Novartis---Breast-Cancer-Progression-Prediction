"""First real measurement, to be pasted into one Kaggle notebook cell.

Self-contained on purpose: no imports beyond numpy and pandas, which Kaggle already
has, and no dependency on the `nbc` package. Nothing here is a model. It answers the
questions in docs/competition-brief.md section 12 that can only be answered against the
real files, and it prints answers rather than writing anything out.

Paste the whole file into one cell of a notebook attached to the competition, run it,
and paste the printed output back. Everything it prints is an aggregate -- counts,
rates and C-indices -- never a patient row, so the output is safe to copy into a chat
without moving competition data anywhere.
"""

import os

import numpy as np
import pandas as pd

import sys

# Kaggle mounts the competition here; pass a path to run it on a local copy.
ROOT = sys.argv[1] if len(sys.argv) > 1 else "/kaggle/input/novartis-breastcancer"
ID = "USUBJID"
LANDMARK = 99


# ---------------------------------------------------------------- the metric


def cindex(time, event, risk):
    """Harrell's C, by the competition's stated pair rules. O(n^2) but n is small."""
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int).astype(bool)
    risk = np.asarray(risk, dtype=float)
    keep = ~np.isnan(risk)
    time, event, risk = time[keep], event[keep], risk[keep]
    if len(time) < 2:
        return float("nan")

    earlier = time[:, None] < time[None, :]
    tied = time[:, None] == time[None, :]
    permissible = event[:, None] & (earlier | (tied & ~event[None, :]))
    i, j = np.nonzero(permissible)
    if len(i) == 0:
        return float("nan")
    correct = (risk[i] > risk[j]).sum() + 0.5 * (risk[i] == risk[j]).sum()
    return float(correct / len(i))


def domain_score(base, risk):
    """The competition score: mean of the per-stratum C-indices."""
    parts = {}
    for study in sorted(base["STUDYTYPE"].dropna().unique()):
        mask = (base["STUDYTYPE"] == study).to_numpy()
        parts[int(study)] = cindex(
            base.loc[mask, "PROGRESSDAY"], base.loc[mask, "PROGRESS"], risk[mask]
        )
    return parts


# ---------------------------------------------------------------- load


def load(split):
    """The long tables live in a subdirectory named after the split."""
    base = pd.read_csv(f"{ROOT}/{split}.csv")
    tables = {}
    for name in ("VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"):
        path = os.path.join(ROOT, split, f"{name}.csv")
        if os.path.isfile(path):
            tables[name] = pd.read_csv(path)
    return base, tables


print("=== files ===")
for root, _, names in os.walk(ROOT):
    for entry in sorted(names):
        full = os.path.join(root, entry)
        rel = os.path.relpath(full, ROOT)
        print(f"  {rel:<28} {os.path.getsize(full) / 1e6:8.2f} MB")

train, train_tables = load("train")
test, test_tables = load("test")
print(f"\ntrain {train.shape}  test {test.shape}")
print("long tables found:", sorted(train_tables))


# ---------------------------------------------------------------- 1. schema reality check

print("\n=== 1. schema ===")
print(f"train columns {train.shape[1]}, test columns {test.shape[1]}")
print("in train and not test:", sorted(set(train.columns) - set(test.columns)))
print("in test and not train:", sorted(set(test.columns) - set(train.columns)))

constant = [c for c in train.columns if train[c].nunique(dropna=True) <= 1]
print(f"\nconstant in train: {len(constant)}")
print("  ", constant[:12], "..." if len(constant) > 12 else "")
alive_in_test = [c for c in constant if c in test and test[c].nunique(dropna=True) > 1]
print(f"constant in train but ALIVE in test: {len(alive_in_test)}")
print("  ", alive_in_test)

print("\nSTUDYTYPE:")
print("  train:", train["STUDYTYPE"].value_counts(dropna=False).to_dict())
print("  test :", test["STUDYTYPE"].value_counts(dropna=False).to_dict())


# ---------------------------------------------------------------- 2. the target

print("\n=== 2. target ===")
print(f"PROGRESS rate      {train['PROGRESS'].mean():.4f}")
print(f"PROGRESSDAY min    {train['PROGRESSDAY'].min():.0f}  (landmark is {LANDMARK})")
print(f"PROGRESSDAY median {train['PROGRESSDAY'].median():.0f}")
print(f"PROGRESSDAY max    {train['PROGRESSDAY'].max():.0f}")
print(f"below landmark     {(train['PROGRESSDAY'] <= LANDMARK).sum()}  (should be 0)")

for name, table in train_tables.items():
    day = [c for c in table.columns if c.endswith("DAY") or c == "QSDAY"]
    if not day:
        continue
    worst = table[day[0]].max()
    print(f"  {name:<9} max {day[0]} = {worst:.0f}")


# ---------------------------------------------------------------- 3. masked columns

print("\n=== 3. masked columns, positive rates ===")
print("RECSTATUS (RIBECCA: ER 99.0%, PgR 80.3%, HER2 0.0%)")
for column in sorted(c for c in train.columns if c.startswith("RECSTATUS")):
    rate = train[column].mean()
    missing = train[column].isna().mean()
    print(f"  {column:<12} positive {rate:7.4f}   missing {missing:6.4f}")

print("\nMETALOC (RIBECCA: bone ~65-72%, brain ~1-2%, liver ~26-31%)")
for column in sorted(c for c in train.columns if c.startswith("METALOC")):
    rate = train[column].mean()
    print(f"  {column:<12} positive {rate:7.4f}")

print("\nHISTGRAD:", train["HISTGRAD"].value_counts(dropna=False).sort_index().to_dict())
if "ETHNIC" in train:
    print("ETHNIC  :", train["ETHNIC"].value_counts(dropna=False).to_dict())


# ---------------------------------------------------------------- 4. univariate signal

print("\n=== 4. univariate C-index, registry patients ===")
print("(0.5 is a coin flip; sign tells you which direction the column points)")

registry = train[train["STUDYTYPE"] == 2] if (train["STUDYTYPE"] == 2).any() else train
candidates = sorted(
    [c for c in train.columns if c.startswith(("METALOC", "RECSTATUS", "THERAPY"))]
    + [c for c in ("HISTGRAD", "AGEGROUP", "MENOSTAT", "STAGEBSL", "META", "LOC") if c in train]
)
rows = []
for column in candidates:
    values = registry[column].to_numpy(float)
    if np.all(np.isnan(values)) or np.nanstd(values) == 0:
        continue
    score = cindex(registry["PROGRESSDAY"], registry["PROGRESS"], np.nan_to_num(values, nan=0.0))
    rows.append((column, score, abs(score - 0.5)))
for column, score, _ in sorted(rows, key=lambda r: -r[2])[:15]:
    print(f"  {column:<14} C = {score:.4f}")


# ---------------------------------------------------------------- 5. prior therapy

print("\n=== 5. prior therapy ===")
med = train_tables.get("PriorMED")
if med is not None and "PTMEDSET" in med:
    print("PTMEDSET:", med["PTMEDSET"].value_counts(dropna=False).sort_index().to_dict())
    for value in sorted(med["PTMEDSET"].dropna().unique()):
        flag = med.loc[med["PTMEDSET"] == value, ID].unique()
        indicator = registry[ID].isin(flag).to_numpy(float)
        if indicator.std() == 0:
            continue
        score = cindex(registry["PROGRESSDAY"], registry["PROGRESS"], indicator)
        print(f"  PTMEDSET == {int(value)}: {indicator.mean():.4f} of patients, C = {score:.4f}")

    any_prior = registry[ID].isin(med[ID].unique()).to_numpy(float)
    print(f"  any prior medication: {any_prior.mean():.4f} of patients")
    if any_prior.std() > 0:
        print(f"  C = {cindex(registry['PROGRESSDAY'], registry['PROGRESS'], any_prior):.4f}")


# ---------------------------------------------------------------- 6. the literature prior

print("\n=== 6. literature prior (RIBECCA published coefficients, nothing fitted) ===")

LOG_HR = {
    "PGR_NEGATIVE": np.log(1.442),
    "ECOG_1_2": np.log(1.606),
    "GRADE_3": np.log(1.752),
    "GRADE_UNKNOWN": np.log(1.614),
    "BONE_AND_VISCERAL": np.log(1.470),
    "NO_PRIOR_ADVANCED_THERAPY": np.log(0.669),
}

receptors = sorted(c for c in train.columns if c.startswith("RECSTATUS"))
sites = sorted(c for c in train.columns if c.startswith("METALOC"))
pgr = min(receptors, key=lambda c: abs(train[c].mean() - 0.803)) if receptors else None
site_rate = {c: train[c].mean() for c in sites}
bone = max(site_rate, key=site_rate.get) if site_rate else None
brain = min(site_rate, key=site_rate.get) if site_rate else None
visceral = [c for c in sites if c not in (bone, brain)]
print(f"resolved from prevalence: PgR={pgr}  bone={bone}  brain={brain}")

terms = pd.DataFrame(0.0, index=registry.index, columns=list(LOG_HR))
if pgr:
    terms["PGR_NEGATIVE"] = registry[pgr].fillna(1).eq(0).astype(float)
ecog = train_tables.get("ECOG")
if ecog is not None and {"ECOG", "ECOGDAY"} <= set(ecog.columns):
    first = (
        ecog.dropna(subset=["ECOG"]).sort_values([ID, "ECOGDAY"]).groupby(ID)["ECOG"].first()
    )
    terms["ECOG_1_2"] = registry[ID].map(first).fillna(0).ge(1).astype(float).to_numpy()
known = registry["HISTGRAD"].between(1, 4)
terms["GRADE_3"] = (known & registry["HISTGRAD"].ge(3)).astype(float)
terms["GRADE_UNKNOWN"] = (~known).astype(float)
if bone:
    has_bone = registry[bone].fillna(0).gt(0)
    has_other = registry[visceral].fillna(0).max(axis=1).gt(0) if visceral else False
    terms["BONE_AND_VISCERAL"] = (has_bone & has_other).astype(float)
seen = np.zeros(len(registry), dtype=bool)
for name in ("PriorMED", "PriorRAD", "PriorSUR"):
    table = train_tables.get(name)
    if table is not None and ID in table.columns:
        seen |= registry[ID].isin(table[ID].unique()).to_numpy()
terms["NO_PRIOR_ADVANCED_THERAPY"] = (~seen).astype(float)

print("\nterm prevalence and its own C-index:")
for column in terms.columns:
    share = terms[column].mean()
    if terms[column].std() == 0:
        print(f"  {column:<28} {share:6.4f} of patients   (constant, no C)")
        continue
    own = cindex(registry["PROGRESSDAY"], registry["PROGRESS"], terms[column].to_numpy())
    print(f"  {column:<28} {share:6.4f} of patients   C = {own:.4f}")

score = terms.to_numpy() @ np.array([LOG_HR[c] for c in terms.columns])
combined = cindex(registry["PROGRESSDAY"], registry["PROGRESS"], score)
print(f"\nliterature prior, combined, registry C = {combined:.4f}")
print("For reference: the host team's own best PFS model reached 0.728 (IPCW, 40")
print("features, fitted). A fixed six-coefficient score is not expected to match it.")
print("What matters is whether each term points the way the paper says it should.")
