"""Column inventory for the competition tables.

Taken from the Data page. The counts are asserted in tests, so if the real files
disagree the tests fail loudly rather than the pipeline failing quietly at rerun.
"""

from __future__ import annotations

ID = "USUBJID"
TARGETS = ["PROGRESS", "PROGRESSDAY"]
LANDMARK = 99

# Long tables and the day column each is keyed on.
DAY_COLUMN = {
    "VS": "VSTESTDAY",
    "ECOG": "ECOGDAY",
    "ECG": "ECGDAY",
    "QS1": "QSDAY",
    "QS2": "QSDAY",
    "PriorMED": "PTMEDSTARTDAY",
    "PriorRAD": "RADIOSTARTDAY",
    "PriorSUR": "SURGERYDAY",
}
MEASURE_TABLES = ("VS", "ECOG", "ECG", "QS1", "QS2")
PRIOR_TABLES = ("PriorMED", "PriorRAD", "PriorSUR")
TABLES = MEASURE_TABLES + PRIOR_TABLES

MEASURE_VALUES = {
    "VS": ["HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"],
    "ECOG": ["ECOG"],
    "ECG": ["QTCFTIME", "QTINTERV", "QTINTERCAT", "QRSINTERV", "PRINTERV", "RRINTERV", "EGHEARTRAT"],
    "QS1": ["SCORE1", "SCORE2", "SCORE3"],
    "QS2": ["SCORE4", "SCORE5"],
}
PRIOR_COLUMNS = {
    "PriorMED": ["PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"],
    "PriorRAD": ["RADIOSTARTDAY", "RADIOENDDAY", "RADIOSET", "RADIOLOC"],
    "PriorSUR": ["SURGERYDAY", "SURGERYRESIDIS"],
}

# Never usable: always missing for STUDYTYPE = 1, so a model fitted on the registry
# would learn a coefficient that cannot transfer to half the test set.
TRIAL_MISSING = ("QRSINTERV", "PRINTERV")

# Masked count families: the recorded total, then the category prefixes that sum to it.
COUNT_FAMILIES = {
    "SAECOUNT": ("SAESOC_", "SAEHLG_"),
    "CTCCOUNT": ("CTCSOC_", "CTCHLG_"),
    "MHCOUNT": ("MHSOC_", "MHHLG_"),
    "CMCOUNT": ("CMATC_",),
}

# Indices that the de-identification dropped from otherwise contiguous ranges.
_ABSENT = {"SAEHLG_": (13, 22), "CMATC_": (65,)}
_BLOCK_RANGE = {
    "SAESOC_": 17,
    "SAEHLG_": 41,
    "CTCSOC_": 17,
    "CTCHLG_": 25,
    "MHSOC_": 24,
    "MHHLG_": 72,
    "CMATC_": 70,
}


def block_columns(prefix: str) -> list[str]:
    """Column names of one masked category block, skipping the absent indices."""
    absent = set(_ABSENT.get(prefix, ()))
    return [f"{prefix}{i}" for i in range(1, _BLOCK_RANGE[prefix] + 1) if i not in absent]


SPARSE_BLOCKS = tuple(_BLOCK_RANGE)

DEMOGRAPHIC = ["STUDYTYPE", "ETHNIC", "MENOSTAT", "AGEGROUP"]
DISEASE = (
    ["STAGEINIT", "STAGEBSL", "STAGEINITDAY", "META", "LOC"]
    + [f"METALOC{i}" for i in range(1, 7)]
    + [f"RECSTATUS{i}" for i in range(1, 4)]
    + ["HISTGRAD"]
)
THERAPY = [f"THERAPY{i}" for i in range(1, 6)]
COUNTS = ["SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"]


def patient_columns(with_targets: bool = True) -> list[str]:
    """Every column of train.csv / test.csv, in file order."""
    columns = [ID] + DEMOGRAPHIC + DISEASE + ["AEACNRIB"]
    for total, prefixes in COUNT_FAMILIES.items():
        columns.append(total)
        for prefix in prefixes:
            columns.extend(block_columns(prefix))
    columns += THERAPY
    if with_targets:
        columns += TARGETS
    return columns


# Documented on the Data page: 295 columns in train including USUBJID, 293 in test.
N_TRAIN_COLUMNS = 295
N_TEST_COLUMNS = 293
