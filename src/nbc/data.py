"""Loading the competition tables.

Reads whatever files exist at run time, so the same code works on the 6 placeholder
test rows during interactive development and on the ~920 hidden patients at rerun.
Nothing here hardcodes a row count or an identifier.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from nbc.schema import ID, LANDMARK, TABLES, TARGETS

__all__ = ["Data", "find_root", "load"]


@dataclass
class Data:
    """One row per patient in `base`, plus the long tables keyed on USUBJID."""

    base: pd.DataFrame
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)

    @property
    def ids(self) -> pd.Index:
        return pd.Index(self.base[ID])

    def subset(self, ids) -> "Data":
        keep = pd.Index(ids)
        base = self.base[self.base[ID].isin(keep)].reset_index(drop=True)
        tables = {
            name: table[table[ID].isin(keep)].reset_index(drop=True)
            for name, table in self.tables.items()
        }
        return Data(base, tables)

    def copy(self) -> "Data":
        return Data(self.base.copy(), {k: v.copy() for k, v in self.tables.items()})


def find_root(default: str | None = None) -> Path:
    """Directory holding train.csv: $NBC_DATA, an explicit default, ./data, or Kaggle."""
    candidates: list[Path] = []
    if os.environ.get("NBC_DATA"):
        candidates.append(Path(os.environ["NBC_DATA"]))
    if default:
        candidates.append(Path(default))
    here = Path(__file__).resolve().parent.parent.parent
    candidates += [here / "data", Path.cwd() / "data"]
    kaggle = Path("/kaggle/input")
    if kaggle.is_dir():
        candidates += sorted(p.parent for p in kaggle.rglob("train.csv"))
    for candidate in candidates:
        if (candidate / "train.csv").is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "competition data not found; set NBC_DATA or attach the competition input"
    )


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={ID: "string"})


def load(split: str = "train", root: str | Path | None = None) -> Data:
    """Load one split. Missing long tables become empty frames with the right key."""
    root = Path(root) if root is not None else find_root()
    base = _read(root / f"{split}.csv")
    if not base[ID].is_unique:
        raise ValueError(f"{split}.csv has duplicate {ID} values")

    tables: dict[str, pd.DataFrame] = {}
    for name in TABLES:
        path = root / split / f"{name}.csv"
        if path.is_file():
            table = _read(path)
            unknown = set(table[ID]) - set(base[ID])
            if unknown:
                raise ValueError(f"{split}/{name}.csv references {len(unknown)} unknown ids")
            tables[name] = table
        else:
            tables[name] = pd.DataFrame({ID: pd.Series(dtype="string")})

    data = Data(base, tables)
    check_landmark(data, split)
    return data


def check_landmark(data: Data, split: str = "train") -> None:
    """Every feature day must be <= 99 and every PROGRESSDAY > 99.

    Cheap insurance against a silently different rerun file. Run on both splits.
    """
    for name, table in data.tables.items():
        if table.empty:
            continue
        days = table.filter(regex="DAY$")
        if days.empty:
            continue
        worst = days.to_numpy(dtype="float64")
        if (worst > LANDMARK).any():
            raise ValueError(f"{split}/{name}.csv has a day past the Day-{LANDMARK} landmark")

    base_days = data.base.filter(regex="DAY$").drop(columns=TARGETS[1:], errors="ignore")
    for column in base_days.columns:
        if column in TARGETS:
            continue
        values = base_days[column].to_numpy(dtype="float64")
        if (values > LANDMARK).any():
            raise ValueError(f"{split}.csv column {column} has a day past the landmark")

    if TARGETS[1] in data.base.columns:
        progressday = data.base[TARGETS[1]].to_numpy(dtype="float64")
        if not (progressday > LANDMARK).all():
            raise ValueError(f"{split}.csv has PROGRESSDAY <= {LANDMARK}")
