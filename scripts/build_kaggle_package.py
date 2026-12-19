"""Build the two folders the Kaggle API uploads: the code dataset and the notebook.

The scored notebook runs with internet disabled, so `nbc` cannot be installed at run
time. It has to arrive as an attached Kaggle dataset. This script assembles that
dataset from `src/nbc`, and a script-type kernel that imports it, so both can be pushed
with `kaggle datasets version` and `kaggle kernels push`.

Usage:  python3 scripts/build_kaggle_package.py <kaggle-username> [outdir] [variant]
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET_SLUG = "nbc-novartis-breastcancer"
KERNEL_SLUG = "novartis-bc-nbc-baseline"
# One kernel per variant keeps each probe's run log and submission separately inspectable.
KERNEL_SLUGS = {"baseline": KERNEL_SLUG}


def build(user: str, out: Path, variant: str = "baseline") -> tuple[Path, Path]:
    data_dir, kernel_dir = out / "dataset", out / "kernel"
    for directory in (data_dir, kernel_dir):
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True)

    # Source only. Bytecode caches would bloat the upload and can go stale.
    #
    # The extra `package/` level is not cosmetic. The Kaggle API uploads a directory as
    # a zip and Kaggle unpacks it one level on mount, so a bare `nbc/` arrives with its
    # modules loose at the dataset root and `import nbc` fails. Wrapping it means the
    # level that gets stripped is the wrapper, and `nbc/` survives as a package.
    shutil.copytree(
        ROOT / "src" / "nbc",
        data_dir / "package" / "nbc",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    (data_dir / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "title": "nbc novartis breastcancer",
                "id": f"{user}/{DATASET_SLUG}",
                "licenses": [{"name": "CC0-1.0"}],
            },
            indent=2,
        )
        + "\n"
    )

    entry = (ROOT / "notebooks" / "kaggle_submission.py").read_text()
    marker = 'VARIANT = "baseline"'
    if marker not in entry:
        raise RuntimeError("kaggle_submission.py no longer declares VARIANT")
    (kernel_dir / "run.py").write_text(entry.replace(marker, f'VARIANT = "{variant}"', 1))
    (kernel_dir / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": f"{user}/{KERNEL_SLUGS.get(variant, f'novartis-bc-nbc-{variant}')}",
                "title": f"novartis bc nbc {variant}",
                "code_file": "run.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": True,
                "enable_gpu": False,
                "enable_tpu": False,
                # The competition requires this off, and the scored run enforces it.
                "enable_internet": False,
                "dataset_sources": [f"{user}/{DATASET_SLUG}"],
                "competition_sources": ["novartis-breastcancer"],
                "kernel_sources": [],
            },
            indent=2,
        )
        + "\n"
    )
    return data_dir, kernel_dir


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: build_kaggle_package.py <kaggle-username> [outdir]")
    variant = sys.argv[3] if len(sys.argv) > 3 else "baseline"
    target = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "data" / "kaggle_package"
    for path in build(sys.argv[1], target, variant):
        files = sorted(p.name for p in path.iterdir())
        print(f"{path}  ->  {files}")
