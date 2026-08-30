"""Centralized filesystem paths for ST-GPA.

Every location resolves to a sensible default under the repository root and can be
overridden with an environment variable, so the code runs unchanged on any machine.

Environment overrides:
    ST_GPA_DATA         curated preprocessed datasets (tracked in git)
    ST_GPA_OUTPUT       generated results / figures (gitignored)
    ST_GPA_LOGS         training logs (gitignored)
    ST_GPA_CHECKPOINTS  model checkpoints (gitignored)
"""

from __future__ import annotations

import os
from pathlib import Path

# Package dir (.../ST-GPA/st_gpa) and repo root (.../ST-GPA).
PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent


def _env_path(var: str, default: Path) -> Path:
    value = os.environ.get(var)
    return Path(value).expanduser().resolve() if value else default


# Curated, preprocessed datasets committed to the repo: data/<Dataset>/<name>.npz
DATA_DIR = _env_path("ST_GPA_DATA", REPO_ROOT / "data")

# Generated artifacts (all gitignored).
OUTPUT_DIR = _env_path("ST_GPA_OUTPUT", REPO_ROOT / "outputs")
LOG_DIR = _env_path("ST_GPA_LOGS", REPO_ROOT / "logs")
CHECKPOINT_DIR = _env_path("ST_GPA_CHECKPOINTS", REPO_ROOT / "checkpoints")


def dataset_dir(name: str) -> Path:
    """Directory holding the preprocessed files for dataset ``name`` (e.g. ``CoraML``)."""
    return DATA_DIR / name


def ensure_output_dirs() -> None:
    """Create the gitignored artifact directories if they do not yet exist."""
    for directory in (OUTPUT_DIR, LOG_DIR, CHECKPOINT_DIR):
        directory.mkdir(parents=True, exist_ok=True)
