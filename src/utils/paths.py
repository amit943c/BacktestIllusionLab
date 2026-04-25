"""Path management and directory creation utilities."""

from pathlib import Path
from typing import Dict


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def get_project_paths() -> Dict[str, Path]:
    """Return a dictionary of all standard project paths."""
    return {
        "root": PROJECT_ROOT,
        "config": PROJECT_ROOT / "config",
        "data_raw": PROJECT_ROOT / "data" / "raw",
        "data_processed": PROJECT_ROOT / "data" / "processed",
        "charts": PROJECT_ROOT / "outputs" / "charts",
        "tables": PROJECT_ROOT / "outputs" / "tables",
        "reports": PROJECT_ROOT / "outputs" / "reports",
        "notebooks": PROJECT_ROOT / "notebooks",
    }


def ensure_output_dirs() -> None:
    """Create all output directories if they do not exist."""
    for key, path in get_project_paths().items():
        if key in ("charts", "tables", "reports", "data_processed"):
            path.mkdir(parents=True, exist_ok=True)
