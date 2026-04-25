"""YAML configuration loader with validation and merging."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from src.utils.paths import PROJECT_ROOT


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load a YAML configuration file.

    If no path is provided, loads the default config.
    Validates required top-level keys are present.

    Args:
        config_path: Path to a YAML config file. Relative paths are
            resolved from the project root.

    Returns:
        Configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If required keys are missing.
    """
    if config_path is None:
        config_path = str(PROJECT_ROOT / "config" / "default.yaml")

    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, "r") as f:
        cfg = yaml.safe_load(f)

    _validate_config(cfg)
    return cfg


def _validate_config(cfg: Dict[str, Any]) -> None:
    """Ensure all required top-level sections exist."""
    required = [
        "universe", "dates", "signals", "portfolio",
        "costs", "backtest", "analysis", "output",
    ]
    missing = [k for k in required if k not in cfg]
    if missing:
        raise ValueError(f"Config missing required sections: {missing}")


def get_nested(cfg: Dict[str, Any], dotpath: str, default: Any = None) -> Any:
    """Retrieve a nested config value using dot notation.

    Example:
        get_nested(cfg, "portfolio.top_n", 20)
    """
    keys = dotpath.split(".")
    val = cfg
    for k in keys:
        if isinstance(val, dict):
            val = val.get(k, default)
        else:
            return default
    return val
