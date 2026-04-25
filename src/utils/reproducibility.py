"""Reproducibility utilities — seed management and determinism checks."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict

import numpy as np


def set_global_seed(seed: int) -> None:
    """Set the global numpy random seed for reproducibility."""
    np.random.seed(seed)


def get_rng(seed: int) -> np.random.Generator:
    """Return an independent random generator with the given seed.

    Using independent generators prevents cross-contamination between
    experiments while keeping each one deterministic.
    """
    return np.random.default_rng(seed)


def compute_config_hash(cfg: Dict[str, Any]) -> str:
    """Compute a stable SHA-256 hash of a configuration dictionary.

    Useful for cache-busting and verifying that two runs used
    identical settings.
    """
    serialized = json.dumps(cfg, sort_keys=True, default=str)
    return hashlib.sha256(serialized.encode()).hexdigest()[:16]


def verify_determinism(
    func,
    *args,
    seed: int = 42,
    n_checks: int = 2,
    **kwargs,
) -> bool:
    """Run *func* multiple times under the same seed and verify outputs match.

    Args:
        func: Callable that accepts (*args, **kwargs) and returns a
            pandas DataFrame or numpy array.
        seed: Seed to use for each run.
        n_checks: Number of repetitions to compare.

    Returns:
        True if all runs produce identical results.
    """
    results = []
    for _ in range(n_checks):
        rng = get_rng(seed)
        result = func(*args, rng=rng, **kwargs)
        results.append(result)

    reference = results[0]
    for other in results[1:]:
        if hasattr(reference, "equals"):
            if not reference.equals(other):
                return False
        else:
            if not np.array_equal(reference, other):
                return False
    return True
