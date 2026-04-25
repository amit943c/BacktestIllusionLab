"""Signal factory — batch generation driven by configuration."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

from src.signals.base import Signal
from src.signals.generators import SIGNAL_REGISTRY
from src.utils.logging import get_logger

logger = get_logger(__name__)


def generate_signals(
    prices: pd.DataFrame,
    cfg: Dict[str, Any],
) -> List[Signal]:
    """Generate a batch of signals according to the config.

    Each signal receives a unique, deterministic seed derived from
    the base seed and its ordinal position, ensuring full
    reproducibility across runs.

    Args:
        prices: Adjusted close price DataFrame.
        cfg: Full configuration dictionary.

    Returns:
        List of Signal objects with metadata.
    """
    sig_cfg = cfg["signals"]
    num_strategies = sig_cfg["num_strategies"]
    base_seed = sig_cfg["base_seed"]
    type_specs = sig_cfg["types"]

    allocation = _allocate_types(type_specs, num_strategies)
    signals: List[Signal] = []
    signal_id = 0

    for spec, count in allocation:
        name = spec["name"]
        params = spec.get("params", {})
        gen_func = SIGNAL_REGISTRY.get(name)

        if gen_func is None:
            logger.warning(f"Unknown signal type '{name}' — skipping.")
            continue

        for i in range(count):
            seed = base_seed + signal_id
            sig = gen_func(prices, signal_id=signal_id, seed=seed, **params)
            signals.append(sig)
            signal_id += 1

    logger.info(
        f"Generated {len(signals)} signals across "
        f"{len(type_specs)} types."
    )
    return signals


def _allocate_types(
    type_specs: List[Dict[str, Any]],
    total: int,
) -> List[tuple]:
    """Distribute *total* strategies across types by weight.

    Returns list of (spec, count) tuples.  Rounding remainders are
    assigned to the first type to keep the total exact.
    """
    weights = [s.get("weight", 1.0) for s in type_specs]
    w_sum = sum(weights)
    counts = [int(total * w / w_sum) for w in weights]

    remainder = total - sum(counts)
    for i in range(remainder):
        counts[i % len(counts)] += 1

    return list(zip(type_specs, counts))
