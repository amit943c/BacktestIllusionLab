"""Validation helpers for backtest integrity and data quality."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


def check_no_lookahead(
    signal_dates: pd.DatetimeIndex,
    trade_dates: pd.DatetimeIndex,
    min_delay_days: int = 1,
) -> bool:
    """Verify that every trade date is at least *min_delay_days* after its signal date.

    Returns True if no lookahead bias is detected.
    """
    if len(signal_dates) != len(trade_dates):
        logger.error("Signal and trade date arrays differ in length.")
        return False
    deltas = (trade_dates - signal_dates).days
    violations = (deltas < min_delay_days).sum()
    if violations > 0:
        logger.error(
            f"Lookahead bias detected: {violations} trades executed "
            f"less than {min_delay_days} day(s) after signal."
        )
        return False
    return True


def check_rebalance_timing(
    rebalance_dates: pd.DatetimeIndex,
    freq: str = "weekly",
) -> bool:
    """Validate that rebalance dates follow the expected frequency."""
    if len(rebalance_dates) < 2:
        return True

    deltas = np.diff(rebalance_dates).astype("timedelta64[D]").astype(int)

    if freq == "weekly":
        expected_min, expected_max = 4, 10
    elif freq == "monthly":
        expected_min, expected_max = 20, 35
    else:
        return True

    outliers = ((deltas < expected_min) | (deltas > expected_max)).sum()
    if outliers > len(deltas) * 0.1:
        logger.warning(
            f"Rebalance timing irregular: {outliers}/{len(deltas)} intervals "
            f"outside [{expected_min}, {expected_max}] day range."
        )
        return False
    return True


def check_data_quality(
    prices: pd.DataFrame,
    max_missing_pct: float = 0.3,
    min_observations: int = 100,
) -> List[str]:
    """Return list of tickers that pass quality filters.

    Drops columns with excessive missing data or insufficient history.
    """
    valid = []
    for col in prices.columns:
        series = prices[col].dropna()
        missing_pct = 1 - len(series) / len(prices)
        if missing_pct > max_missing_pct:
            continue
        if len(series) < min_observations:
            continue
        valid.append(col)

    dropped = len(prices.columns) - len(valid)
    if dropped:
        logger.info(f"Data quality filter dropped {dropped} tickers.")
    return valid


def check_returns_sanity(
    returns: pd.DataFrame,
    max_daily_return: float = 0.5,
) -> pd.DataFrame:
    """Clip extreme daily returns that likely indicate data errors."""
    clipped = returns.clip(-max_daily_return, max_daily_return)
    n_clipped = ((returns - clipped).abs() > 0).sum().sum()
    if n_clipped:
        logger.warning(f"Clipped {n_clipped} extreme return observations.")
    return clipped
