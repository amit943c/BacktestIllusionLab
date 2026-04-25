"""Portfolio construction — top-N selection, equal weighting, rebalance logic."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


def build_rebalance_dates(
    dates: pd.DatetimeIndex,
    freq: str = "weekly",
    day: str = "Friday",
) -> pd.DatetimeIndex:
    """Select rebalance dates from the trading calendar.

    Args:
        dates: Full set of trading dates.
        freq: 'weekly' or 'monthly'.
        day: Day of the week for weekly rebalance.

    Returns:
        DatetimeIndex of rebalance dates.
    """
    if freq == "weekly":
        day_num = {
            "Monday": 0, "Tuesday": 1, "Wednesday": 2,
            "Thursday": 3, "Friday": 4,
        }.get(day, 4)
        mask = dates.dayofweek == day_num
        rebal_dates = dates[mask]
    elif freq == "monthly":
        # last trading day of each month
        df = pd.Series(dates, index=dates)
        rebal_dates = df.groupby([df.index.year, df.index.month]).last().values
        rebal_dates = pd.DatetimeIndex(rebal_dates)
    else:
        raise ValueError(f"Unsupported rebalance frequency: {freq}")

    return rebal_dates


def select_top_n(
    signal_row: pd.Series,
    n: int,
    ascending: bool = False,
) -> List[str]:
    """Select the top *n* tickers from a cross-sectional signal row.

    Args:
        signal_row: Series with ticker index and signal scores.
        n: Number of stocks to select.
        ascending: If True, select lowest scores (useful for short signals).

    Returns:
        List of selected ticker symbols.
    """
    valid = signal_row.dropna()
    if len(valid) < n:
        n = len(valid)
    if ascending:
        return valid.nsmallest(n).index.tolist()
    return valid.nlargest(n).index.tolist()


def equal_weight_portfolio(tickers: List[str]) -> Dict[str, float]:
    """Return equal-weight allocation for a list of tickers."""
    if not tickers:
        return {}
    w = 1.0 / len(tickers)
    return {t: w for t in tickers}


def compute_portfolio_weights(
    signal: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
    top_n: int,
    weighting: str = "equal",
) -> pd.DataFrame:
    """Build a weight matrix aligned to rebalance dates.

    Args:
        signal: DataFrame of signal scores (dates × tickers).
        rebalance_dates: Dates on which the portfolio is rebalanced.
        top_n: Number of stocks to hold.
        weighting: Weighting scheme ('equal' supported).

    Returns:
        DataFrame of portfolio weights at each rebalance date.
    """
    available_dates = signal.index.intersection(rebalance_dates)
    records = []

    for dt in available_dates:
        row = signal.loc[dt]
        selected = select_top_n(row, top_n)
        if weighting == "equal":
            weights = equal_weight_portfolio(selected)
        else:
            weights = equal_weight_portfolio(selected)
        weights["_date"] = dt
        records.append(weights)

    if not records:
        return pd.DataFrame()

    weights_df = pd.DataFrame(records).set_index("_date")
    weights_df = weights_df.fillna(0.0)
    weights_df.index.name = "date"
    return weights_df


def compute_turnover(
    weights: pd.DataFrame,
) -> pd.Series:
    """Compute one-way turnover at each rebalance.

    Turnover is defined as sum of absolute weight changes / 2,
    which represents the fraction of the portfolio traded.
    """
    if len(weights) < 2:
        return pd.Series(dtype=float)

    all_cols = weights.columns
    aligned = weights.reindex(columns=all_cols, fill_value=0.0)
    diffs = aligned.diff().iloc[1:]
    turnover = diffs.abs().sum(axis=1) / 2
    turnover.name = "turnover"
    return turnover
