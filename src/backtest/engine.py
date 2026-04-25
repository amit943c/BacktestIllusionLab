"""Backtest engine — no-lookahead portfolio simulation with costs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from src.portfolio.construction import build_rebalance_dates, compute_portfolio_weights
from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class BacktestResult:
    """Container for a single strategy's backtest output."""

    signal_id: int
    signal_type: str
    seed: int

    # time series
    equity_curve: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    daily_returns: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    gross_returns: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    turnover: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))

    # scalar metrics (populated by metrics module)
    metrics: Dict[str, float] = field(default_factory=dict)


def run_backtest(
    signal_scores: pd.DataFrame,
    returns: pd.DataFrame,
    cfg: Dict[str, Any],
    signal_id: int = 0,
    signal_type: str = "unknown",
    seed: int = 0,
    date_range: Optional[tuple] = None,
) -> BacktestResult:
    """Simulate a long-only top-N equal-weight strategy.

    No-lookahead guarantee:
        Signal observed on date *t* → portfolio traded at the **close**
        of date *t + trade_delay_days*.  Daily returns are computed from
        *t+1* onward (i.e., the first return the portfolio earns is the
        return from t+1 to t+2 when trade_delay=1).

    Args:
        signal_scores: DataFrame of signal values (dates × tickers).
        returns: DataFrame of daily returns (dates × tickers).
        cfg: Full config dict.
        signal_id: Identifier for the strategy.
        signal_type: String label for the signal category.
        seed: Seed used to generate the signal.
        date_range: Optional (start, end) tuple to restrict the backtest window.

    Returns:
        BacktestResult with equity curve, returns, turnover, and raw metrics.
    """
    pcfg = cfg["portfolio"]
    ccfg = cfg["costs"]
    bcfg = cfg["backtest"]

    top_n = pcfg["top_n"]
    freq = pcfg.get("rebalance_freq", "weekly")
    day = pcfg.get("rebalance_day", "Friday")
    tc_bps = ccfg.get("transaction_cost_bps", 10)
    slip_bps = ccfg.get("slippage_bps", 5)
    trade_delay = bcfg.get("trade_delay_days", 1)
    initial_capital = bcfg.get("initial_capital", 1_000_000)

    # Restrict date range if specified
    if date_range:
        start, end = date_range
        signal_scores = signal_scores.loc[start:end]
        returns = returns.loc[start:end]

    # Align signal and returns to common tickers and dates
    common_tickers = signal_scores.columns.intersection(returns.columns)
    signal_scores = signal_scores[common_tickers]
    returns = returns[common_tickers]

    # Build rebalance schedule
    rebal_dates = build_rebalance_dates(returns.index, freq=freq, day=day)
    rebal_dates = rebal_dates[rebal_dates.isin(signal_scores.index)]

    if len(rebal_dates) == 0:
        logger.warning(f"Signal {signal_id}: no valid rebalance dates.")
        return BacktestResult(signal_id, signal_type, seed)

    # Build weight matrix from signal
    weights = compute_portfolio_weights(signal_scores, rebal_dates, top_n)
    if weights.empty:
        return BacktestResult(signal_id, signal_type, seed)

    all_dates = returns.index
    returns_arr = np.nan_to_num(returns.to_numpy(dtype=float), nan=0.0)
    portfolio_ret_gross_arr = np.zeros(len(all_dates), dtype=float)
    portfolio_ret_net_arr = np.zeros(len(all_dates), dtype=float)
    current_weights = np.zeros(len(common_tickers), dtype=float)

    rebal_map = {}
    for rd in weights.index:
        idx_pos = all_dates.get_loc(rd) if rd in all_dates else None
        if idx_pos is not None:
            trade_pos = min(idx_pos + trade_delay, len(all_dates) - 1)
            target_w = (
                weights.loc[rd]
                .reindex(common_tickers, fill_value=0.0)
                .to_numpy(dtype=float)
            )
            rebal_map[trade_pos] = target_w

    turnover_records = {}
    active = False

    for i, dt in enumerate(all_dates):
        day_ret = returns_arr[i]
        gross_ret = float(np.dot(current_weights, day_ret)) if active else 0.0

        if active:
            weighted_rets = current_weights * (1 + day_ret)
            total = weighted_rets.sum()
            if total > 0:
                current_weights = weighted_rets / total

        cost_today = 0.0
        if i in rebal_map:
            new_weights = rebal_map[i]
            trade_turnover = float(np.abs(new_weights - current_weights).sum() / 2)
            turnover_records[dt] = trade_turnover
            cost_today = trade_turnover * (tc_bps + slip_bps) / 10_000
            current_weights = new_weights
            active = True

        net_ret = gross_ret - cost_today

        portfolio_ret_gross_arr[i] = gross_ret
        portfolio_ret_net_arr[i] = net_ret

    portfolio_ret_gross = pd.Series(
        portfolio_ret_gross_arr, index=all_dates, name="gross_return"
    )
    portfolio_ret_net = pd.Series(
        portfolio_ret_net_arr, index=all_dates, name="net_return"
    )

    # Trim to active period
    first_active = portfolio_ret_net[portfolio_ret_net != 0].index
    if len(first_active) == 0:
        return BacktestResult(signal_id, signal_type, seed)

    start_dt = first_active[0]
    portfolio_ret_net = portfolio_ret_net.loc[start_dt:]
    portfolio_ret_gross = portfolio_ret_gross.loc[start_dt:]

    equity = (1 + portfolio_ret_net).cumprod() * initial_capital
    turnover_series = pd.Series(turnover_records, name="turnover")

    result = BacktestResult(
        signal_id=signal_id,
        signal_type=signal_type,
        seed=seed,
        equity_curve=equity,
        daily_returns=portfolio_ret_net,
        gross_returns=portfolio_ret_gross,
        turnover=turnover_series,
    )
    return result
