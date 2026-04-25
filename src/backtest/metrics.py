"""Performance metrics for backtest results."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


TRADING_DAYS_PER_YEAR = 252


def compute_all_metrics(
    daily_returns: pd.Series,
    gross_returns: pd.Series,
    turnover: pd.Series,
    benchmark_returns: pd.Series | None = None,
) -> Dict[str, float]:
    """Compute the full suite of performance metrics.

    Args:
        daily_returns: Net daily strategy returns.
        gross_returns: Gross daily strategy returns (before costs).
        turnover: Turnover series at each rebalance.
        benchmark_returns: Optional benchmark daily returns for
            information-ratio calculation.

    Returns:
        Dictionary of named metrics.
    """
    if len(daily_returns) < 10:
        return _empty_metrics()

    ann_factor = TRADING_DAYS_PER_YEAR

    total_return = (1 + daily_returns).prod() - 1
    n_years = len(daily_returns) / ann_factor
    cagr = (1 + total_return) ** (1 / max(n_years, 1e-6)) - 1

    ann_return = daily_returns.mean() * ann_factor
    ann_vol = daily_returns.std() * np.sqrt(ann_factor)
    sharpe = ann_return / ann_vol if ann_vol > 0 else 0.0

    downside = daily_returns[daily_returns < 0].std() * np.sqrt(ann_factor)
    sortino = ann_return / downside if downside > 0 else 0.0

    cum = (1 + daily_returns).cumprod()
    running_max = cum.cummax()
    drawdowns = cum / running_max - 1
    max_dd = drawdowns.min()

    win_rate = (daily_returns > 0).sum() / len(daily_returns)

    avg_turnover = turnover.mean() if len(turnover) > 0 else 0.0

    skew = float(daily_returns.skew()) if len(daily_returns) > 2 else 0.0
    kurt = float(daily_returns.kurtosis()) if len(daily_returns) > 3 else 0.0

    # Gross metrics for cost-impact analysis
    gross_total = (1 + gross_returns).prod() - 1
    gross_cagr = (1 + gross_total) ** (1 / max(n_years, 1e-6)) - 1
    gross_ann_return = gross_returns.mean() * ann_factor
    gross_vol = gross_returns.std() * np.sqrt(ann_factor)
    gross_sharpe = gross_ann_return / gross_vol if gross_vol > 0 else 0.0

    # Information ratio
    ir = 0.0
    if benchmark_returns is not None:
        aligned = daily_returns.reindex(benchmark_returns.index).dropna()
        bench_aligned = benchmark_returns.reindex(aligned.index).dropna()
        if len(aligned) > 10 and len(bench_aligned) > 10:
            common = aligned.index.intersection(bench_aligned.index)
            excess = aligned.loc[common] - bench_aligned.loc[common]
            te = excess.std() * np.sqrt(ann_factor)
            ir = excess.mean() * ann_factor / te if te > 0 else 0.0

    return {
        "cagr": round(cagr, 6),
        "ann_volatility": round(ann_vol, 6),
        "sharpe": round(sharpe, 4),
        "sortino": round(sortino, 4),
        "max_drawdown": round(max_dd, 6),
        "win_rate": round(win_rate, 4),
        "avg_turnover": round(avg_turnover, 4),
        "skewness": round(skew, 4),
        "kurtosis": round(kurt, 4),
        "information_ratio": round(ir, 4),
        "total_return": round(total_return, 6),
        "gross_cagr": round(gross_cagr, 6),
        "gross_sharpe": round(gross_sharpe, 4),
        "cost_drag_cagr": round(gross_cagr - cagr, 6),
        "cost_drag_sharpe": round(gross_sharpe - sharpe, 4),
        "n_days": len(daily_returns),
    }


def _empty_metrics() -> Dict[str, float]:
    """Return a dict of NaN metrics when there is insufficient data."""
    keys = [
        "cagr", "ann_volatility", "sharpe", "sortino", "max_drawdown",
        "win_rate", "avg_turnover", "skewness", "kurtosis",
        "information_ratio", "total_return", "gross_cagr", "gross_sharpe",
        "cost_drag_cagr", "cost_drag_sharpe", "n_days",
    ]
    return {k: np.nan for k in keys}
