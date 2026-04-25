"""Experiment runner — batch backtesting with progress tracking."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from tqdm import tqdm

from src.backtest.engine import BacktestResult, run_backtest
from src.backtest.metrics import compute_all_metrics
from src.signals.base import Signal
from src.utils.logging import get_logger

logger = get_logger(__name__)


def run_experiment(
    signals: List[Signal],
    returns: pd.DataFrame,
    cfg: Dict[str, Any],
    benchmark_returns: Optional[pd.Series] = None,
    date_range: Optional[Tuple[str, str]] = None,
    label: str = "full",
) -> List[BacktestResult]:
    """Run a batch of backtests for all signals.

    Args:
        signals: List of Signal objects to evaluate.
        returns: Daily returns DataFrame.
        cfg: Full config dict.
        benchmark_returns: Optional benchmark return series.
        date_range: Optional (start, end) for sub-period analysis.
        label: Label for logging (e.g. 'in_sample', 'out_of_sample').

    Returns:
        List of BacktestResult objects with metrics populated.
    """
    results: List[BacktestResult] = []

    logger.info(f"Running {len(signals)} backtests [{label}]…")
    progress = cfg.get("runtime", {}).get("progress_bar", True)
    for sig in tqdm(signals, desc=f"Backtesting ({label})", disable=not progress):
        bt = run_backtest(
            signal_scores=sig.scores,
            returns=returns,
            cfg=cfg,
            signal_id=sig.signal_id,
            signal_type=sig.signal_type,
            seed=sig.metadata.seed,
            date_range=date_range,
        )
        bt.metrics = compute_all_metrics(
            bt.daily_returns,
            bt.gross_returns,
            bt.turnover,
            benchmark_returns=benchmark_returns,
        )
        results.append(bt)

    valid = [r for r in results if not pd.isna(r.metrics.get("sharpe", float("nan")))]
    logger.info(
        f"Completed {len(results)} backtests, {len(valid)} produced valid metrics."
    )
    return results


def results_to_dataframe(results: List[BacktestResult]) -> pd.DataFrame:
    """Convert a list of BacktestResult objects into a summary DataFrame."""
    rows = []
    for r in results:
        row = {
            "signal_id": r.signal_id,
            "signal_type": r.signal_type,
            "seed": r.seed,
        }
        row.update(r.metrics)
        rows.append(row)
    return pd.DataFrame(rows)


def run_in_sample_out_of_sample(
    signals: List[Signal],
    returns: pd.DataFrame,
    cfg: Dict[str, Any],
    benchmark_returns: Optional[pd.Series] = None,
) -> Tuple[List[BacktestResult], List[BacktestResult]]:
    """Run backtests on both in-sample and out-of-sample windows.

    Date splits are read from cfg['dates']['train_end'] and
    cfg['dates']['test_start'].
    """
    dates_cfg = cfg["dates"]
    is_range = (dates_cfg["start"], dates_cfg["train_end"])
    oos_range = (dates_cfg["test_start"], dates_cfg["end"])

    is_results = run_experiment(
        signals, returns, cfg,
        benchmark_returns=benchmark_returns,
        date_range=is_range,
        label="in_sample",
    )
    oos_results = run_experiment(
        signals, returns, cfg,
        benchmark_returns=benchmark_returns,
        date_range=oos_range,
        label="out_of_sample",
    )
    return is_results, oos_results
