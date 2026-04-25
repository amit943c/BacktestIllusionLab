"""Distribution analysis across candidate strategy outcomes."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


def compute_distribution_stats(
    summary_df: pd.DataFrame,
    metric: str = "sharpe",
) -> Dict[str, float]:
    """Compute descriptive statistics for a metric across strategies.

    Args:
        summary_df: DataFrame with one row per strategy.
        metric: Column name to analyze.

    Returns:
        Dictionary of distributional statistics.
    """
    values = summary_df[metric].dropna()
    if len(values) == 0:
        return {}

    return {
        "count": int(len(values)),
        "mean": round(float(values.mean()), 4),
        "median": round(float(values.median()), 4),
        "std": round(float(values.std()), 4),
        "min": round(float(values.min()), 4),
        "max": round(float(values.max()), 4),
        "p5": round(float(values.quantile(0.05)), 4),
        "p25": round(float(values.quantile(0.25)), 4),
        "p75": round(float(values.quantile(0.75)), 4),
        "p90": round(float(values.quantile(0.90)), 4),
        "p95": round(float(values.quantile(0.95)), 4),
        "p99": round(float(values.quantile(0.99)), 4),
        "skewness": round(float(values.skew()), 4),
        "kurtosis": round(float(values.kurtosis()), 4),
    }


def percentile_summary_table(
    summary_df: pd.DataFrame,
    metrics: List[str] | None = None,
) -> pd.DataFrame:
    """Build a percentile summary table across multiple metrics.

    Returns a DataFrame with rows = percentiles, columns = metrics.
    """
    if metrics is None:
        metrics = ["sharpe", "cagr", "max_drawdown", "avg_turnover"]

    percentiles = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    records = {}
    for m in metrics:
        vals = summary_df[m].dropna()
        records[m] = vals.quantile(percentiles).values

    df = pd.DataFrame(records, index=[f"p{int(p*100)}" for p in percentiles])
    df.index.name = "percentile"
    return df


def exceedance_probability(
    summary_df: pd.DataFrame,
    metric: str,
    thresholds: List[float],
) -> Dict[float, float]:
    """Compute P(metric > threshold) for each threshold.

    For max_drawdown (negative metric), computes P(metric < threshold).
    """
    values = summary_df[metric].dropna()
    n = len(values)
    probs = {}
    for t in thresholds:
        if metric == "max_drawdown":
            count = (values < t).sum()
        else:
            count = (values > t).sum()
        probs[t] = round(count / max(n, 1), 4)
    return probs
