"""False discovery and multiple-testing analysis."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


def best_of_n_analysis(
    summary_df: pd.DataFrame,
    metric: str = "sharpe",
    n_levels: List[int] | None = None,
    n_simulations: int = 1000,
    seed: int = 123,
) -> pd.DataFrame:
    """Simulate the best-of-N selection bias.

    Repeatedly draw N strategies at random and record the best metric.
    Shows how the expected "best" improves mechanically with N.

    Args:
        summary_df: Strategy-level summary DataFrame.
        metric: Metric to maximize.
        n_levels: List of N values to test.
        n_simulations: Monte Carlo repetitions per N.
        seed: Random seed.

    Returns:
        DataFrame with columns [n, mean_best, median_best, p5, p95].
    """
    if n_levels is None:
        n_levels = [10, 50, 100, 250, 500]

    values = summary_df[metric].dropna().values
    rng = np.random.default_rng(seed)
    records = []

    for n in n_levels:
        if n > len(values):
            n_eff = len(values)
        else:
            n_eff = n

        bests = []
        for _ in range(n_simulations):
            sample = rng.choice(values, size=n_eff, replace=True)
            bests.append(sample.max())

        bests_arr = np.array(bests)
        records.append({
            "n_strategies": n,
            "mean_best": round(float(bests_arr.mean()), 4),
            "median_best": round(float(np.median(bests_arr)), 4),
            "p5_best": round(float(np.percentile(bests_arr, 5)), 4),
            "p95_best": round(float(np.percentile(bests_arr, 95)), 4),
            "std_best": round(float(bests_arr.std()), 4),
        })

    return pd.DataFrame(records)


def false_discovery_heatmap_data(
    summary_df: pd.DataFrame,
    metric: str = "sharpe",
    n_levels: List[int] | None = None,
    thresholds: List[float] | None = None,
    n_simulations: int = 1000,
    seed: int = 456,
) -> pd.DataFrame:
    """Compute P(at least one strategy exceeds threshold) for each (N, threshold).

    Returns a DataFrame suitable for heatmap visualization:
    rows = thresholds, columns = N values, values = probabilities.
    """
    if n_levels is None:
        n_levels = [10, 50, 100, 250, 500]
    if thresholds is None:
        thresholds = [0.5, 1.0, 1.5, 2.0]

    values = summary_df[metric].dropna().values
    rng = np.random.default_rng(seed)

    data = {}
    for n in n_levels:
        n_eff = min(n, len(values))
        col = []
        for t in thresholds:
            hits = 0
            for _ in range(n_simulations):
                sample = rng.choice(values, size=n_eff, replace=True)
                if sample.max() > t:
                    hits += 1
            col.append(round(hits / n_simulations, 4))
        data[f"N={n}"] = col

    return pd.DataFrame(data, index=[f">{t}" for t in thresholds])


def in_sample_vs_oos_comparison(
    is_summary: pd.DataFrame,
    oos_summary: pd.DataFrame,
    top_k: int = 20,
    metric: str = "sharpe",
) -> pd.DataFrame:
    """Compare in-sample top performers against their out-of-sample results.

    Shows how the best IS strategies typically degrade OOS.
    """
    is_ranked = is_summary.sort_values(metric, ascending=False).head(top_k)
    signal_ids = is_ranked["signal_id"].values

    merged = is_ranked[["signal_id", "signal_type", "seed", metric]].copy()
    merged = merged.rename(columns={metric: f"is_{metric}"})

    oos_subset = oos_summary[oos_summary["signal_id"].isin(signal_ids)]
    oos_map = oos_subset.set_index("signal_id")[metric].to_dict()
    merged[f"oos_{metric}"] = merged["signal_id"].map(oos_map)
    merged["degradation"] = merged[f"is_{metric}"] - merged[f"oos_{metric}"]
    merged["degradation_pct"] = (
        merged["degradation"] / merged[f"is_{metric}"].abs().clip(lower=1e-6)
    ) * 100

    return merged.reset_index(drop=True)


def monte_carlo_confidence_intervals(
    summary_df: pd.DataFrame,
    metric: str = "sharpe",
    confidence_levels: List[float] | None = None,
    n_bootstrap: int = 2000,
    seed: int = 789,
) -> Dict[str, Tuple[float, float]]:
    """Bootstrap confidence intervals for the median and max of a metric.

    Returns dict keyed by '{stat}_{confidence}' → (lower, upper).
    """
    if confidence_levels is None:
        confidence_levels = [0.90, 0.95, 0.99]

    values = summary_df[metric].dropna().values
    rng = np.random.default_rng(seed)
    n = len(values)

    medians = []
    maxes = []
    for _ in range(n_bootstrap):
        sample = rng.choice(values, size=n, replace=True)
        medians.append(np.median(sample))
        maxes.append(sample.max())

    medians = np.array(medians)
    maxes = np.array(maxes)

    intervals = {}
    for cl in confidence_levels:
        alpha = (1 - cl) / 2
        label = f"{int(cl * 100)}%"
        intervals[f"median_{label}"] = (
            round(float(np.percentile(medians, alpha * 100)), 4),
            round(float(np.percentile(medians, (1 - alpha) * 100)), 4),
        )
        intervals[f"max_{label}"] = (
            round(float(np.percentile(maxes, alpha * 100)), 4),
            round(float(np.percentile(maxes, (1 - alpha) * 100)), 4),
        )

    return intervals
