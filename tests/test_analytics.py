"""Tests for analytics module."""

import numpy as np
import pandas as pd
import pytest

from src.analytics.distributions import (
    compute_distribution_stats,
    percentile_summary_table,
    exceedance_probability,
)
from src.analytics.false_discovery import (
    best_of_n_analysis,
    false_discovery_heatmap_data,
    in_sample_vs_oos_comparison,
    monte_carlo_confidence_intervals,
)


@pytest.fixture
def mock_summary():
    """Simulate a summary DataFrame from ~100 random strategies."""
    np.random.seed(42)
    n = 100
    return pd.DataFrame({
        "signal_id": range(n),
        "signal_type": np.random.choice(
            ["random_normal", "random_uniform", "noisy_momentum"], n,
        ),
        "seed": range(42, 42 + n),
        "sharpe": np.random.normal(0.0, 0.5, n),
        "cagr": np.random.normal(0.02, 0.08, n),
        "max_drawdown": -np.abs(np.random.normal(0.2, 0.1, n)),
        "avg_turnover": np.random.uniform(0.1, 0.9, n),
        "sortino": np.random.normal(0.0, 0.7, n),
        "ann_volatility": np.abs(np.random.normal(0.15, 0.05, n)),
        "gross_sharpe": np.random.normal(0.05, 0.5, n),
        "gross_cagr": np.random.normal(0.03, 0.08, n),
        "cost_drag_sharpe": np.abs(np.random.normal(0.02, 0.01, n)),
        "cost_drag_cagr": np.abs(np.random.normal(0.005, 0.003, n)),
    })


class TestDistributions:
    def test_stats_keys(self, mock_summary):
        stats = compute_distribution_stats(mock_summary, "sharpe")
        assert "mean" in stats
        assert "median" in stats
        assert "p95" in stats
        assert "p99" in stats

    def test_percentile_table_shape(self, mock_summary):
        table = percentile_summary_table(mock_summary)
        assert table.shape[0] == 9  # 9 percentiles
        assert "sharpe" in table.columns

    def test_exceedance_probability(self, mock_summary):
        probs = exceedance_probability(
            mock_summary, "sharpe", [0.5, 1.0, 1.5],
        )
        assert 0.0 <= probs[0.5] <= 1.0
        assert probs[0.5] >= probs[1.0] >= probs[1.5]


class TestFalseDiscovery:
    def test_best_of_n_shape(self, mock_summary):
        bon = best_of_n_analysis(
            mock_summary, n_levels=[10, 50, 100], n_simulations=100,
        )
        assert len(bon) == 3
        assert "mean_best" in bon.columns

    def test_best_of_n_monotonic(self, mock_summary):
        bon = best_of_n_analysis(
            mock_summary, n_levels=[10, 50, 100], n_simulations=500,
        )
        assert bon["mean_best"].is_monotonic_increasing

    def test_heatmap_shape(self, mock_summary):
        hm = false_discovery_heatmap_data(
            mock_summary,
            n_levels=[10, 50],
            thresholds=[0.5, 1.0],
            n_simulations=100,
        )
        assert hm.shape == (2, 2)

    def test_heatmap_probabilities_valid(self, mock_summary):
        hm = false_discovery_heatmap_data(
            mock_summary,
            n_levels=[10, 100],
            thresholds=[0.5, 1.0],
            n_simulations=200,
        )
        assert (hm >= 0).all().all()
        assert (hm <= 1).all().all()

    def test_is_oos_comparison(self, mock_summary):
        is_df = mock_summary.copy()
        oos_df = mock_summary.copy()
        oos_df["sharpe"] = oos_df["sharpe"] - 0.3

        comp = in_sample_vs_oos_comparison(is_df, oos_df, top_k=10)
        assert len(comp) == 10
        assert "degradation" in comp.columns
        assert comp["degradation"].mean() > 0

    def test_confidence_intervals(self, mock_summary):
        ci = monte_carlo_confidence_intervals(
            mock_summary, confidence_levels=[0.95], n_bootstrap=200,
        )
        assert "median_95%" in ci
        assert "max_95%" in ci
        lo, hi = ci["median_95%"]
        assert lo <= hi
