"""Analytics — distribution analysis, false discovery, multiple testing."""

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

__all__ = [
    "compute_distribution_stats",
    "percentile_summary_table",
    "exceedance_probability",
    "best_of_n_analysis",
    "false_discovery_heatmap_data",
    "in_sample_vs_oos_comparison",
    "monte_carlo_confidence_intervals",
]
