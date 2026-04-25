"""Table generation — CSV export and formatted summary tables."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


def export_top_strategies_table(
    summary_df: pd.DataFrame,
    n: int = 10,
    output_dir: str = "outputs/tables",
) -> pd.DataFrame:
    """Export a table of the top N strategies ranked by Sharpe ratio."""
    top = summary_df.nlargest(n, "sharpe")
    cols = [
        "signal_id", "signal_type", "seed", "sharpe", "cagr",
        "max_drawdown", "avg_turnover", "sortino", "ann_volatility",
    ]
    available = [c for c in cols if c in top.columns]
    table = top[available].reset_index(drop=True)
    table.index = range(1, len(table) + 1)
    table.index.name = "rank"

    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    table.to_csv(path / "top_strategies.csv")
    logger.info(f"Top {n} strategies table saved to {path / 'top_strategies.csv'}")
    return table


def export_summary_statistics_table(
    summary_df: pd.DataFrame,
    output_dir: str = "outputs/tables",
) -> pd.DataFrame:
    """Export a summary statistics table (median, p95, p99, best)."""
    metrics = ["sharpe", "cagr", "max_drawdown", "avg_turnover", "sortino"]
    available = [m for m in metrics if m in summary_df.columns]

    records = {}
    for m in available:
        vals = summary_df[m].dropna()
        records[m] = {
            "median": round(vals.median(), 4),
            "p95": round(vals.quantile(0.95), 4),
            "p99": round(vals.quantile(0.99), 4),
            "best": round(vals.max(), 4) if m != "max_drawdown"
                    else round(vals.min(), 4),
            "worst": round(vals.min(), 4) if m != "max_drawdown"
                     else round(vals.max(), 4),
        }

    table = pd.DataFrame(records).T
    table.index.name = "metric"

    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    table.to_csv(path / "summary_statistics.csv")
    logger.info(f"Summary statistics table saved to {path / 'summary_statistics.csv'}")
    return table


def export_false_discovery_table(
    heatmap_df: pd.DataFrame,
    output_dir: str = "outputs/tables",
) -> None:
    """Export the false discovery probability table."""
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    heatmap_df.to_csv(path / "false_discovery_probabilities.csv")
    logger.info("False discovery table saved.")


def export_is_oos_comparison_table(
    comparison_df: pd.DataFrame,
    output_dir: str = "outputs/tables",
) -> None:
    """Export the IS vs OOS comparison table."""
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(path / "is_vs_oos_comparison.csv", index=False)
    logger.info("IS vs OOS comparison table saved.")


def export_best_of_n_table(
    bon_df: pd.DataFrame,
    output_dir: str = "outputs/tables",
) -> None:
    """Export the best-of-N analysis table."""
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    bon_df.to_csv(path / "best_of_n_analysis.csv", index=False)
    logger.info("Best-of-N analysis table saved.")


def export_all_tables(
    summary_df: pd.DataFrame,
    heatmap_df: pd.DataFrame,
    bon_df: pd.DataFrame,
    comparison_df: Optional[pd.DataFrame] = None,
    cfg: Optional[Dict[str, Any]] = None,
) -> None:
    """Generate and export all tables."""
    output_dir = "outputs/tables"
    if cfg:
        output_dir = cfg.get("output", {}).get("tables_dir", output_dir)

    export_top_strategies_table(summary_df, output_dir=output_dir)
    export_summary_statistics_table(summary_df, output_dir=output_dir)
    export_false_discovery_table(heatmap_df, output_dir=output_dir)
    export_best_of_n_table(bon_df, output_dir=output_dir)

    if comparison_df is not None:
        export_is_oos_comparison_table(comparison_df, output_dir=output_dir)

    logger.info("All tables exported.")
