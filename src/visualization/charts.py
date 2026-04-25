"""Publication-quality chart generators for all research outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns

from src.backtest.engine import BacktestResult
from src.visualization.style import (
    COLORS, PALETTE, apply_publication_style, get_color,
)
from src.utils.logging import get_logger

logger = get_logger(__name__)


def _save(fig: plt.Figure, path: Path, formats: List[str], dpi: int) -> None:
    """Save a figure in one or more formats."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        fpath = path.with_suffix(f".{fmt}")
        fig.savefig(fpath, dpi=dpi, bbox_inches="tight", facecolor="white")
        logger.info(f"Saved chart: {fpath}")
    plt.close(fig)


# -----------------------------------------------------------------------
# 1. Sharpe Ratio Histogram
# -----------------------------------------------------------------------

def plot_sharpe_histogram(
    summary_df: pd.DataFrame,
    output_dir: str = "outputs/charts",
    formats: List[str] = ["png"],
    dpi: int = 200,
) -> None:
    """Histogram of Sharpe ratios across all candidate strategies."""
    apply_publication_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    values = summary_df["sharpe"].dropna()
    ax.hist(
        values, bins=50, color=COLORS["accent"], edgecolor="white",
        alpha=0.85, linewidth=0.5,
    )

    median_val = values.median()
    p95 = values.quantile(0.95)
    ax.axvline(median_val, color=COLORS["primary"], ls="--", lw=2,
               label=f"Median = {median_val:.2f}")
    ax.axvline(p95, color=COLORS["secondary"], ls="--", lw=2,
               label=f"95th pctl = {p95:.2f}")
    ax.axvline(0, color=COLORS["muted"], ls=":", lw=1.5, alpha=0.7)

    ax.set_title("Distribution of Sharpe Ratios Across Candidate Strategies")
    ax.set_xlabel("Sharpe Ratio (annualized)")
    ax.set_ylabel("Number of Strategies")
    ax.legend(loc="upper right")
    _save(fig, Path(output_dir) / "sharpe_histogram", formats, dpi)


# -----------------------------------------------------------------------
# 2. CAGR Histogram
# -----------------------------------------------------------------------

def plot_cagr_histogram(
    summary_df: pd.DataFrame,
    output_dir: str = "outputs/charts",
    formats: List[str] = ["png"],
    dpi: int = 200,
) -> None:
    """Histogram of CAGR across all candidate strategies."""
    apply_publication_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    values = summary_df["cagr"].dropna() * 100
    ax.hist(
        values, bins=50, color=COLORS["success"], edgecolor="white",
        alpha=0.85, linewidth=0.5,
    )

    median_val = values.median()
    ax.axvline(median_val, color=COLORS["primary"], ls="--", lw=2,
               label=f"Median = {median_val:.1f}%")
    ax.axvline(0, color=COLORS["muted"], ls=":", lw=1.5, alpha=0.7)

    ax.set_title("Distribution of CAGR Across Candidate Strategies")
    ax.set_xlabel("CAGR (%)")
    ax.set_ylabel("Number of Strategies")
    ax.xaxis.set_major_formatter(mtick.FormatStrFormatter("%.1f%%"))
    ax.legend(loc="upper right")
    _save(fig, Path(output_dir) / "cagr_histogram", formats, dpi)


# -----------------------------------------------------------------------
# 3. Max Drawdown Distribution
# -----------------------------------------------------------------------

def plot_drawdown_distribution(
    summary_df: pd.DataFrame,
    output_dir: str = "outputs/charts",
    formats: List[str] = ["png"],
    dpi: int = 200,
) -> None:
    """Histogram of maximum drawdowns."""
    apply_publication_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    values = summary_df["max_drawdown"].dropna() * 100
    ax.hist(
        values, bins=50, color=COLORS["secondary"], edgecolor="white",
        alpha=0.85, linewidth=0.5,
    )

    median_val = values.median()
    ax.axvline(median_val, color=COLORS["primary"], ls="--", lw=2,
               label=f"Median = {median_val:.1f}%")

    ax.set_title("Distribution of Maximum Drawdowns Across Candidate Strategies")
    ax.set_xlabel("Maximum Drawdown (%)")
    ax.set_ylabel("Number of Strategies")
    ax.legend(loc="upper left")
    _save(fig, Path(output_dir) / "drawdown_distribution", formats, dpi)


# -----------------------------------------------------------------------
# 4. Equity Curves (top 5 + median + benchmark)
# -----------------------------------------------------------------------

def plot_equity_curves(
    results: List[BacktestResult],
    benchmark_prices: pd.Series,
    summary_df: pd.DataFrame,
    output_dir: str = "outputs/charts",
    formats: List[str] = ["png"],
    dpi: int = 200,
    n_top: int = 5,
) -> None:
    """Equity curves: top N strategies, median strategy, and benchmark."""
    apply_publication_style()
    fig, ax = plt.subplots(figsize=(12, 7))

    # Top N by Sharpe
    top_ids = summary_df.nlargest(n_top, "sharpe")["signal_id"].values
    results_map = {r.signal_id: r for r in results}

    # Median strategy
    median_idx = summary_df["sharpe"].sub(summary_df["sharpe"].median()).abs().idxmin()
    median_id = summary_df.loc[median_idx, "signal_id"]

    for i, sid in enumerate(top_ids):
        r = results_map.get(sid)
        if r is not None and len(r.equity_curve) > 0:
            norm = r.equity_curve / r.equity_curve.iloc[0]
            label = f"Top {i+1} (Sharpe={r.metrics.get('sharpe', 0):.2f})"
            ax.plot(norm.index, norm.values, color=get_color(i),
                    lw=1.3, alpha=0.8, label=label)

    # Median
    r_med = results_map.get(median_id)
    if r_med is not None and len(r_med.equity_curve) > 0:
        norm = r_med.equity_curve / r_med.equity_curve.iloc[0]
        ax.plot(norm.index, norm.values, color=COLORS["muted"], lw=2,
                ls="--", label=f"Median (Sharpe={r_med.metrics.get('sharpe', 0):.2f})")

    # Benchmark
    if len(benchmark_prices) > 0:
        bench_norm = benchmark_prices / benchmark_prices.iloc[0]
        ax.plot(bench_norm.index, bench_norm.values, color=COLORS["dark"],
                lw=2.5, ls="-", label="Benchmark (SPY)")

    ax.set_title("Equity Curves: Top Candidate Strategies vs. Benchmark")
    ax.set_xlabel("Date")
    ax.set_ylabel("Normalized Value ($1 invested)")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_ylim(bottom=0)
    _save(fig, Path(output_dir) / "equity_curves", formats, dpi)


# -----------------------------------------------------------------------
# 5. In-Sample vs Out-of-Sample
# -----------------------------------------------------------------------

def plot_is_vs_oos(
    is_results: List[BacktestResult],
    oos_results: List[BacktestResult],
    is_summary: pd.DataFrame,
    oos_summary: pd.DataFrame,
    output_dir: str = "outputs/charts",
    formats: List[str] = ["png"],
    dpi: int = 200,
    n_top: int = 5,
) -> None:
    """Show IS equity curves of top strategies alongside their OOS performance."""
    apply_publication_style()
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=False)

    top_ids = is_summary.nlargest(n_top, "sharpe")["signal_id"].values
    is_map = {r.signal_id: r for r in is_results}
    oos_map = {r.signal_id: r for r in oos_results}

    for i, sid in enumerate(top_ids):
        color = get_color(i)
        is_r = is_map.get(sid)
        oos_r = oos_map.get(sid)

        if is_r and len(is_r.equity_curve) > 0:
            norm = is_r.equity_curve / is_r.equity_curve.iloc[0]
            axes[0].plot(norm.index, norm.values, color=color, lw=1.3,
                         label=f"#{sid} (SR={is_r.metrics.get('sharpe', 0):.2f})")

        if oos_r and len(oos_r.equity_curve) > 0:
            norm = oos_r.equity_curve / oos_r.equity_curve.iloc[0]
            axes[1].plot(norm.index, norm.values, color=color, lw=1.3,
                         label=f"#{sid} (SR={oos_r.metrics.get('sharpe', 0):.2f})")

    axes[0].set_title("In-Sample (Training Period)")
    axes[1].set_title("Out-of-Sample (Test Period)")
    for ax in axes:
        ax.set_xlabel("Date")
        ax.set_ylabel("Normalized Value")
        ax.legend(fontsize=7, loc="upper left")

    fig.suptitle(
        "Performance Degradation: In-Sample Stars vs. Out-of-Sample Reality",
        fontsize=13, fontweight="bold", y=1.02,
    )
    _save(fig, Path(output_dir) / "is_vs_oos", formats, dpi)


# -----------------------------------------------------------------------
# 6. Best-of-N Bias Chart
# -----------------------------------------------------------------------

def plot_best_of_n(
    bon_df: pd.DataFrame,
    output_dir: str = "outputs/charts",
    formats: List[str] = ["png"],
    dpi: int = 200,
) -> None:
    """Show how the best strategy's Sharpe scales with N strategies tested."""
    apply_publication_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        bon_df["n_strategies"], bon_df["mean_best"],
        marker="o", color=COLORS["secondary"], lw=2, label="Mean of Best",
    )
    ax.fill_between(
        bon_df["n_strategies"],
        bon_df["p5_best"],
        bon_df["p95_best"],
        alpha=0.2, color=COLORS["secondary"], label="5th–95th percentile",
    )
    ax.plot(
        bon_df["n_strategies"], bon_df["median_best"],
        marker="s", color=COLORS["accent"], lw=1.5, ls="--",
        label="Median of Best",
    )

    ax.set_title("The Best-of-N Illusion: Selection Bias in Strategy Testing")
    ax.set_xlabel("Number of Candidate Strategies Tested")
    ax.set_ylabel("Best Observed Sharpe Ratio")
    ax.legend()
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(mtick.ScalarFormatter())
    _save(fig, Path(output_dir) / "best_of_n", formats, dpi)


# -----------------------------------------------------------------------
# 7. False Discovery Heatmap
# -----------------------------------------------------------------------

def plot_false_discovery_heatmap(
    heatmap_df: pd.DataFrame,
    output_dir: str = "outputs/charts",
    formats: List[str] = ["png"],
    dpi: int = 200,
) -> None:
    """Heatmap: P(at least one strategy exceeds threshold) by N and threshold."""
    apply_publication_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    data = heatmap_df.astype(float)
    sns.heatmap(
        data, annot=True, fmt=".0%", cmap="YlOrRd",
        linewidths=0.5, ax=ax, vmin=0, vmax=1,
        cbar_kws={"label": "Probability"},
    )
    ax.set_title(
        "False Discovery Risk:\nP(Best Candidate Strategy Exceeds Sharpe Threshold)"
    )
    ax.set_xlabel("Number of Strategies Tested")
    ax.set_ylabel("Sharpe Threshold")
    _save(fig, Path(output_dir) / "false_discovery_heatmap", formats, dpi)


# -----------------------------------------------------------------------
# 8. Transaction Cost Impact
# -----------------------------------------------------------------------

def plot_cost_impact(
    summary_df: pd.DataFrame,
    output_dir: str = "outputs/charts",
    formats: List[str] = ["png"],
    dpi: int = 200,
) -> None:
    """Before vs after transaction cost comparison."""
    apply_publication_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Sharpe: gross vs net
    ax = axes[0]
    ax.scatter(
        summary_df["gross_sharpe"], summary_df["sharpe"],
        alpha=0.4, s=20, color=COLORS["accent"], edgecolors="white", linewidth=0.3,
    )
    lims = [
        min(summary_df["gross_sharpe"].min(), summary_df["sharpe"].min()) - 0.1,
        max(summary_df["gross_sharpe"].max(), summary_df["sharpe"].max()) + 0.1,
    ]
    ax.plot(lims, lims, ls="--", color=COLORS["muted"], lw=1)
    ax.set_xlabel("Gross Sharpe Ratio")
    ax.set_ylabel("Net Sharpe Ratio (after costs)")
    ax.set_title("Sharpe: Gross vs. Net")

    # Turnover vs net return
    ax = axes[1]
    ax.scatter(
        summary_df["avg_turnover"] * 100,
        summary_df["cagr"] * 100,
        alpha=0.4, s=20, color=COLORS["success"], edgecolors="white", linewidth=0.3,
    )
    ax.set_xlabel("Average Turnover (%)")
    ax.set_ylabel("Net CAGR (%)")
    ax.set_title("Turnover vs. Net Return")

    fig.suptitle(
        "Transaction Cost Impact on Random Strategy Performance",
        fontsize=13, fontweight="bold", y=1.02,
    )
    _save(fig, Path(output_dir) / "cost_impact", formats, dpi)


# -----------------------------------------------------------------------
# 9. IS vs OOS Scatter
# -----------------------------------------------------------------------

def plot_is_vs_oos_scatter(
    comparison_df: pd.DataFrame,
    metric: str = "sharpe",
    output_dir: str = "outputs/charts",
    formats: List[str] = ["png"],
    dpi: int = 200,
) -> None:
    """Scatter: in-sample metric vs out-of-sample metric."""
    apply_publication_style()
    fig, ax = plt.subplots(figsize=(8, 8))

    is_col = f"is_{metric}"
    oos_col = f"oos_{metric}"

    ax.scatter(
        comparison_df[is_col], comparison_df[oos_col],
        alpha=0.6, s=40, color=COLORS["secondary"], edgecolors="white", linewidth=0.5,
    )
    lims = [
        min(comparison_df[is_col].min(), comparison_df[oos_col].min()) - 0.2,
        max(comparison_df[is_col].max(), comparison_df[oos_col].max()) + 0.2,
    ]
    ax.plot(lims, lims, ls="--", color=COLORS["muted"], lw=1.5, label="No Degradation")
    ax.set_xlabel(f"In-Sample {metric.title()}")
    ax.set_ylabel(f"Out-of-Sample {metric.title()}")
    ax.set_title("In-Sample vs. Out-of-Sample: Performance Degradation")
    ax.legend()
    _save(fig, Path(output_dir) / f"is_vs_oos_scatter_{metric}", formats, dpi)


# -----------------------------------------------------------------------
# Master chart generator
# -----------------------------------------------------------------------

def generate_all_charts(
    summary_df: pd.DataFrame,
    results: List[BacktestResult],
    benchmark_prices: pd.Series,
    bon_df: pd.DataFrame,
    heatmap_df: pd.DataFrame,
    is_results: Optional[List[BacktestResult]] = None,
    oos_results: Optional[List[BacktestResult]] = None,
    is_summary: Optional[pd.DataFrame] = None,
    oos_summary: Optional[pd.DataFrame] = None,
    comparison_df: Optional[pd.DataFrame] = None,
    cfg: Optional[Dict[str, Any]] = None,
) -> None:
    """Generate the full suite of publication charts."""
    output_cfg = cfg.get("output", {}) if cfg else {}
    output_dir = output_cfg.get("charts_dir", "outputs/charts")
    formats = output_cfg.get("chart_format", ["png"])
    dpi = output_cfg.get("chart_dpi", 200)

    kwargs = dict(output_dir=output_dir, formats=formats, dpi=dpi)

    plot_sharpe_histogram(summary_df, **kwargs)
    plot_cagr_histogram(summary_df, **kwargs)
    plot_drawdown_distribution(summary_df, **kwargs)
    plot_equity_curves(results, benchmark_prices, summary_df, **kwargs)
    plot_best_of_n(bon_df, **kwargs)
    plot_false_discovery_heatmap(heatmap_df, **kwargs)
    plot_cost_impact(summary_df, **kwargs)

    if (is_results and oos_results and
            is_summary is not None and oos_summary is not None):
        plot_is_vs_oos(
            is_results, oos_results, is_summary, oos_summary, **kwargs,
        )

    if comparison_df is not None and len(comparison_df) > 0:
        plot_is_vs_oos_scatter(comparison_df, **kwargs)

    logger.info("All charts generated.")
