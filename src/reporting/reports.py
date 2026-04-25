"""Automated research report generation in Markdown."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.analytics.distributions import compute_distribution_stats
from src.utils.logging import get_logger

logger = get_logger(__name__)


def generate_main_findings_report(
    summary_df: pd.DataFrame,
    bon_df: pd.DataFrame,
    heatmap_df: pd.DataFrame,
    cfg: Dict[str, Any],
    comparison_df: Optional[pd.DataFrame] = None,
    ci: Optional[Dict] = None,
    output_dir: str = "outputs/reports",
) -> None:
    """Generate the main findings Markdown report."""
    stats = compute_distribution_stats(summary_df, "sharpe")
    cagr_stats = compute_distribution_stats(summary_df, "cagr")
    n_strategies = cfg["signals"]["num_strategies"]

    lines = [
        "# Backtest Illusion Lab — Main Findings Report\n",
        "## Experiment Setup\n",
        f"- **Number of candidate strategies tested:** {n_strategies}",
        f"- **Universe:** {cfg['universe'].get('source', 'S&P 500 subset')} "
        f"(max {cfg['universe'].get('max_stocks', 100)} stocks)",
        f"- **Date range:** {cfg['dates']['start']} to {cfg['dates']['end']}",
        f"- **In-sample cutoff:** {cfg['dates']['train_end']}",
        f"- **Rebalance frequency:** {cfg['portfolio'].get('rebalance_freq', 'weekly')}",
        f"- **Portfolio size:** top {cfg['portfolio']['top_n']} equal-weight",
        f"- **Transaction costs:** {cfg['costs']['transaction_cost_bps']} bps + "
        f"{cfg['costs']['slippage_bps']} bps slippage",
        "",
        "## Methodology\n",
        "We generated a large number of pure-noise, noisy-factor, permuted, ",
        "and weak synthetic signals. Each signal was evaluated under the ",
        "same disciplined backtesting framework with realistic costs and no ",
        "lookahead bias. The goal is to characterize the distribution of outcomes ",
        "from a noisy research process and quantify the risk of mistaking ",
        "post-selection performance for durable edge.\n",
        "## Key Findings\n",
        f"### Sharpe Ratio Distribution (n={stats.get('count', 'N/A')})\n",
        f"| Statistic | Value |",
        f"|-----------|-------|",
        f"| Mean | {stats.get('mean', 'N/A')} |",
        f"| Median | {stats.get('median', 'N/A')} |",
        f"| Std Dev | {stats.get('std', 'N/A')} |",
        f"| 95th Percentile | {stats.get('p95', 'N/A')} |",
        f"| 99th Percentile | {stats.get('p99', 'N/A')} |",
        f"| Maximum | {stats.get('max', 'N/A')} |",
        "",
        f"### CAGR Distribution\n",
        f"| Statistic | Value |",
        f"|-----------|-------|",
        f"| Median CAGR | {cagr_stats.get('median', 'N/A')} |",
        f"| 95th Percentile | {cagr_stats.get('p95', 'N/A')} |",
        f"| Best Observed | {cagr_stats.get('max', 'N/A')} |",
        "",
        "### Best-of-N Bias\n",
        bon_df.to_markdown(index=False),
        "",
        "### False Discovery Probability\n",
        heatmap_df.to_markdown(),
        "",
    ]

    if comparison_df is not None and len(comparison_df) > 0:
        avg_deg = comparison_df["degradation"].mean()
        lines.extend([
            "### In-Sample vs Out-of-Sample Degradation\n",
            f"Average Sharpe degradation of top IS strategies: **{avg_deg:.2f}**\n",
            comparison_df[["signal_id", "is_sharpe", "oos_sharpe", "degradation"]]
            .head(10).to_markdown(index=False)
            if "is_sharpe" in comparison_df.columns
            else "",
            "",
        ])

    if ci:
        lines.extend([
            "### Confidence Intervals (Bootstrap)\n",
            "| Statistic | Interval |",
            "|-----------|----------|",
        ])
        for key, (lo, hi) in ci.items():
            lines.append(f"| {key} | [{lo}, {hi}] |")
        lines.append("")

    lines.extend([
        "## Interpretation\n",
        "Even with noisy or weak signals, a researcher who tests enough strategies will ",
        "inevitably find several that appear to deliver strong backtested ",
        "performance. This is not evidence of alpha — it is the mechanical consequence of ",
        "selection from a distribution. The best-of-N analysis demonstrates that ",
        "the expected maximum Sharpe ratio scales predictably with the number of ",
        "strategies tested.\n",
        "## Limitations\n",
        "- Universe restricted to large-cap US equities (survivorship bias not fully addressed)",
        "- Equal-weight portfolios only — real strategies may use optimization",
        "- Transaction cost model is simplified (fixed basis points)",
        "- Does not account for market impact or capacity constraints",
        "- Signal types are illustrative, not exhaustive",
        "",
        "## Why This Matters\n",
        "These results underscore the importance of:",
        "1. Out-of-sample validation before trusting any backtest",
        "2. Adjusting significance thresholds for the number of strategies tested",
        "3. Viewing exceptional backtest performance with deep skepticism",
        "4. Requiring economic rationale alongside statistical evidence",
        "5. Using techniques like White's Reality Check or step-down methods for multiple testing correction",
    ])

    _write_report(lines, output_dir, "main_findings_report.md")


def generate_false_discovery_report(
    summary_df: pd.DataFrame,
    bon_df: pd.DataFrame,
    heatmap_df: pd.DataFrame,
    cfg: Dict[str, Any],
    output_dir: str = "outputs/reports",
) -> None:
    """Generate the false discovery focused report."""
    n_strategies = cfg["signals"]["num_strategies"]
    sharpe_vals = summary_df["sharpe"].dropna()
    pct_above_1 = (sharpe_vals > 1.0).mean() * 100
    pct_above_15 = (sharpe_vals > 1.5).mean() * 100

    lines = [
        "# False Discovery in Backtesting — Detailed Analysis\n",
        "## The Core Problem\n",
        "When a researcher tests N strategies and selects the best performer, ",
        "the selected strategy's backtest is upward-biased. This report ",
        "quantifies how severe this bias becomes as N grows.\n",
        f"## Setup: {n_strategies} Candidate Strategies\n",
        f"The candidate set mixes pure-noise, noisy-factor, permuted, and weak synthetic signals. ",
        f"Despite this:\n",
        f"- **{pct_above_1:.1f}%** of candidates achieved Sharpe > 1.0",
        f"- **{pct_above_15:.1f}%** of candidates achieved Sharpe > 1.5",
        f"- The best candidate had Sharpe = {sharpe_vals.max():.2f}\n",
        "## Best-of-N Selection Bias\n",
        "The table below shows how the expected best Sharpe ratio escalates ",
        "as more strategies are tested:\n",
        bon_df.to_markdown(index=False),
        "",
        "## Probability of False Discovery\n",
        "This table shows the probability that at least one candidate strategy ",
        "exceeds a Sharpe threshold, given N strategies tested:\n",
        heatmap_df.to_markdown(),
        "",
        "## Transaction Cost Reality Check\n",
        f"Average cost drag on Sharpe: {summary_df['cost_drag_sharpe'].mean():.3f}",
        f"\nAverage cost drag on CAGR: {(summary_df['cost_drag_cagr'].mean()*100):.2f}%\n",
        "## Recommendations for Practitioners\n",
        "1. Always reserve an out-of-sample period and never optimize on it",
        "2. Report how many strategies were tested alongside performance metrics",
        "3. Apply Bonferroni or BH corrections when reporting p-values",
        "4. Require an economic story — statistical significance alone is insufficient",
        "5. Use walk-forward validation rather than a single IS/OOS split",
        "6. Separate absolute long-only performance from benchmark-relative alpha claims",
    ]

    _write_report(lines, output_dir, "false_discovery_report.md")


def generate_all_reports(
    summary_df: pd.DataFrame,
    bon_df: pd.DataFrame,
    heatmap_df: pd.DataFrame,
    cfg: Dict[str, Any],
    comparison_df: Optional[pd.DataFrame] = None,
    ci: Optional[Dict] = None,
) -> None:
    """Generate all research reports."""
    output_dir = cfg.get("output", {}).get("reports_dir", "outputs/reports")

    generate_main_findings_report(
        summary_df, bon_df, heatmap_df, cfg,
        comparison_df=comparison_df, ci=ci,
        output_dir=output_dir,
    )
    generate_false_discovery_report(
        summary_df, bon_df, heatmap_df, cfg,
        output_dir=output_dir,
    )
    logger.info("All reports generated.")


def _write_report(lines: List[str], output_dir: str, filename: str) -> None:
    """Write lines to a Markdown file."""
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    filepath = path / filename
    with open(filepath, "w") as f:
        f.write("\n".join(lines))
    logger.info(f"Report saved: {filepath}")
