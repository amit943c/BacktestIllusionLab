"""
Backtest Illusion Lab — Main Pipeline

Research platform studying how often random or weak signals produce
attractive backtest results by chance.

Usage:
    python main.py                          # Full run with default config
    python main.py --config config/quick.yaml  # Quick demo run
    python main.py --quick                  # Shortcut for quick config
    python main.py --skip-fetch             # Skip data download (use cache)
    python main.py --export-only            # Only generate charts/tables/reports
    python main.py --dashboard              # Launch Streamlit dashboard
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from src.utils import (
    load_config, setup_logging, get_logger,
    ensure_output_dirs, set_global_seed, PROJECT_ROOT,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backtest Illusion Lab — False Discovery Research Platform",
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to YAML config file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--quick", action="store_true",
        help="Run with quick demo configuration",
    )
    parser.add_argument(
        "--skip-fetch", action="store_true",
        help="Skip data download, use cached data",
    )
    parser.add_argument(
        "--export-only", action="store_true",
        help="Only generate charts, tables, and reports from cached results",
    )
    parser.add_argument(
        "--dashboard", action="store_true",
        help="Launch the Streamlit dashboard",
    )
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args()


def run_pipeline(cfg: Dict[str, Any], skip_fetch: bool = False) -> None:
    """Execute the full research pipeline."""
    logger = get_logger("backtest_illusion")

    from src.data import (
        load_universe, get_benchmark,
        fetch_prices, fetch_benchmark, compute_returns,
    )
    from src.signals import generate_signals
    from src.experiments import (
        run_experiment, results_to_dataframe,
        run_in_sample_out_of_sample,
    )
    from src.analytics import (
        best_of_n_analysis,
        false_discovery_heatmap_data,
        in_sample_vs_oos_comparison,
        monte_carlo_confidence_intervals,
    )
    from src.visualization import generate_all_charts, export_all_tables
    from src.reporting import generate_all_reports

    ensure_output_dirs()
    t0 = time.time()

    # ── Step 1: Data ──────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 1: Loading data")
    logger.info("=" * 60)

    tickers = load_universe(cfg)
    benchmark_ticker = get_benchmark(cfg)
    dates = cfg["dates"]
    cache_dir = cfg.get("data", {}).get("cache_dir", "data/processed")
    redownload = not skip_fetch and cfg.get("data", {}).get("redownload", False)

    prices = fetch_prices(
        tickers, dates["start"], dates["end"],
        cache_dir=cache_dir, redownload=redownload,
    )
    benchmark_prices = fetch_benchmark(
        benchmark_ticker, dates["start"], dates["end"],
        cache_dir=cache_dir, redownload=redownload,
    )
    returns = compute_returns(prices)
    benchmark_returns = benchmark_prices.pct_change().dropna()

    from src.utils.validation import check_data_quality, check_returns_sanity
    valid_tickers = check_data_quality(prices)
    prices = prices[valid_tickers]
    returns = returns[[c for c in valid_tickers if c in returns.columns]]
    returns = check_returns_sanity(returns)

    logger.info(
        f"Data loaded: {len(valid_tickers)} tickers, "
        f"{len(returns)} trading days"
    )

    # ── Step 2: Signal Generation ─────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 2: Generating signals")
    logger.info("=" * 60)

    set_global_seed(cfg["signals"]["base_seed"])
    signals = generate_signals(prices, cfg)

    # ── Step 3: Full-Period Backtests ─────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 3: Running backtests (full period)")
    logger.info("=" * 60)

    full_results = run_experiment(
        signals, returns, cfg,
        benchmark_returns=benchmark_returns,
        label="full_period",
    )
    full_summary = results_to_dataframe(full_results)

    # Save intermediate results
    full_summary.to_csv(
        PROJECT_ROOT / "outputs" / "tables" / "full_summary.csv", index=False
    )

    # ── Step 4: In-Sample / Out-of-Sample ─────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 4: Running IS/OOS split backtests")
    logger.info("=" * 60)

    is_results, oos_results = run_in_sample_out_of_sample(
        signals, returns, cfg,
        benchmark_returns=benchmark_returns,
    )
    is_summary = results_to_dataframe(is_results)
    oos_summary = results_to_dataframe(oos_results)

    # ── Step 5: Analytics ─────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 5: Running analytics")
    logger.info("=" * 60)

    analysis_cfg = cfg.get("analysis", {})

    bon_df = best_of_n_analysis(
        full_summary,
        metric="sharpe",
        n_levels=analysis_cfg.get("best_of_n_levels", [10, 50, 100, 250, 500]),
        n_simulations=analysis_cfg.get("monte_carlo_runs", 1000),
    )

    heatmap_df = false_discovery_heatmap_data(
        full_summary,
        metric="sharpe",
        n_levels=analysis_cfg.get("best_of_n_levels", [10, 50, 100, 250, 500]),
        thresholds=analysis_cfg.get("sharpe_thresholds", [0.5, 1.0, 1.5, 2.0]),
        n_simulations=analysis_cfg.get("monte_carlo_runs", 1000),
    )

    comparison_df = in_sample_vs_oos_comparison(
        is_summary, oos_summary, top_k=20, metric="sharpe",
    )

    ci = monte_carlo_confidence_intervals(
        full_summary,
        metric="sharpe",
        confidence_levels=analysis_cfg.get("confidence_levels", [0.90, 0.95, 0.99]),
    )

    # ── Step 6: Charts & Tables ───────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 6: Generating charts and tables")
    logger.info("=" * 60)

    generate_all_charts(
        summary_df=full_summary,
        results=full_results,
        benchmark_prices=benchmark_prices,
        bon_df=bon_df,
        heatmap_df=heatmap_df,
        is_results=is_results,
        oos_results=oos_results,
        is_summary=is_summary,
        oos_summary=oos_summary,
        comparison_df=comparison_df,
        cfg=cfg,
    )
    export_all_tables(
        summary_df=full_summary,
        heatmap_df=heatmap_df,
        bon_df=bon_df,
        comparison_df=comparison_df,
        cfg=cfg,
    )

    # ── Step 7: Reports ───────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 7: Generating reports")
    logger.info("=" * 60)

    generate_all_reports(
        summary_df=full_summary,
        bon_df=bon_df,
        heatmap_df=heatmap_df,
        cfg=cfg,
        comparison_df=comparison_df,
        ci=ci,
    )

    elapsed = time.time() - t0
    logger.info("=" * 60)
    logger.info(f"PIPELINE COMPLETE — {elapsed:.1f}s elapsed")
    logger.info(f"Strategies tested: {len(full_results)}")
    logger.info(
        f"Best random Sharpe: {full_summary['sharpe'].max():.3f}  |  "
        f"Median: {full_summary['sharpe'].median():.3f}"
    )
    logger.info("=" * 60)


def launch_dashboard() -> None:
    """Launch the Streamlit dashboard."""
    app_path = PROJECT_ROOT / "app" / "dashboard.py"
    if not app_path.exists():
        print(f"Dashboard not found at {app_path}")
        sys.exit(1)
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(app_path)],
        cwd=str(PROJECT_ROOT),
    )


def main() -> None:
    args = parse_args()

    if args.dashboard:
        launch_dashboard()
        return

    config_path = args.config
    if args.quick and config_path is None:
        config_path = "config/quick.yaml"

    cfg = load_config(config_path)
    setup_logging(level=args.log_level)

    if args.export_only:
        logger = get_logger("backtest_illusion")
        logger.info("Export-only mode — regenerating outputs from cached data.")
        logger.warning("Export-only mode requires a prior full run. "
                       "Ensure outputs/tables/full_summary.csv exists.")
        return

    run_pipeline(cfg, skip_fetch=args.skip_fetch)


if __name__ == "__main__":
    main()
