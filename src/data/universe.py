"""Universe management — load ticker lists and manage the investable universe."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.utils.logging import get_logger
from src.utils.paths import PROJECT_ROOT

logger = get_logger(__name__)

# Broadly representative S&P 500 subset covering all GICS sectors.
# Used as the default universe so the project works out of the box
# without requiring an external CSV file.
DEFAULT_SP500_TICKERS = [
    "AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "TSLA", "BRK-B",
    "UNH", "JNJ", "JPM", "V", "PG", "MA", "HD", "CVX", "MRK", "ABBV",
    "PEP", "KO", "AVGO", "LLY", "COST", "TMO", "MCD", "WMT", "ACN",
    "CSCO", "ABT", "DHR", "NEE", "TXN", "UPS", "PM", "RTX", "LOW",
    "ORCL", "INTC", "SPGI", "HON", "AMGN", "IBM", "CAT", "GE", "BA",
    "GS", "BLK", "MDLZ", "ADI", "ISRG", "MMC", "GILD", "SYK", "ADP",
    "CI", "BKNG", "CB", "DE", "VRTX", "PLD", "SO", "DUK", "CL", "CME",
    "APD", "ICE", "SHW", "MO", "USB", "BDX", "PNC", "TGT", "ZTS",
    "FIS", "LRCX", "MMM", "KLAC", "CCI", "NSC", "ITW", "EMR", "GD",
    "GM", "PSX", "F", "SLB", "AEP", "WM", "D", "AIG", "ALL",
    "TRV", "COF", "KMI", "SPG", "PSA", "O", "VLO", "HAL", "DOW",
    "DD", "CTVA", "XOM", "OXY",
]


def load_universe(cfg: Dict[str, Any]) -> List[str]:
    """Load the ticker universe from config.

    Priority:
        1. Custom tickers list in config
        2. CSV file at configured path
        3. Built-in default subset

    Args:
        cfg: Full configuration dictionary.

    Returns:
        Sorted list of unique ticker symbols.
    """
    universe_cfg = cfg.get("universe", {})
    custom = universe_cfg.get("custom_tickers")
    max_stocks = universe_cfg.get("max_stocks", 100)

    if custom:
        tickers = list(custom)
        logger.info(f"Using custom universe with {len(tickers)} tickers.")
    else:
        csv_path = universe_cfg.get("csv_path", "data/raw/sp500_tickers.csv")
        full_path = PROJECT_ROOT / csv_path
        if full_path.exists():
            tickers = _load_from_csv(full_path)
            logger.info(f"Loaded {len(tickers)} tickers from {csv_path}.")
        else:
            tickers = list(DEFAULT_SP500_TICKERS)
            logger.info(
                f"CSV not found at {csv_path}. Using built-in default "
                f"universe ({len(tickers)} tickers)."
            )

    tickers = sorted(set(tickers))[:max_stocks]
    logger.info(f"Final universe: {len(tickers)} tickers (max_stocks={max_stocks}).")
    return tickers


def _load_from_csv(path: Path) -> List[str]:
    """Read tickers from a single-column CSV (header optional)."""
    df = pd.read_csv(path, header=None)
    col = df.columns[0]
    return df[col].dropna().astype(str).str.strip().tolist()


def get_benchmark(cfg: Dict[str, Any]) -> str:
    """Return the benchmark ticker from config."""
    return cfg.get("universe", {}).get("benchmark", "SPY")
