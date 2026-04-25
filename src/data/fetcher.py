"""Market data fetcher with caching — wraps yfinance for OHLCV retrieval."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import yfinance as yf

from src.utils.logging import get_logger
from src.utils.paths import PROJECT_ROOT

logger = get_logger(__name__)


def fetch_prices(
    tickers: List[str],
    start: str,
    end: str,
    cache_dir: Optional[str] = None,
    redownload: bool = False,
) -> pd.DataFrame:
    """Fetch adjusted close prices for a list of tickers.

    Downloads from Yahoo Finance and caches to parquet.
    Subsequent calls load from cache unless *redownload* is True.

    Args:
        tickers: List of ticker symbols.
        start: Start date string (YYYY-MM-DD).
        end: End date string (YYYY-MM-DD).
        cache_dir: Directory for parquet cache files.
        redownload: Force re-download even if cache exists.

    Returns:
        DataFrame of adjusted close prices indexed by date,
        columns are ticker symbols.
    """
    cache_path = _cache_path(cache_dir, "prices")

    if cache_path.exists() and not redownload:
        logger.info(f"Loading cached prices from {cache_path}")
        prices = pd.read_parquet(cache_path)
        existing = set(prices.columns)
        missing = [t for t in tickers if t not in existing]
        if not missing:
            return prices[tickers].loc[start:end]
        logger.info(f"Cache missing {len(missing)} tickers — fetching them.")
        new_prices = _download(missing, start, end)
        prices = pd.concat([prices, new_prices], axis=1)
        prices.to_parquet(cache_path)
        return prices[tickers].loc[start:end]

    logger.info(f"Downloading prices for {len(tickers)} tickers…")
    prices = _download(tickers, start, end)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(cache_path)
    logger.info(f"Prices cached to {cache_path}")
    return prices.loc[start:end]


def fetch_benchmark(
    ticker: str,
    start: str,
    end: str,
    cache_dir: Optional[str] = None,
    redownload: bool = False,
) -> pd.Series:
    """Fetch adjusted close prices for the benchmark index.

    Returns:
        Series of adjusted close prices indexed by date.
    """
    cache_path = _cache_path(cache_dir, "benchmark")

    if cache_path.exists() and not redownload:
        logger.info(f"Loading cached benchmark from {cache_path}")
        bench = pd.read_parquet(cache_path)
        if ticker in bench.columns:
            return bench[ticker].loc[start:end]

    logger.info(f"Downloading benchmark {ticker}…")
    data = yf.download(ticker, start=start, end=end, progress=False)
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.droplevel(1)
    series = data["Close"].rename(ticker)
    df = series.to_frame()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path)
    return series.loc[start:end]


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute simple daily returns from price DataFrame."""
    return prices.pct_change(fill_method=None).iloc[1:]


def _download(tickers: List[str], start: str, end: str) -> pd.DataFrame:
    """Download adjusted close prices via yfinance."""
    data = yf.download(
        tickers,
        start=start,
        end=end,
        progress=False,
        group_by="ticker",
        auto_adjust=True,
        threads=True,
    )
    if isinstance(data.columns, pd.MultiIndex):
        prices = data.xs("Close", level=1, axis=1)
    else:
        prices = data[["Close"]]
        prices.columns = tickers[:1]
    return prices


def _cache_path(cache_dir: Optional[str], name: str) -> Path:
    """Build a cache file path."""
    base = Path(cache_dir) if cache_dir else PROJECT_ROOT / "data" / "processed"
    if not base.is_absolute():
        base = PROJECT_ROOT / base
    return base / f"{name}.parquet"
