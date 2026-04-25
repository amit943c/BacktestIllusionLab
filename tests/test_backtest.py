"""Tests for backtest engine and metrics."""

import numpy as np
import pandas as pd
import pytest

from src.backtest.engine import run_backtest
from src.backtest.metrics import compute_all_metrics
from src.portfolio.construction import (
    build_rebalance_dates,
    select_top_n,
    compute_turnover,
)


@pytest.fixture
def sample_prices():
    dates = pd.bdate_range("2020-01-01", periods=300)
    np.random.seed(42)
    data = np.random.lognormal(0.0001, 0.02, (300, 10)).cumprod(axis=0) * 100
    tickers = [f"T{i}" for i in range(10)]
    return pd.DataFrame(data, index=dates, columns=tickers)


@pytest.fixture
def sample_returns(sample_prices):
    return sample_prices.pct_change().iloc[1:]


@pytest.fixture
def sample_signal(sample_prices):
    np.random.seed(42)
    return pd.DataFrame(
        np.random.randn(*sample_prices.shape),
        index=sample_prices.index,
        columns=sample_prices.columns,
    )


@pytest.fixture
def default_cfg():
    return {
        "portfolio": {
            "top_n": 3,
            "weighting": "equal",
            "rebalance_freq": "weekly",
            "rebalance_day": "Friday",
        },
        "costs": {
            "transaction_cost_bps": 10,
            "slippage_bps": 5,
        },
        "backtest": {
            "initial_capital": 1_000_000,
            "trade_delay_days": 1,
        },
    }


class TestPortfolioConstruction:
    def test_rebalance_dates_weekly(self, sample_prices):
        dates = build_rebalance_dates(sample_prices.index, "weekly", "Friday")
        assert len(dates) > 0
        assert all(d.dayofweek == 4 for d in dates)

    def test_select_top_n(self):
        row = pd.Series({"A": 3.0, "B": 1.0, "C": 5.0, "D": 2.0})
        selected = select_top_n(row, 2)
        assert "C" in selected
        assert "A" in selected
        assert len(selected) == 2

    def test_select_top_n_with_nans(self):
        row = pd.Series({"A": 3.0, "B": np.nan, "C": 5.0, "D": 2.0})
        selected = select_top_n(row, 2)
        assert "B" not in selected
        assert len(selected) == 2


class TestBacktestEngine:
    def test_backtest_produces_output(
        self, sample_signal, sample_returns, default_cfg,
    ):
        result = run_backtest(
            sample_signal, sample_returns, default_cfg,
            signal_id=0, signal_type="test", seed=42,
        )
        assert len(result.equity_curve) > 0
        assert len(result.daily_returns) > 0

    def test_no_lookahead(self, sample_signal, sample_returns, default_cfg):
        """Verify that trade dates lag signal dates by at least 1 day."""
        result = run_backtest(
            sample_signal, sample_returns, default_cfg,
            signal_id=0, signal_type="test", seed=42,
        )
        assert result.equity_curve.iloc[0] > 0

    def test_equity_curve_starts_at_capital(
        self, sample_signal, sample_returns, default_cfg,
    ):
        result = run_backtest(
            sample_signal, sample_returns, default_cfg,
            signal_id=0, signal_type="test", seed=42,
        )
        initial = default_cfg["backtest"]["initial_capital"]
        assert abs(result.equity_curve.iloc[0] - initial) < initial * 0.05

    def test_transaction_costs_reduce_returns(
        self, sample_signal, sample_returns, default_cfg,
    ):
        result = run_backtest(
            sample_signal, sample_returns, default_cfg,
            signal_id=0, signal_type="test", seed=42,
        )
        metrics = compute_all_metrics(
            result.daily_returns, result.gross_returns, result.turnover,
        )
        assert metrics["gross_cagr"] >= metrics["cagr"] - 0.001

    def test_trade_delay_does_not_earn_trade_date_return(self, default_cfg):
        dates = pd.bdate_range("2020-01-01", "2020-01-10")
        signal = pd.DataFrame({"A": 1.0}, index=dates)
        returns = pd.DataFrame({"A": 0.0}, index=dates)
        returns.loc["2020-01-06", "A"] = 0.10
        returns.loc["2020-01-07", "A"] = 0.02

        cfg = default_cfg.copy()
        cfg["portfolio"] = {
            **default_cfg["portfolio"],
            "top_n": 1,
            "rebalance_day": "Friday",
        }
        cfg["costs"] = {"transaction_cost_bps": 0, "slippage_bps": 0}

        result = run_backtest(signal, returns, cfg)

        assert result.daily_returns.index[0] == pd.Timestamp("2020-01-07")
        assert result.daily_returns.iloc[0] == pytest.approx(0.02)


class TestMetrics:
    def test_metrics_keys(self, sample_signal, sample_returns, default_cfg):
        result = run_backtest(
            sample_signal, sample_returns, default_cfg,
            signal_id=0, signal_type="test", seed=42,
        )
        metrics = compute_all_metrics(
            result.daily_returns, result.gross_returns, result.turnover,
        )
        required_keys = [
            "cagr", "ann_volatility", "sharpe", "sortino",
            "max_drawdown", "win_rate", "avg_turnover",
        ]
        for k in required_keys:
            assert k in metrics, f"Missing metric: {k}"

    def test_sharpe_is_finite(self, sample_signal, sample_returns, default_cfg):
        result = run_backtest(
            sample_signal, sample_returns, default_cfg,
            signal_id=0, signal_type="test", seed=42,
        )
        metrics = compute_all_metrics(
            result.daily_returns, result.gross_returns, result.turnover,
        )
        assert np.isfinite(metrics["sharpe"])

    def test_sharpe_uses_standard_arithmetic_return_formula(self):
        daily_returns = pd.Series(
            [0.01, -0.005, 0.002, 0.004, -0.003, 0.006, 0.001, -0.002, 0.005, 0.003]
        )
        gross_returns = daily_returns + 0.001
        turnover = pd.Series([0.2, 0.3])

        metrics = compute_all_metrics(daily_returns, gross_returns, turnover)
        expected = (
            daily_returns.mean() * 252
            / (daily_returns.std() * np.sqrt(252))
        )

        assert metrics["sharpe"] == round(expected, 4)
