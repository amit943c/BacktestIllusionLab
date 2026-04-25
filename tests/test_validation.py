"""Tests for validation and reproducibility utilities."""

import numpy as np
import pandas as pd
import pytest

from src.utils.validation import (
    check_no_lookahead,
    check_rebalance_timing,
    check_data_quality,
    check_returns_sanity,
)
from src.utils.reproducibility import get_rng, verify_determinism
from src.utils.config import load_config


class TestNoLookahead:
    def test_valid_delay(self):
        signal_dates = pd.to_datetime(["2020-01-06", "2020-01-13"])
        trade_dates = pd.to_datetime(["2020-01-07", "2020-01-14"])
        assert check_no_lookahead(signal_dates, trade_dates, min_delay_days=1)

    def test_lookahead_detected(self):
        signal_dates = pd.to_datetime(["2020-01-06", "2020-01-13"])
        trade_dates = pd.to_datetime(["2020-01-06", "2020-01-13"])
        assert not check_no_lookahead(signal_dates, trade_dates, min_delay_days=1)


class TestDataQuality:
    def test_drops_empty_columns(self):
        dates = pd.bdate_range("2020-01-01", periods=200)
        prices = pd.DataFrame(
            np.random.randn(200, 3), index=dates, columns=["A", "B", "C"],
        )
        prices["C"] = np.nan
        valid = check_data_quality(prices)
        assert "C" not in valid
        assert "A" in valid

    def test_drops_short_columns(self):
        dates = pd.bdate_range("2020-01-01", periods=200)
        prices = pd.DataFrame(
            np.random.randn(200, 2), index=dates, columns=["A", "B"],
        )
        prices.loc[prices.index[50:], "B"] = np.nan
        valid = check_data_quality(prices, min_observations=100)
        assert "A" in valid


class TestReturnsSanity:
    def test_clips_extreme_returns(self):
        returns = pd.DataFrame({"A": [0.01, 0.8, -0.6, 0.02]})
        clipped = check_returns_sanity(returns, max_daily_return=0.5)
        assert clipped["A"].max() <= 0.5
        assert clipped["A"].min() >= -0.5


class TestReproducibility:
    def test_rng_determinism(self):
        rng1 = get_rng(42)
        rng2 = get_rng(42)
        arr1 = rng1.standard_normal(100)
        arr2 = rng2.standard_normal(100)
        np.testing.assert_array_equal(arr1, arr2)

    def test_verify_determinism_helper(self):
        def dummy_func(n, rng=None):
            return rng.standard_normal(n)

        assert verify_determinism(dummy_func, 50, seed=42)


class TestConfig:
    def test_default_config_loads(self):
        cfg = load_config()
        assert "universe" in cfg
        assert "signals" in cfg
        assert "portfolio" in cfg

    def test_quick_config_loads(self):
        cfg = load_config("config/quick.yaml")
        assert cfg["signals"]["num_strategies"] == 50
